// Phase 6 serving loop. Protocol and reuse rules: src/serve.hpp.
#include "serve.hpp"

#include <unistd.h>

#include <cerrno>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>

#include "sampler.hpp"

namespace qsr {
namespace {

FILE* g_proto = nullptr;  // the original stdout (fd 1 is redirected to stderr in serve mode)
std::mutex g_out_mu;

void emit(const std::string& s) {
  std::lock_guard<std::mutex> g(g_out_mu);
  std::fwrite(s.data(), 1, s.size(), g_proto);
  std::fputc('\n', g_proto);
  std::fflush(g_proto);
}

long proc_kb(const char* key) {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line))
    if (line.rfind(key, 0) == 0) return std::atol(line.c_str() + std::strlen(key));
  return -1;
}

std::string jnum(double v) {
  char b[64];
  std::snprintf(b, sizeof(b), "%.6g", v);
  return b;
}

// tiny JSON object builder (numbers / strings only)
struct J {
  std::string s = "{";
  bool first = true;
  J& k(const std::string& key) {
    s += first ? "\"" : ",\"";
    first = false;
    s += key + "\":";
    return *this;
  }
  J& num(const std::string& key, double v) { k(key); s += jnum(v); return *this; }
  J& str(const std::string& key, const std::string& v) {
    k(key);
    s += '"';
    for (char c : v) {
      if (c == '"' || c == '\\') s += '\\';
      if (c == '\n') { s += "\\n"; continue; }
      s += c;
    }
    s += '"';
    return *this;
  }
  J& raw(const std::string& key, const std::string& v) { k(key); s += v; return *this; }
  std::string done() { return s + "}"; }
};

std::vector<int> parse_ints(const std::string& v) {
  std::vector<int> out;
  const char* p = v.c_str();
  while (*p) {
    char* e = nullptr;
    const long x = std::strtol(p, &e, 10);
    if (e == p) throw std::runtime_error("malformed integer list");
    out.push_back(int(x));
    p = e;
    if (*p == ',') ++p;
    else if (*p) throw std::runtime_error("malformed integer list");
  }
  return out;
}

struct Request {
  long id = 0;
  int max_tokens = 256;
  SamplerConfig sc;
  std::vector<int> stop{248046, kEos}, snap, prompt;
  std::string spec = "default", mm;
  bool reuse = true, save = true;
};

Request parse_gen(const std::string& line) {
  Request r;
  std::istringstream is(line);
  std::string cmd, tok;
  is >> cmd >> r.id;
  if (!is) throw std::runtime_error("malformed GEN line");
  r.sc.temperature = 0.f;
  r.sc.top_k = 20;
  r.sc.top_p = 0.95f;
  r.sc.seed = 0;
  bool have_ids = false;
  while (is >> tok) {
    const size_t eq = tok.find('=');
    if (eq == std::string::npos) throw std::runtime_error("malformed field " + tok.substr(0, 40));
    const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
    if (k == "max") r.max_tokens = std::stoi(v);
    else if (k == "temp") r.sc.temperature = std::stof(v);
    else if (k == "top_p") r.sc.top_p = std::stof(v);
    else if (k == "top_k") r.sc.top_k = std::stoi(v);
    else if (k == "seed") r.sc.seed = std::stoull(v);
    else if (k == "stop") r.stop = parse_ints(v);
    else if (k == "spec") r.spec = v;
    else if (k == "snap") r.snap = v.empty() ? std::vector<int>{} : parse_ints(v);
    else if (k == "reuse") r.reuse = v != "0";
    else if (k == "save") r.save = v != "0";
    else if (k == "mm") r.mm = v;
    else if (k == "ids") { r.prompt = parse_ints(v); have_ids = true; }
    else throw std::runtime_error("unknown field " + k);
  }
  if (!have_ids) throw std::runtime_error("GEN without ids=");
  return r;
}

struct Inbox {
  std::mutex m;
  std::condition_variable cv;
  std::deque<std::string> lines;
  bool eof = false;
  std::set<long> cancelled;
  bool is_cancelled(long id) {
    std::lock_guard<std::mutex> g(m);
    return cancelled.count(id) > 0;
  }
};

// Raw read(2) on fd 0, not std::cin: the thread is detached and may still be blocked in read() when the process
// exits after QUIT; a stdio/iostream reader would hold the stream lock there and exit-time stream teardown would
// wait on it forever (observed: a QUIT engine that never exited). The Inbox is heap-allocated and never freed.
void reader(Inbox* in) {
  std::string buf;
  char chunk[1 << 16];
  for (;;) {
    ssize_t r = ::read(0, chunk, sizeof chunk);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) break;
    buf.append(chunk, size_t(r));
    size_t start = 0, nl;
    while ((nl = buf.find('\n', start)) != std::string::npos) {
      std::string line = buf.substr(start, nl - start);
      start = nl + 1;
      if (!line.empty() && line.back() == '\r') line.pop_back();
      std::lock_guard<std::mutex> g(in->m);
      if (line.rfind("CANCEL ", 0) == 0) {
        in->cancelled.insert(std::atol(line.c_str() + 7));
        continue;
      }
      in->lines.push_back(std::move(line));
      in->cv.notify_one();
    }
    buf.erase(0, start);
  }
  std::lock_guard<std::mutex> g(in->m);
  in->eof = true;
  in->cv.notify_one();
}

// One in-memory checkpoint slot: the engine's non-KV state (+ partial block, + drafter context) at a committed
// position n on the live path. Invariant: every valid slot has n <= the live committed length and its path is a
// prefix of the live history (slots above a rewind target are dropped).
struct Slot {
  int n = -1;  // -1 = empty
  HostMapped<uint8_t> buf;
  bool has_drafter = false;
  std::vector<float> logits;  // logits of position n - 1 when the slot ends a prompt (a repeated prompt needs no forward)
  uint64_t lru = 0;
  bool sticky = false;        // a server-marked position (end of the system block, ...): evicted last
};

class Server {
 public:
  Server(Engine& e, Drafter* d, const ServeOptions& o) : e_(e), d_(d), o_(o) {
    const size_t sb = serve_checkpoint_bytes(d_);
    slots_.resize(size_t(std::max(0, o_.checkpoints)));
    for (auto& s : slots_) s.buf.alloc(sb);
    if (!o_.bank.dir.empty()) bank_ = std::make_unique<PrefixBank>(o_.bank);
    PromptLookup::Params p = o_.pldp;
    p.kmax = std::min(o_.spc.max_k, 7);
    lookup_ = std::make_unique<PromptLookup>(p);
  }

  int run() {
    Inbox& in = *new Inbox;  // outlives run(): the detached reader may still reference it
    std::thread rd(reader, &in);
    rd.detach();
    {
      J j;
      j.num("max_ctx", e_.config().max_ctx)
          .str("spec", o_.spec_mode)
          .str("drafter", d_ ? d_->name() : "none")
          .num("checkpoints", double(slots_.size()))
          .num("checkpoint_mib", mib(serve_checkpoint_bytes(d_)))
          .num("bank", bank_ ? 1 : 0)
          .num("load_s", e_.stats().load_s)
          .num("slots", e_.stats().slots)
          .num("vram_gib", device_used_gib())
          .num("rss_gib", proc_kb("VmRSS:") / 1048576.0)
          .num("warm_cap_mib", mib(size_t(e_.kv().warm_capacity_units()) * k::kUnitBytes));
      emit("READY " + j.done());
    }
    for (;;) {
      std::string line;
      {
        std::unique_lock<std::mutex> g(in.m);
        in.cv.wait(g, [&] { return !in.lines.empty() || in.eof; });
        if (in.lines.empty()) break;  // stdin closed
        line = std::move(in.lines.front());
        in.lines.pop_front();
      }
      if (line == "QUIT") break;
      if (line.empty()) continue;
      try {
        if (line == "RESET") {
          do_reset();
          std::fprintf(stderr, "[serve] reset\n");
          emit("OK RESET");
        } else if (line == "STATS") {
          emit("STATS " + stats_json());
        } else if (line.rfind("DUMPSTATE ", 0) == 0) {
          e_.dump_state(line.substr(10));
          emit("OK DUMPSTATE");
        } else if (line.rfind("GEN ", 0) == 0) {
          Request r;
          try {
            r = parse_gen(line);
          } catch (const std::exception& ex) {
            emit("ERR 0 " + std::string(ex.what()));
            continue;
          }
          try {
            generate(r, in);
          } catch (const std::exception& ex) {
            std::fprintf(stderr, "[serve] request %ld failed: %s (context reset)\n", r.id, ex.what());
            emit("ERR " + std::to_string(r.id) + " " + ex.what());
            do_reset();  // a failure here is fatal (outer catch): the engine exits and the server reports it
          }
          std::lock_guard<std::mutex> g(in.m);
          in.cancelled.erase(in.cancelled.begin(), in.cancelled.upper_bound(r.id));
        } else {
          emit("ERR 0 unknown command");
        }
      } catch (const std::exception& ex) {
        std::fprintf(stderr, "[serve] fatal: %s\n", ex.what());
        emit("ERR 0 fatal: " + std::string(ex.what()));
        return 1;
      }
    }
    if (o_.profile_save) e_.save_profile();
    std::fprintf(stderr, "[serve] exit: %llu requests, %llu prompt tokens prefilled, %llu generated\n",
                 (unsigned long long)served_, (unsigned long long)tot_prefilled_, (unsigned long long)tot_generated_);
    return 0;
  }

 private:
  Engine& e_;
  Drafter* d_;
  ServeOptions o_;
  std::vector<Slot> slots_;
  std::unique_ptr<PrefixBank> bank_;
  std::unique_ptr<PromptLookup> lookup_;
  uint64_t clock_ = 0, served_ = 0, tot_prefilled_ = 0, tot_generated_ = 0, tot_reused_ = 0;
  bool tainted_ = false;  // the live state holds an image prompt (placeholder ids are not content): reset first
  uint64_t bank_node_ = 0;  // bank node of the live path (parent for the next save)

  void drop_slots_above(int n) {
    for (auto& s : slots_)
      if (s.n > n) {
        s.n = -1;
        s.logits.clear();
        s.logits.shrink_to_fit();
      }
  }
  void do_reset() {
    e_.reset();
    drop_slots_above(-1);
    tainted_ = false;
    bank_node_ = 0;
  }

  void take_checkpoint(int n, const float* logits, bool sticky) {
    if (slots_.empty() || n <= 0) return;
    Slot* s = nullptr;
    for (auto& x : slots_)
      if (x.n == n) s = &x;  // same position on the same (live) path = the same state
    if (!s)
      for (auto& x : slots_)
        if (x.n < 0) { s = &x; break; }
    if (!s) {  // least recently used, non-sticky first
      for (int pass = 0; pass < 2 && !s; ++pass)
        for (auto& x : slots_)
          if ((pass == 1 || !x.sticky) && (!s || x.lru < s->lru)) s = &x;
    }
    if (s->n != n) {
      e_.states_out(s->buf.dev);
      s->has_drafter = false;
      if (d_) {
        d_->state_out(s->buf.dev + Engine::checkpoint_bytes(), s->buf.host + Engine::checkpoint_bytes());
        s->has_drafter = true;
      }
      s->n = n;
      s->logits.clear();
      s->sticky = sticky;
    }
    s->sticky = s->sticky || sticky;
    if (logits) s->logits.assign(logits, logits + kVocab);
    s->lru = ++clock_;
  }

  std::string stats_json() {
    J j;
    std::string cps = "[";
    for (auto& s : slots_)
      if (s.n >= 0) cps += (cps.size() > 1 ? "," : "") + std::to_string(s.n);
    cps += "]";
    const KvCounters& kc = e_.kv().counters();
    j.num("rss_gib", proc_kb("VmRSS:") / 1048576.0)
        .num("rss_anon_mib", proc_kb("RssAnon:") / 1024.0)
        .num("hwm_gib", proc_kb("VmHWM:") / 1048576.0)
        .num("memavail_gib", mem_available_bytes() / 1073741824.0)
        .num("vram_gib", device_used_gib())
        .num("ctx", e_.n_commit())
        .num("max_ctx", e_.config().max_ctx)
        .raw("checkpoints", cps)
        .num("served", double(served_))
        .num("prefilled", double(tot_prefilled_))
        .num("reused", double(tot_reused_))
        .num("generated", double(tot_generated_))
        .num("warm_alloc_blocks", double(e_.kv().warm_allocated_units()))
        .num("warm_cap_blocks", double(e_.kv().warm_capacity_units()))
        .num("cold_writes", double(kc.cold_writes))
        .num("cold_reads", double(kc.cold_fetches))
        .num("expert_misses", double(e_.stats().expert_misses));
    return j.done();
  }

  void load_mm(const std::string& path, int n_prompt) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("mm: cannot open " + path);
    char mg[4];
    int32_t hd[3];
    if (std::fread(mg, 1, 4, f) != 4 || std::memcmp(mg, "QMM1", 4) || std::fread(hd, 4, 3, f) != 3) {
      std::fclose(f);
      throw std::runtime_error("mm: bad header");
    }
    if (hd[0] != n_prompt) {
      std::fclose(f);
      throw std::runtime_error("mm: token count differs from the prompt");
    }
    std::vector<int> map(hd[0]), pos3(size_t(hd[0]) * 3);
    std::vector<float> rows(size_t(hd[1]) * kHidden);
    const bool ok = std::fread(map.data(), 4, map.size(), f) == map.size() &&
                    std::fread(pos3.data(), 4, pos3.size(), f) == pos3.size() &&
                    std::fread(rows.data(), 4, rows.size(), f) == rows.size();
    std::fclose(f);
    if (!ok) throw std::runtime_error("mm: truncated");
    e_.set_multimodal(map, rows, pos3, hd[2]);
  }

  void generate(Request& r, Inbox& in) {
    const std::string sid = std::to_string(r.id);
    const int len = int(r.prompt.size());
    const int max_ctx = e_.config().max_ctx;
    if (len < 1) { emit("ERR " + sid + " empty prompt"); return; }
    for (int t : r.prompt)
      if (t < 0 || t >= kVocab) { emit("ERR " + sid + " token id out of range"); return; }
    if (len > max_ctx) {
      emit("ERR " + sid + " context_length_exceeded: prompt " + std::to_string(len) + " tokens > max_ctx " +
           std::to_string(max_ctx));
      return;
    }
    if (r.max_tokens < 1) { emit("ERR " + sid + " max must be >= 1"); return; }
    // generating n tokens forwards n - 1 of them: positions len + n - 1 <= max_ctx
    const int room = max_ctx - len + 1;
    const int max_new = std::min(r.max_tokens, room);
    // ---- the request's mode
    std::string mode = r.spec == "default" ? o_.spec_mode : r.spec;
    const bool want_model = mode.rfind("dflash2", 0) == 0 || mode.rfind("mtp", 0) == 0;
    const bool want_pld = mode == "pld" || mode == "dflash2+pld" || mode == "mtp+pld";
    if (mode != "off" && !want_pld && !want_model) { emit("ERR " + sid + " unknown spec mode " + mode); return; }
    if (want_model) {
      const std::string m = mode.substr(0, mode.find('+'));
      if (!d_ || m != d_->name()) {
        emit("ERR " + sid + " spec " + mode + ": the server loaded drafter " + (d_ ? d_->name() : "none"));
        return;
      }
    }
    const bool image = !r.mm.empty();
    if (image && want_model) mode = "pld";  // B5.5: the model drafters assume text positions; PLD is position-free
    const bool use_model = want_model && !image;
    const bool use_pld = want_pld || (image && want_model);
    const bool feed = d_ && !image;  // the loaded model drafter follows every text prompt (draft quality only)
    const double t0 = now_s();
    if (in.is_cancelled(r.id)) {
      emit("PRE " + sid + " " + J().num("start", 0).str("src", "none").num("prompt", len).num("prefilled", 0).done());
      emit("END " + sid + " " + J().str("reason", "cancelled").num("gen_tokens", 0).done());
      return;
    }

    // ---- prefix decision
    int start = 0;
    std::string src = "cold";
    const float* first = nullptr;  // logits of position len - 1 when no forward is needed
    if (image || !r.reuse) {
      do_reset();
    } else {
      // after an image prompt the live state and its checkpoints are never reused (placeholder ids are not content):
      // reset to the empty state first; the prefix bank (text-only nodes) is then consulted exactly as on a fresh
      // engine, i.e. this is the same path as the first request after start
      if (tainted_) do_reset();
      const std::vector<int>& h = e_.history();
      const int nc = e_.n_commit();
      int lcp = 0;
      const int lim = std::min(nc, len);
      while (lcp < lim && h[size_t(lcp)] == r.prompt[size_t(lcp)]) ++lcp;
      // candidates: the live state (its history is a strict prefix of the prompt), a checkpoint on the live path
      // inside the common prefix (one at n == len only with stored logits), the empty state
      int best = 0;
      Slot* bs = nullptr;
      bool live = false;
      if (lcp == nc && nc > 0 && nc < len) { best = nc; live = true; }
      for (auto& s : slots_) {
        if (s.n < 0 || s.n > lcp) continue;
        if (s.n == len && s.logits.empty()) continue;  // would need a forward of the last token
        if (s.n > best) { best = s.n; bs = &s; live = false; }
      }
      // prefix bank: only when it gives a longer prefix than memory
      PrefixBank::Match m;
      if (bank_) m = bank_->lookup(r.prompt, len - 1);
      if (bank_ && m.node && m.pos > best) {
        do_reset();
        std::string note;
        if (bank_->restore(m.node, r.prompt, e_, feed ? d_ : nullptr, note)) {
          start = m.pos;
          src = "bank";
          bank_node_ = m.node;
        } else {
          do_reset();
        }
        std::fprintf(stderr, "[serve] %s bank: %s\n", sid.c_str(), note.c_str());
      } else if (live) {
        start = nc;
        src = "live";
      } else if (bs) {
        if (bs->n < nc) e_.rewind(bs->n, bs->buf.dev);
        if (d_ && bs->has_drafter)
          d_->state_in(bs->buf.dev + Engine::checkpoint_bytes(), bs->buf.host + Engine::checkpoint_bytes());
        drop_slots_above(bs->n);
        bs->lru = ++clock_;
        start = bs->n;
        src = "checkpoint";
        if (start == len) first = bs->logits.data();
      } else {
        do_reset();
      }
      if (bank_ && src != "bank") {
        // the bank node on the live path (parent of the next save): the deepest stored node with pos <= start
        bank_node_ = 0;
        for (uint64_t id : m.on_path)
          if (bank_->node_pos(id) <= start) bank_node_ = id;
      }
    }
    if (image) load_mm(r.mm, len);
    const double t_reuse = now_s();

    // ---- prefill prompt[start, len): chunks end at the snap marks, the bank checkpoints and len
    std::set<int> marks;
    for (int p : r.snap)
      if (p > start && p < len) marks.insert(p);
    std::set<int> bank_cps;
    if (bank_ && o_.bank.save && r.save && !image) {
      bank_cps.insert(len);
      PrefixBank::Match m = bank_->lookup(r.prompt, len - 1);
      if (m.lcp > start && m.lcp < len) bank_cps.insert(m.lcp);  // the branch point of this prompt
    }
    for (int p : bank_cps)
      if (p > start && p < len) marks.insert(p);
    const float* logits = first;
    int done_n = start;
    bool cancelled = false;
    double last_prog = now_s();
    const int chunk = std::max(1, o_.chunk);
    while (done_n < len) {
      if (in.is_cancelled(r.id)) { cancelled = true; break; }
      auto nb = marks.upper_bound(done_n);
      const int B = nb == marks.end() ? len : *nb;
      const int n = std::min(chunk, B - done_n);
      const bool last = done_n + n == len;
      logits = e_.forward(r.prompt.data() + done_n, n, last ? 1 : 0);
      e_.commit(e_.n_total());
      if (feed) d_->prefill_chunk(e_, r.prompt.data(), marks.count(B) ? B : len, done_n, n);
      done_n += n;
      if (marks.count(done_n)) {
        HIP_CHECK(hipStreamSynchronize(e_.stream()));
        take_checkpoint(done_n, nullptr, true);
        if (bank_cps.count(done_n)) bank_save(done_n, r.prompt, feed);
      }
      if (now_s() - last_prog >= 1.0) {
        last_prog = now_s();
        emit("PROG " + sid + " " + std::to_string(done_n) + " " + std::to_string(len));
      }
    }
    HIP_CHECK(hipStreamSynchronize(e_.stream()));
    const double t_pre = now_s();
    tot_prefilled_ += uint64_t(done_n - start);
    tot_reused_ += uint64_t(start);
    emit("PRE " + sid + " " +
         J().num("start", start).str("src", src).num("prompt", len).num("prefilled", done_n - start)
             .num("reuse_ms", 1e3 * (t_reuse - t0)).num("prefill_ms", 1e3 * (t_pre - t_reuse))
             .str("spec", mode).done());
    if (cancelled) {
      emit("END " + sid + " " + J().str("reason", "cancelled").num("gen_tokens", 0).num("ctx", e_.n_commit()).done());
      ++served_;
      return;
    }
    if (done_n > start) {
      // the prompt end: a checkpoint with the last row's logits (a regenerate / branch needs no forward)
      take_checkpoint(len, logits, false);
      if (bank_cps.count(len)) bank_save(len, r.prompt, feed);
    }
    if (image) tainted_ = true;

    // ---- generation
    Sampler smp(r.sc);
    std::vector<int> out;
    std::vector<float> margins;
    std::string toks_line;
    auto on_tokens = [&](const int* t, int n) {
      toks_line = "TOK " + sid;
      for (int i = 0; i < n; ++i) toks_line += " " + std::to_string(t[i]);
      emit(toks_line);
    };
    auto is_stop = [&](int t) { return std::find(r.stop.begin(), r.stop.end(), t) != r.stop.end(); };
    bool gen_cancelled = false;
    auto cancel_fn = [&]() {
      if (in.is_cancelled(r.id)) { gen_cancelled = true; return true; }
      return false;
    };
    const std::vector<float> first_logits(logits, logits + kVocab);
    const double d0 = now_s();
    SpecStats st;
    const bool spec = use_model || use_pld;
    if (!spec) {
      const float* lg = first_logits.data();
      for (;;) {
        const int t = smp.sample(lg, kVocab);
        out.push_back(t);
        on_tokens(&t, 1);
        if (is_stop(t) || int(out.size()) >= max_new) break;
        if (cancel_fn()) break;
        lg = e_.forward(&t, 1, 1);
        e_.commit(e_.n_total());
      }
    } else {
      GenHooks hk;
      hk.stop_ids = &r.stop;
      hk.on_tokens = on_tokens;
      hk.cancelled = cancel_fn;
      PromptLookup* pl = nullptr;
      if (use_pld) {
        lookup_->reset(r.prompt.data(), len);
        pl = lookup_.get();
      }
      spec_generate(e_, use_model ? d_ : nullptr, pl, smp, o_.spc, first_logits.data(), len, max_new, true, out,
                    margins, st, &hk);
    }
    const double d1 = now_s();
    tot_generated_ += out.size();
    ++served_;
    std::string reason = "length";
    if (!out.empty() && is_stop(out.back())) reason = "stop";
    else if (gen_cancelled) reason = "cancelled";
    const double steps = double(std::max<uint64_t>(1, st.steps));
    J j;
    j.str("reason", reason)
        .num("gen_tokens", double(out.size()))
        .num("decode_ms", 1e3 * (d1 - d0))
        .num("decode_tps", out.size() > 1 ? (out.size() - 1) / std::max(d1 - d0, 1e-9) : 0.0)
        .num("max_new", max_new)
        .num("ctx", e_.n_commit())
        .str("spec", mode)
        .num("steps", double(st.steps))
        .num("accepted", double(st.accepted))
        .num("drafted", double(st.drafted))
        .num("emitted_per_step", spec && st.steps ? double(st.emitted - 1) / steps : 1.0)
        .num("vram_gib", device_used_gib())
        .num("rss_gib", proc_kb("VmRSS:") / 1048576.0)
        .num("memavail_gib", mem_available_bytes() / 1073741824.0);
    emit("END " + sid + " " + j.done());
    std::fprintf(stderr, "[serve] req %s: prompt %d (start %d %s, prefilled %d in %.2f s), gen %zu in %.2f s "
                 "(%.1f tok/s, %s, %s), ctx %d, rss %.2f GiB\n", sid.c_str(), len, start, src.c_str(), done_n - start,
                 t_pre - t_reuse, out.size(), d1 - d0, out.size() > 1 ? (out.size() - 1) / std::max(d1 - d0, 1e-9) : 0.0,
                 mode.c_str(), reason.c_str(), e_.n_commit(), proc_kb("VmRSS:") / 1048576.0);
  }

  void bank_save(int pos, const std::vector<int>& prompt, bool use_model) {
    if (!bank_) return;
    std::vector<int> path(prompt.begin(), prompt.begin() + pos);
    std::string note;
    const uint64_t id = bank_->save(e_, use_model ? d_ : nullptr, bank_node_, path, note);
    if (id) bank_node_ = id;
    std::fprintf(stderr, "[serve] bank checkpoint %d: %s\n", pos, note.c_str());
  }
};

}  // namespace

size_t serve_checkpoint_bytes(const Drafter* d) {
  size_t b = Engine::checkpoint_bytes() + (d ? d->state_bytes() : 0);
  return (b + 4095) & ~size_t(4095);
}

int run_serve(Engine& e, Drafter* d, const ServeOptions& o) {
  // protocol on the original stdout; everything printf'd by the engine goes to stderr from now on
  std::fflush(stdout);
  const int pfd = ::dup(1);
  if (pfd < 0) fail("serve: dup(stdout) failed");
  g_proto = ::fdopen(pfd, "w");
  if (!g_proto) fail("serve: fdopen failed");
  ::dup2(2, 1);
  Server s(e, d, o);
  return s.run();
}

}  // namespace qsr
