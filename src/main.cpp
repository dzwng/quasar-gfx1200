// quasar — Phase-2 CLI (token ids in, greedy token ids out; tokenisation lives in scripts/tok.py).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

#include "engine.hpp"

using namespace qsr;

namespace {

struct DumpWriter {  // per-position residuals + logits (format: ref/qdump.py)
  FILE* f = nullptr;
  explicit DumpWriter(const std::string& path) {
    f = std::fopen(path.c_str(), "wb");
    if (!f) fail("cannot open dump file " + path);
    const int32_t h[4] = {kLayers, kWidth, kVocab, 0};
    std::fwrite("QDMP0001", 1, 8, f);
    std::fwrite(h, 4, 4, f);
  }
  void write(int pos, int tok, const float* resid, const float* logits) {
    const int32_t h[2] = {pos, tok};
    std::fwrite(h, 4, 2, f);
    std::fwrite(resid, 4, size_t(kLayers) * kWidth, f);
    std::fwrite(logits, 4, size_t(kVocab), f);
  }
  ~DumpWriter() {
    if (f) std::fclose(f);
  }
};

struct LogitWriter {  // QLOG0001: int32 count placeholder, then (int32 pos, float[vocab]) records
  FILE* f = nullptr;
  int n = 0;
  explicit LogitWriter(const std::string& path) {
    f = std::fopen(path.c_str(), "wb");
    if (!f) fail("cannot open " + path);
    const int32_t h[2] = {kVocab, 0};
    std::fwrite("QLOG0001", 1, 8, f);
    std::fwrite(h, 4, 2, f);
  }
  void write(int pos, const float* l) {
    const int32_t p = pos;
    std::fwrite(&p, 4, 1, f);
    std::fwrite(l, 4, size_t(kVocab), f);
    ++n;
  }
  ~LogitWriter() {
    if (f) std::fclose(f);
  }
};

std::vector<int> read_ids(const std::string& path) {
  std::ifstream in(path);
  if (!in) fail("cannot open tokens file " + path);
  std::vector<int> v;
  long long x;
  while (in >> x) v.push_back(int(x));
  return v;
}

long proc_kb(const char* key) {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line))
    if (line.rfind(key, 0) == 0) return std::atol(line.c_str() + std::strlen(key));
  return -1;
}

int argmax(const float* x, int n, float* margin) {
  int b = 0;
  for (int i = 1; i < n; ++i)
    if (x[i] > x[b]) b = i;  // ties -> lower index
  float second = -INFINITY;
  for (int i = 0; i < n; ++i)
    if (i != b && x[i] > second) second = x[i];
  if (margin) *margin = x[b] - second;
  return b;
}

bool finite_all(const float* x, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!std::isfinite(x[i])) return false;
  return true;
}

uint64_t fnv(const float* x, size_t n) {
  const auto* p = reinterpret_cast<const uint8_t*>(x);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n * 4; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

double vram_used_gib() {
  size_t fr = 0, tot = 0;
  HIP_CHECK(hipMemGetInfo(&fr, &tot));
  return gib(tot - fr);
}

void usage() {
  std::fprintf(stderr,
               "usage: quasar --tokens FILE [--gen N] [--max-ctx N] [--expert-slots N] [--prefill-chunk N]\n"
               "  outputs : [--out-tokens F] [--dump-layers F --dump-from P] [--dump-logits F] [--dump-state F]\n"
               "            [--dump-state-prefill F]  (full state after the prompt: GDN/conv/PLE, KV units, keys)\n"
               "            [--record-decisions F] [--no-stop]\n"
               "  KV      : [--kv-mode paged|contiguous] [--kv-hot-mib N | --kv-hot-blocks N]\n"
               "            [--kv-warm-mib N | --kv-warm-blocks N] [--kv-cold-dir D] [--kv-stage-units N]\n"
               "            [--host-staging]  (never use the device single-row gather)\n"
               "  tests   : [--repeat-gen]  generate uncommitted, roll back, regenerate committed: bitwise compare\n"
               "  misc    : [--model DIR] [--ple uring|pread] [--quiet]\n");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    EngineConfig cfg;
    cfg.expert_slots = 4096;
    const char* envm = std::getenv("MODEL");
    cfg.model_dir = envm ? envm : "/home/zwng/Documents/Models/qwen4-35b-a3b/uncens--dealignai--nvfp4";
    std::string tokens_path, dump_path, out_tokens, logits_path, state_path, pstate_path, dec_path;
    int gen = 0, dump_from = 0, chunk = 512;
    bool stop = true, repeat = false;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) { usage(); fail("missing value for " + a); }
        return argv[++i];
      };
      if (a == "--model") cfg.model_dir = next();
      else if (a == "--tokens") tokens_path = next();
      else if (a == "--gen") gen = std::stoi(next());
      else if (a == "--dump-layers") dump_path = next();
      else if (a == "--dump-from") dump_from = std::stoi(next());
      else if (a == "--dump-logits") logits_path = next();
      else if (a == "--dump-state") state_path = next();
      else if (a == "--dump-state-prefill") pstate_path = next();
      else if (a == "--record-decisions") dec_path = next();
      else if (a == "--max-ctx") cfg.max_ctx = std::stoi(next());
      else if (a == "--expert-slots") cfg.expert_slots = std::stoi(next());
      else if (a == "--prefill-chunk") chunk = std::stoi(next());
      else if (a == "--out-tokens") out_tokens = next();
      else if (a == "--no-stop") stop = false;
      else if (a == "--repeat-gen") repeat = true;
      else if (a == "--ple") cfg.ple_uring = next() != "pread";
      else if (a == "--quiet") cfg.verbose = false;
      else if (a == "--kv-mode") {
        const std::string m = next();
        if (m != "paged" && m != "contiguous") fail("--kv-mode paged|contiguous");
        cfg.kv.paged = m == "paged";
      } else if (a == "--kv-hot-mib") cfg.kv.hot_units = std::stoll(next()) * 128;
      else if (a == "--kv-hot-blocks") cfg.kv.hot_units = std::stoll(next());
      else if (a == "--kv-warm-mib") cfg.kv.warm_units = std::stoll(next()) * 128;
      else if (a == "--kv-warm-blocks") cfg.kv.warm_units = std::stoll(next());
      else if (a == "--kv-cold-dir") cfg.kv.cold_dir = next();
      else if (a == "--kv-stage-units") cfg.kv.stage_units = std::stoi(next());
      else if (a == "--host-staging") cfg.host_staging_only = true;
      else if (a == "-h" || a == "--help") { usage(); return 0; }
      else { usage(); fail("unknown argument " + a); }
    }
    if (tokens_path.empty()) { usage(); return 2; }
    std::vector<int> prompt = read_ids(tokens_path);
    if (prompt.empty()) fail("empty prompt");
    if (int(prompt.size()) + gen > cfg.max_ctx) fail("prompt + gen exceeds --max-ctx");
    chunk = std::max(1, chunk);
    cfg.max_rows = chunk;

    HIP_CHECK(hipSetDevice(0));
    const double vram0 = vram_used_gib();
    Engine eng(cfg);
    const EngineStats& s0 = eng.stats();
    std::printf("[quasar] load %.2f s (dense upload %.2f s, %.2f GiB BF16), PLE backend %s %s\n", s0.load_s,
                s0.upload_s, gib(s0.dense_bytes), eng.ple_backend(), eng.ple_note().c_str());
    std::printf("[quasar] KV %s\n", eng.kv().describe().c_str());
    std::printf("[quasar] VRAM engine arena %.3f GiB:", gib(eng.arena().total()));
    for (auto& c : eng.arena().by_category()) std::printf(" %s=%.1fMiB", c.first.c_str(), mib(c.second));
    double vram_peak = vram_used_gib();
    std::printf("\n[quasar] VRAM device used after load %.3f GiB (before start %.3f GiB)\n", vram_peak, vram0);
    if (!dec_path.empty()) eng.record_decisions(true);

    std::unique_ptr<DumpWriter> dw;
    if (!dump_path.empty()) dw = std::make_unique<DumpWriter>(dump_path);
    std::unique_ptr<LogitWriter> lw;
    if (!logits_path.empty()) lw = std::make_unique<LogitWriter>(logits_path);
    bool all_finite = true;

    // ---- prompt
    auto t0 = std::chrono::steady_clock::now();
    const float* logits = nullptr;
    if (dw) {  // positions >= dump_from in chunks of <= 8 with residual capture (bit-identical to any chunking)
      std::vector<float> resid(size_t(8) * kLayers * kWidth);
      size_t i = 0;
      while (i < prompt.size()) {
        const bool dumping = int(i) >= dump_from;
        size_t n = dumping ? std::min<size_t>(std::min(chunk, 8), prompt.size() - i)
                           : std::min<size_t>(size_t(chunk), std::min(prompt.size(), size_t(dump_from)) - i);
        const int nl = dumping ? int(n) : (i + n == prompt.size() ? 1 : 0);
        logits = eng.forward(prompt.data() + i, int(n), nl, dumping ? resid.data() : nullptr);
        eng.commit(eng.n_total());
        if (dumping)
          for (size_t r = 0; r < n; ++r) {
            all_finite &= finite_all(logits + r * kVocab, kVocab) &&
                          finite_all(resid.data() + r * kLayers * kWidth, size_t(kLayers) * kWidth);
            dw->write(int(i + r), prompt[i + r], resid.data() + r * kLayers * kWidth, logits + r * kVocab);
          }
        i += n;
        if (dumping && i == prompt.size()) logits = logits + (n - 1) * kVocab;
      }
    } else {
      logits = eng.prefill(prompt, chunk);
    }
    all_finite &= finite_all(logits, kVocab);
    auto t1 = std::chrono::steady_clock::now();
    vram_peak = std::max(vram_peak, vram_used_gib());
    const EngineStats sp = eng.stats();
    if (lw) lw->write(int(prompt.size()) - 1, logits);
    if (!pstate_path.empty()) eng.dump_state(pstate_path);

    // ---- generation
    std::vector<int> seq = prompt, generated;
    std::vector<float> margins;
    std::vector<uint64_t> hashA;
    Engine::Snapshot snap;
    if (repeat) eng.snapshot(snap);
    std::vector<float> resid(dw ? size_t(kLayers) * kWidth : 0);
    std::vector<float> first_logits(logits, logits + kVocab);
    auto gen_loop = [&](bool commit, std::vector<int>& out, std::vector<float>& mg, std::vector<uint64_t>& hs,
                        LogitWriter* lwp, DumpWriter* dwp) {
      const float* lg = first_logits.data();
      for (int g = 0; g < gen; ++g) {
        float margin = 0.f;
        const int nxt = argmax(lg, kVocab, &margin);
        out.push_back(nxt);
        mg.push_back(margin);
        if ((stop && (nxt == 248046 || nxt == 248044)) || g == gen - 1) break;
        lg = eng.forward(&nxt, 1, 1, dwp ? resid.data() : nullptr);
        if (commit) eng.commit(eng.n_total());
        all_finite &= finite_all(lg, kVocab);
        hs.push_back(fnv(lg, kVocab));
        if (lwp) lwp->write(eng.n_total() - 1, lg);
        if (dwp) dwp->write(eng.n_total() - 1, nxt, resid.data(), lg);
      }
    };
    std::vector<uint64_t> hashB;
    std::vector<int> genB;
    std::vector<float> mB;
    double tA = 0, tB = 0;
    EngineStats sA{}, sB{};
    if (repeat) {
      // pass A: uncommitted rows (frontier only), then exact rollback; pass B: committed, must be bit-identical
      auto a0 = std::chrono::steady_clock::now();
      gen_loop(false, generated, margins, hashA, nullptr, nullptr);
      auto a1 = std::chrono::steady_clock::now();
      sA = eng.stats();
      vram_peak = std::max(vram_peak, vram_used_gib());
      eng.restore(snap);
      gen_loop(true, genB, mB, hashB, lw.get(), dw.get());
      auto a2 = std::chrono::steady_clock::now();
      sB = eng.stats();
      tA = std::chrono::duration<double>(a1 - a0).count();
      tB = std::chrono::duration<double>(a2 - a1).count();
    } else {
      gen_loop(true, generated, margins, hashA, lw.get(), dw.get());
    }
    auto t2 = std::chrono::steady_clock::now();
    vram_peak = std::max(vram_peak, vram_used_gib());
    seq.insert(seq.end(), generated.begin(), generated.end());

    const double tp = std::chrono::duration<double>(t1 - t0).count();
    const double tg = std::chrono::duration<double>(t2 - t1).count();
    if (gen == 0) {
      float margin = 0.f;
      const int nxt = argmax(logits, kVocab, &margin);
      std::printf("[quasar] next-token argmax %d (margin %.4f)\n", nxt, margin);
    }
    if (!generated.empty()) {
      std::printf("[quasar] generated ids:");
      for (int t : generated) std::printf(" %d", t);
      std::printf("\n[quasar] margins:");
      for (float m : margins) std::printf(" %.4f", m);
      std::printf("\n");
    }
    if (!out_tokens.empty()) {
      std::ofstream o(out_tokens);
      for (size_t i = 0; i < seq.size(); ++i) o << seq[i] << (i + 1 < seq.size() ? " " : "\n");
    }
    if (!state_path.empty()) eng.dump_state(state_path);
    if (!dec_path.empty()) {
      eng.write_decisions(dec_path);
      std::printf("[quasar] decisions: %zu positions -> %s\n", eng.decisions().size(), dec_path.c_str());
    }
    const EngineStats& s = eng.stats();
    std::printf("[quasar] prompt %zu tok in %.3f s (%.2f tok/s), gen %zu tok in %.3f s (%.2f tok/s)\n", prompt.size(),
                tp, prompt.size() / std::max(tp, 1e-9), generated.size(), tg,
                generated.size() > 1 ? (generated.size() - 1) / std::max(tg, 1e-9) : 0.0);
    std::printf("[quasar] prefill: expert misses %llu (host upload %.3f s), moe wait %.3f s, qsa wait %.3f s\n",
                (unsigned long long)sp.expert_misses, sp.expert_upload_s, sp.moe_wait_s, sp.qsa_wait_s);
    if (repeat) {
      const bool same = hashA == hashB && generated == genB;
      const double nA = double(std::max<size_t>(1, hashA.size())), nB = double(std::max<size_t>(1, hashB.size()));
      std::printf("[quasar] repeat-gen: pass A (uncommitted) %zu steps %.3f s = %.2f ms/tok, expert misses %llu, "
                  "host upload %.3f s\n", hashA.size(), tA, 1e3 * tA / nA,
                  (unsigned long long)(sA.expert_misses - sp.expert_misses), sA.expert_upload_s - sp.expert_upload_s);
      std::printf("[quasar] repeat-gen: pass B (committed, after rollback) %zu steps %.3f s = %.2f ms/tok, expert "
                  "misses %llu, host upload %.3f s, moe wait %.3f s\n", hashB.size(), tB, 1e3 * tB / nB,
                  (unsigned long long)(sB.expert_misses - sA.expert_misses), sB.expert_upload_s - sA.expert_upload_s,
                  sB.moe_wait_s - sA.moe_wait_s);
      std::printf("[quasar] repeat-gen: rollback bit-exact %s (%zu logit rows compared, tokens %s)\n",
                  same ? "PASS" : "FAIL", hashA.size(), generated == genB ? "equal" : "DIFFER");
    }
    std::printf("[quasar] experts: hits %llu misses %llu (host pack+DMA issue %.3f s), moe wait %.3f s, qsa wait "
                "%.3f s, PLE read %.3f s, forwards %llu rows %llu\n",
                (unsigned long long)s.expert_hits, (unsigned long long)s.expert_misses, s.expert_upload_s,
                s.moe_wait_s, s.qsa_wait_s, s.ple_read_s, (unsigned long long)s.forwards,
                (unsigned long long)s.rows);
    const KvCounters& kc = eng.kv().counters();
    std::printf("[quasar] kv: hot hits %llu misses %llu evictions %llu | warm writes %llu fetches(warm->hot) %llu "
                "evictions %llu | cold writes %llu fetches(cold->warm) %llu | host gathers %llu (units %llu) device "
                "gathers %llu | bytes h2d %.1f MiB d2h %.1f MiB d2d %.1f MiB cold-read %.1f MiB cold-write %.1f MiB "
                "| syncs %llu | warm alloc %lld/%lld blocks | cold %s\n",
                (unsigned long long)kc.hot_hits, (unsigned long long)kc.hot_misses,
                (unsigned long long)kc.hot_evictions, (unsigned long long)kc.warm_writes,
                (unsigned long long)kc.warm_fetches, (unsigned long long)kc.warm_evictions,
                (unsigned long long)kc.cold_writes, (unsigned long long)kc.cold_fetches,
                (unsigned long long)kc.host_gathers, (unsigned long long)kc.gathered_units,
                (unsigned long long)kc.device_gathers, mib(kc.bytes_h2d), mib(kc.bytes_d2h), mib(kc.bytes_d2d),
                mib(kc.bytes_cold_read), mib(kc.bytes_cold_write), (unsigned long long)kc.stream_syncs,
                (long long)eng.kv().warm_allocated_units(), (long long)eng.kv().warm_capacity_units(),
                eng.kv().cold_backend());
    std::printf("[quasar] VRAM device used at end %.3f GiB, peak sampled %.3f GiB (limit 15.6 GiB)\n", vram_used_gib(),
                vram_peak);
    std::printf("[quasar] host RSS %.2f GiB (anon %.2f GiB), peak RSS %.2f GiB\n", proc_kb("VmRSS:") / 1048576.0,
                proc_kb("RssAnon:") / 1048576.0, proc_kb("VmHWM:") / 1048576.0);
    std::printf("[quasar] finite: %s\n", all_finite ? "yes" : "NO (NaN/Inf found)");
    return all_finite ? 0 : 3;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[quasar] error: %s\n", ex.what());
    return 1;
  }
}
