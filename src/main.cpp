// quasar — Phase-2 CLI (token ids in, greedy token ids out; tokenisation lives in scripts/tok.py).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <vector>

#include "dflash2.hpp"
#include "engine.hpp"
#include "mtp.hpp"
#include "prefix_bank.hpp"
#include "sampler.hpp"
#include "serve.hpp"
#include "spec.hpp"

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

int argmax(const float* x, int n, float* margin) { return argmax_margin(x, n, margin); }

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

double vram_used_gib() { return device_used_gib(); }

void usage() {
  std::fprintf(stderr,
               "usage: quasar --tokens FILE [--gen N] [--max-ctx N] [--expert-slots N] [--prefill-chunk N]\n"
               "  outputs : [--out-tokens F] [--dump-layers F --dump-from P] [--dump-logits F] [--dump-state F]\n"
               "            [--dump-state-prefill F]  (full state after the prompt: GDN/conv/PLE, KV units, keys)\n"
               "            [--record-decisions F] [--no-stop]\n"
               "  KV      : [--kv-mode paged|contiguous] [--kv-hot-mib N | --kv-hot-blocks N]\n"
               "            [--kv-warm-mib N | --kv-warm-blocks N] [--kv-cold-dir D] [--kv-stage-units N]\n"
               "            [--host-staging]  (never use the device single-row gather) [--kv-warm-direct on|off]\n"
               "  tests   : [--repeat-gen]  generate uncommitted, roll back, regenerate committed: bitwise compare\n"
               "  experts : [--expert-slots N|auto] [--cache-policy lru|lfu] [--prefetch prefill|router|none] [--miss-group N]\n"
               "            [--expert-profile F] [--no-preload] [--no-profile-save]\n"
               "            [--reserve-mib N (800)] [--vram-ceiling-mib N (15974)] [--vram-margin-mib N (150)]\n"
               "  host    : [--host-reserve-mib N (2048)] [--arena-threads N] [--arena-buffered]\n"
               "            [--arena-pageable-layers N] [--arena-verify N]  (byte-compare N records with the checkpoint)\n"
               "  sampling: [--temperature T (0 = greedy)] [--top-k N (20)] [--top-p P (0.95)] [--seed S]\n"
               "  spec    : [--spec off|dflash2|mtp|pld|dflash2+pld|mtp+pld] [--spec-k N (7)] [--spec-widths 1,2,..] (forced pattern)\n"
               "            [--spec-probe N (8)] [--spec-debug-corrupt P] [--spec-debug-seed S]\n"
               "            [--spec-debug-oracle IDS] (stress: forced (M, kept) schedule from the spec-off output) [--mtp-hnorm full|stream]\n"
               "  vision  : [--mm FILE] (scripts/vision_sidecar.py output: image embeddings + multimodal RoPE positions)\n"
               "            [--draft-vocab N (100000; 0 = full)] (model drafters: draft head over token ids [0, N) only;\n"
               "             back to the full head after 4 of the last 64 tokens fall outside) [--draft-vocab-guard N (4)]\n"
               "            [--pld-nmin N (3)] [--pld-nmax N (5)] [--pld-margin F (0.05)] [--pld-force] (stress: every match drafts)\n"
               "  bank    : [--prefix-bank DIR] (off by default) [--prefix-bank-cap-gib X (64)] [--prefix-min-tokens N (256)]\n"
               "            [--prefix-save end|P1,P2,..,end (end)] [--prefix-interval N (0 = off)] [--prefix-readonly]\n"
               "            [--prefix-save-final] [--prefix-no-verify] [--prefix-disk-reserve-gib X (16)]\n"
               "  transfer: [--host-direct on|off]  (kernels read/write small pinned host buffers directly; off = hipMemcpyAsync)\n"
               "  host    : [--page-cache-mib N (3072)] [--host-extra-mib N (0)] (automatic warm-tier headroom, B5.6)\n"
               "  serve   : [--serve] (long-lived engine: line protocol on stdin/stdout, src/serve.hpp; logs on stderr)\n"
               "            [--serve-checkpoints N (6)] (in-memory checkpoint slots for exact prefix reuse)\n"
               "  misc    : [--model DIR] [--ple uring|pread] [--ple-prefetch on|off] [--timing] [--timing-sample N]\n"
               "            [--quiet]\n");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    EngineConfig cfg;
    int arena_verify = 0;
    int draft_vocab = 100000;  // Phase 5 default: ids >= 100000 are rare in English prose / code (guarded)
    std::string mm_path;
    bool profile_save = true;
    const char* envm = std::getenv("MODEL");
    cfg.model_dir = envm ? envm : "/home/zwng/Documents/Models/qwen4-35b-a3b/uncens--dealignai--nvfp4";
    std::string tokens_path, dump_path, out_tokens, logits_path, state_path, pstate_path, dec_path;
    int gen = 0, dump_from = 0, chunk = 512;
    bool stop = true, repeat = false;
    SamplerConfig scfg;
    SpecConfig spc;
    std::string spec_mode = "off";
    PromptLookup::Params pldp;
    BankConfig bankc;
    std::string bank_save = "end";
    int bank_interval = 0;
    bool bank_save_final = false;
    bool reserve_set = false, mtp_stream = false;
    bool serve = false;
    int serve_checkpoints = 6;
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
      else if (a == "--expert-slots") {
        const std::string v = next();
        cfg.expert_slots = v == "auto" ? -1 : std::stoi(v);
      } else if (a == "--cache-policy") {
        const std::string v = next();
        if (v != "lru" && v != "lfu") fail("--cache-policy lru|lfu");
        cfg.cache_policy = v == "lru" ? CachePolicy::LRU : CachePolicy::LFU;
      } else if (a == "--prefetch") {
        const std::string v = next();
        if (v != "none" && v != "router" && v != "prefill") fail("--prefetch prefill|router|none");
        cfg.prefetch = v == "router" ? 1 : v == "prefill" ? 2 : 0;
      } else if (a == "--miss-group") cfg.miss_group = std::stoi(next());
      else if (a == "--expert-profile") cfg.expert_profile = next();
      else if (a == "--no-preload") cfg.preload = false;
      else if (a == "--no-profile-save") profile_save = false;
      else if (a == "--reserve-mib") { cfg.vram_reserve_mib = std::stod(next()); reserve_set = true; }
      else if (a == "--temperature") scfg.temperature = std::stof(next());
      else if (a == "--top-k") scfg.top_k = std::stoi(next());
      else if (a == "--top-p") scfg.top_p = std::stof(next());
      else if (a == "--seed") scfg.seed = std::stoull(next());
      else if (a == "--spec") {
        spec_mode = next();
        if (spec_mode != "off" && spec_mode != "dflash2" && spec_mode != "mtp" && spec_mode != "pld" &&
            spec_mode != "dflash2+pld" && spec_mode != "mtp+pld")
          fail("--spec off|dflash2|mtp|pld|dflash2+pld|mtp+pld");
      } else if (a == "--spec-k") spc.max_k = std::stoi(next());
      else if (a == "--spec-probe") spc.probe_every = std::stoi(next());
      else if (a == "--spec-widths") {
        std::stringstream ss(next());
        std::string tok;
        while (std::getline(ss, tok, ',')) spc.widths.push_back(std::stoi(tok));
      } else if (a == "--spec-debug-corrupt") spc.corrupt = std::stod(next());
      else if (a == "--spec-debug-oracle") spc.oracle = read_ids(next());
      else if (a == "--spec-debug-seed") spc.debug_seed = std::stoull(next());
      else if (a == "--draft-vocab") draft_vocab = std::stoi(next());
      else if (a == "--draft-vocab-guard") spc.vocab_guard = std::stoi(next());
      else if (a == "--mm") mm_path = next();
      else if (a == "--pld-nmin") pldp.nmin = std::stoi(next());
      else if (a == "--pld-nmax") pldp.nmax = std::stoi(next());
      else if (a == "--pld-margin") pldp.margin = std::stod(next());
      else if (a == "--pld-force") pldp.force = true;
      else if (a == "--prefix-bank") bankc.dir = next();
      else if (a == "--prefix-bank-cap-gib") bankc.cap_gib = std::stod(next());
      else if (a == "--prefix-min-tokens") bankc.min_tokens = std::stoi(next());
      else if (a == "--prefix-save") bank_save = next();
      else if (a == "--prefix-interval") bank_interval = std::stoi(next());
      else if (a == "--prefix-readonly") bankc.save = false;
      else if (a == "--prefix-save-final") bank_save_final = true;
      else if (a == "--prefix-no-verify") bankc.verify = false;
      else if (a == "--prefix-disk-reserve-gib") bankc.disk_reserve_gib = std::stod(next());
      else if (a == "--mtp-hnorm") {
        const std::string v = next();
        if (v != "full" && v != "stream") fail("--mtp-hnorm full|stream");
        mtp_stream = v == "stream";
      }
      else if (a == "--vram-ceiling-mib") cfg.vram_ceiling_mib = std::stod(next());
      else if (a == "--vram-margin-mib") cfg.vram_margin_mib = std::stod(next());
      else if (a == "--host-reserve-mib") cfg.host_reserve_mib = std::stod(next());
      else if (a == "--page-cache-mib") cfg.page_cache_mib = std::stod(next());
      else if (a == "--host-extra-mib") cfg.extra_host_mib += std::stod(next());
      else if (a == "--serve") serve = true;
      else if (a == "--serve-checkpoints") serve_checkpoints = std::stoi(next());
      else if (a == "--arena-threads") cfg.arena.threads = std::stoi(next());
      else if (a == "--arena-buffered") cfg.arena.direct_io = false;
      else if (a == "--arena-pageable-layers") cfg.arena.force_pageable_layers = std::stoi(next());
      else if (a == "--arena-verify") arena_verify = std::stoi(next());
      else if (a == "--ple-prefetch") cfg.ple_prefetch = next() != "off";
      else if (a == "--timing") cfg.timing = true;
      else if (a == "--timing-sample") { cfg.timing = true; cfg.timing_sample = std::stoi(next()); }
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
      else if (a == "--host-direct") cfg.host_direct = next() != "off";
      else if (a == "--kv-warm-direct") cfg.kv.warm_direct = next() != "off";
      else if (a == "-h" || a == "--help") { usage(); return 0; }
      else { usage(); fail("unknown argument " + a); }
    }
    if (tokens_path.empty() && !serve) { usage(); return 2; }
    std::vector<int> prompt;
    if (!serve) {
      prompt = read_ids(tokens_path);
      if (prompt.empty()) fail("empty prompt");
      if (int(prompt.size()) + gen > cfg.max_ctx) fail("prompt + gen exceeds --max-ctx");
    }
    chunk = std::max(1, chunk);
    cfg.max_rows = chunk;
    const bool spec_on = spec_mode != "off";
    const bool use_pld = spec_mode == "pld" || spec_mode == "dflash2+pld" || spec_mode == "mtp+pld";
    const std::string model_drafter = spec_mode.rfind("dflash2", 0) == 0 ? "dflash2"
                                      : spec_mode.rfind("mtp", 0) == 0   ? "mtp"
                                                                          : "";
    std::unique_ptr<Drafter> drafter;
    std::unique_ptr<PromptLookup> lookup;
    if (use_pld) {
      pldp.kmax = std::min(spc.max_k, 7);
      lookup = std::make_unique<PromptLookup>(pldp);
    }
    // B5.6: host headroom of the automatic warm-tier size (placement only)
    if (model_drafter == "dflash2") cfg.drafter_host_mib = 790.0;   // $MODEL/dflash2 weights (BF16)
    if (model_drafter == "mtp") cfg.drafter_host_mib = 1670.0;      // mtp.* tensors (BF16, incl. 256 experts)
    if (!bankc.dir.empty()) cfg.extra_host_mib += 512.0;            // bank write-behind window + chunk buffers
    if (serve) {
      // per-request PLD needs the verify buffers; the checkpoint slots are pinned host memory
      if (!dump_path.empty() || repeat || !dec_path.empty() || !mm_path.empty())
        fail("--serve: --dump-layers / --repeat-gen / --record-decisions / --mm are CLI tools");
      cfg.spec = true;
      cfg.extra_host_mib += serve_checkpoints * mib(Engine::checkpoint_bytes() + (16u << 20));
    }
    if (spec_on || serve) {
      if (!dump_path.empty() || repeat) fail("--spec: --dump-layers / --repeat-gen are spec-off tools");
      cfg.spec = true;
      if (!model_drafter.empty() && !reserve_set) cfg.vram_reserve_mib = 128.0;
      if (model_drafter.empty() && !reserve_set) cfg.vram_reserve_mib = serve ? 128.0 : 800.0;  // PLD only: no drafter VRAM
      cfg.before_cache = [&](Engine& e) {
        if (model_drafter == "dflash2") {
          drafter = std::make_unique<Dflash2>(e);
          e.set_taps(true);
        } else if (model_drafter == "mtp") {
          drafter = std::make_unique<Mtp>(e, mtp_stream);
        }
        if (drafter) drafter->set_draft_vocab(draft_vocab);
      };
    }
    Sampler sampler(scfg);

    HIP_CHECK(hipSetDevice(0));
    const double vram0 = vram_used_gib();
    const long long avail_start = mem_available_bytes();
    Engine eng(cfg);
    const EngineStats& s0 = eng.stats();
    std::printf("[quasar] load %.2f s (expert arena %.2f s, dense upload %.2f s = %.2f GiB BF16, cache init %.2f s), "
                "PLE backend %s %s\n", s0.load_s, s0.arena_s, s0.upload_s, gib(s0.dense_bytes), s0.cache_init_s,
                eng.ple_backend(), eng.ple_note().c_str());
    {
      const HostArenaStats& ha = eng.host_arena().stats();
      std::printf("[arena] %d experts x %zu B = %.3f GiB host: pinned layers %d, pageable layers %d; alloc %.2f s, "
                  "fill %.2f s (%.2f GB/s, %s, %zu pieces, %.2f GiB read); MemAvailable %.2f -> %.2f GiB\n",
                  kLayers * kExperts, ExpertRecord::kBytes, gib(HostArena::bytes()), ha.pinned_layers,
                  ha.pageable_layers, ha.alloc_s, ha.fill_s, ha.bytes_read / std::max(ha.fill_s, 1e-9) / 1e9,
                  ha.direct_io ? "O_DIRECT" : "buffered+fadvise", ha.pieces, gib(ha.bytes_read),
                  ha.mem_available_before / 1073741824.0, ha.mem_available_after / 1073741824.0);
      if (arena_verify) {
        const double tv = now_s();
        int checked = 0;
        const int bad = eng.host_arena().verify(*std::make_unique<ShardSet>(cfg.model_dir), arena_verify, &checked);
        std::printf("[arena] verify: %d records byte-compared with pack_expert(checkpoint): %d mismatching (%s), "
                    "%.1f s\n", checked, bad, bad ? "FAIL" : "PASS", now_s() - tv);
        if (bad) return 4;
      }
    }
    std::printf("[cache] slots %d (%.3f GiB, %s) policy %s, prefetch %s, miss group %d; device used before slots "
                "%.3f GiB, copy stream %.1f MiB, reserve %.0f MiB, ceiling %.0f MiB, margin %.0f MiB; resident "
                "after preload %d\n", s0.slots, s0.slots_gib, cfg.expert_slots > 0 ? "fixed" : "auto",
                cfg.cache_policy == CachePolicy::LRU ? "lru" : "lfu", cfg.prefetch == 1 ? "router (all forwards)" : cfg.prefetch == 2 ? "router (prefill only)" : "none",
                cfg.miss_group, s0.vram_used_before_slots_gib, s0.copy_stream_mib, cfg.vram_reserve_mib,
                cfg.vram_ceiling_mib, cfg.vram_margin_mib, eng.cache().resident_count());
    std::printf("[quasar] KV %s\n", eng.kv().describe().c_str());
    if (spec_on)
      std::printf("[spec] mode %s: %s%s; max k %d, widths %s, corrupt %.3f; sampling T=%.3f top-k %d top-p %.3f seed %llu\n",
                  spec_mode.c_str(), drafter ? drafter->describe().c_str() : "no model drafter",
                  lookup ? " + prompt lookup (PLD, host only)" : "", spc.max_k,
                  spc.widths.empty() ? "adaptive" : "forced", spc.corrupt, scfg.temperature, scfg.top_k, scfg.top_p,
                  (unsigned long long)scfg.seed);
    std::printf("[quasar] VRAM engine arena %.3f GiB:", gib(eng.arena().total()));
    for (auto& c : eng.arena().by_category()) std::printf(" %s=%.1fMiB", c.first.c_str(), mib(c.second));
    double vram_peak = vram_used_gib();
    std::printf("\n[quasar] VRAM device used after load %.3f GiB (before start %.3f GiB)\n", vram_peak, vram0);
    if (serve) {
      ServeOptions so;
      so.spec_mode = spec_mode;
      so.checkpoints = serve_checkpoints;
      so.chunk = chunk;
      so.spc = spc;
      so.pldp = pldp;
      so.bank = bankc;
      so.profile_save = profile_save;
      std::fflush(stdout);
      return run_serve(eng, drafter.get(), so);
    }
    if (!dec_path.empty()) eng.record_decisions(true);
    if (!mm_path.empty()) {  // Phase 5 vision sidecar: "QMM1" n_tok n_rows delta | map[n_tok] | pos3[3 n_tok] | rows
      if (!model_drafter.empty()) fail("--mm: the model drafters assume text positions; use --spec off or pld");
      if (!bankc.dir.empty()) fail("--mm: no prefix bank (image placeholders are not content-addressed)");
      FILE* f = std::fopen(mm_path.c_str(), "rb");
      if (!f) fail("--mm: cannot open " + mm_path);
      char mg[4];
      int32_t hd[3];
      if (std::fread(mg, 1, 4, f) != 4 || std::memcmp(mg, "QMM1", 4) || std::fread(hd, 4, 3, f) != 3)
        fail("--mm: bad header");
      if (hd[0] != int(prompt.size())) fail("--mm: token count differs from --tokens");
      std::vector<int> map(hd[0]), pos3(size_t(hd[0]) * 3);
      std::vector<float> rows(size_t(hd[1]) * kHidden);
      if (std::fread(map.data(), 4, map.size(), f) != map.size() || std::fread(pos3.data(), 4, pos3.size(), f) != pos3.size() ||
          std::fread(rows.data(), 4, rows.size(), f) != rows.size())
        fail("--mm: truncated");
      std::fclose(f);
      int ninj = 0;
      for (int r : map) ninj += r >= 0;
      eng.set_multimodal(map, rows, pos3, hd[2]);
      std::printf("[mm] %d injected embedding rows (FP32), multimodal RoPE over %d prompt positions, then position "
                  "+ %d\n", ninj, hd[0], hd[2]);
    }

    std::unique_ptr<DumpWriter> dw;
    if (!dump_path.empty()) dw = std::make_unique<DumpWriter>(dump_path);
    std::unique_ptr<LogitWriter> lw;
    if (!logits_path.empty()) lw = std::make_unique<LogitWriter>(logits_path);
    bool all_finite = true;

    // ---- prefix bank: longest stored prefix -> restore, checkpoints to save during the prefill
    std::unique_ptr<PrefixBank> bank;
    uint64_t bank_node = 0;
    int start = 0;
    std::map<int, uint64_t> bank_existing;  // position -> node already stored on this prompt's path
    std::set<int> cps;                      // checkpoint positions to save (prefill chunks end there)
    double restore_s = 0;
    if (!bankc.dir.empty()) {
      if (dw || repeat || !dec_path.empty()) fail("--prefix-bank: not with --dump-layers / --repeat-gen / --record-decisions");
      bankc.verbose = cfg.verbose;
      bank = std::make_unique<PrefixBank>(bankc);
      std::printf("[bank] %s\n", bank->describe().c_str());
      const double tb = now_s();
      PrefixBank::Match m = bank->lookup(prompt, int(prompt.size()) - 1);
      for (uint64_t id : m.on_path) bank_existing[bank->node_pos(id)] = id;
      if (m.node) {
        std::string note;
        if (bank->restore(m.node, prompt, eng, drafter.get(), note)) {
          start = m.pos;
          bank_node = m.node;
        }
        std::printf("[bank] hit: longest stored prefix %d of %zu prompt tokens (longest common prefix %d): %s\n", m.pos,
                    prompt.size(), m.lcp, note.c_str());
      } else {
        std::printf("[bank] miss: no restorable stored prefix (longest common prefix with a stored path %d)\n", m.lcp);
      }
      restore_s = now_s() - tb;
      if (bankc.save) {
        std::stringstream ss(bank_save);
        std::string it;
        while (std::getline(ss, it, ','))
          if (!it.empty()) cps.insert(it == "end" ? int(prompt.size()) : std::stoi(it));
        for (int v = bank_interval; bank_interval > 0 && v <= int(prompt.size()); v += bank_interval) cps.insert(v);
        if (m.lcp > start && m.lcp < int(prompt.size())) cps.insert(m.lcp);  // the branch point of this prompt
        for (auto it2 = cps.begin(); it2 != cps.end();)
          it2 = (*it2 <= start || *it2 > int(prompt.size())) ? cps.erase(it2) : std::next(it2);
        std::printf("[bank] checkpoints this run:");
        for (int c : cps) std::printf(" %d%s", c, bank_existing.count(c) ? "(stored)" : "");
        std::printf("\n");
      }
    }

    // ---- prompt
    auto t0 = std::chrono::steady_clock::now();
    const float* logits = nullptr;
    if (bank) {  // chunked prefill of prompt[start..) with chunks ending at every checkpoint
      size_t i = size_t(start);
      while (i < prompt.size()) {
        auto nb = cps.upper_bound(int(i));
        const int B = nb == cps.end() ? int(prompt.size()) : *nb;
        const int n = std::min(chunk, B - int(i));
        const bool last = i + size_t(n) == prompt.size();
        logits = eng.forward(prompt.data() + i, n, last ? 1 : 0);
        eng.commit(eng.n_total());
        // the drafter treats a checkpoint as the end of the prompt (its context state at B is what a restore needs)
        if (drafter) drafter->prefill_chunk(eng, prompt.data(), cps.count(B) ? B : int(prompt.size()), int(i), n);
        i += size_t(n);
        if (cps.count(int(i))) {
          HIP_CHECK(hipStreamSynchronize(eng.stream()));
          if (bank_existing.count(int(i))) {
            bank_node = bank_existing[int(i)];
            std::printf("[bank] checkpoint %zu already stored\n", i);
          } else {
            std::string note;
            const uint64_t id = bank->save(eng, drafter.get(), bank_node, prompt, note);
            if (id) bank_node = id;
            std::printf("[bank] checkpoint %zu: %s\n", i, note.c_str());
          }
        }
      }
      HIP_CHECK(hipStreamSynchronize(eng.stream()));
    } else if (dw) {  // positions >= dump_from in chunks of <= 8 with residual capture (bit-identical to any chunking)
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
    } else if (spec_on) {  // chunked prefill; the drafter consumes each chunk (taps / final residuals)
      for (size_t i = 0; i < prompt.size(); i += size_t(chunk)) {
        const int n = int(std::min<size_t>(size_t(chunk), prompt.size() - i));
        const bool last = i + size_t(n) == prompt.size();
        logits = eng.forward(prompt.data() + i, n, last ? 1 : 0);
        eng.commit(eng.n_total());
        if (drafter) drafter->prefill_chunk(eng, prompt.data(), int(prompt.size()), int(i), n);
      }
      HIP_CHECK(hipStreamSynchronize(eng.stream()));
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
        int nxt = argmax(lg, kVocab, &margin);
        if (!sampler.greedy()) nxt = sampler.sample(lg, kVocab);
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
    SpecStats sstats;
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
    } else if (spec_on) {
      if (lookup) lookup->reset(prompt.data(), int(prompt.size()));
      spec_generate(eng, drafter.get(), lookup.get(), sampler, spc, first_logits.data(), int(prompt.size()), gen, stop,
                    generated, margins, sstats);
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
    if (bank && bankc.save && bank_save_final && !generated.empty()) {
      // state after the generation: prompt + generated[:-1] (the last emitted token is never forwarded); no drafter
      // state (the drafter has not absorbed the last verify)
      std::vector<int> path(seq.begin(), seq.end() - 1);
      if (int(path.size()) == eng.n_total()) {
        std::string note;
        const uint64_t id = bank->save(eng, nullptr, bank_node, path, note);
        if (id) bank_node = id;
        std::printf("[bank] final checkpoint %d: %s\n", eng.n_total(), note.c_str());
      }
    }
    if (bank)
      std::printf("[bank] restore %.2f s (%.2f GiB), saved %d node(s) %.2f GiB in %.2f s, skipped %d, evicted %d; %s\n",
                  bank->stats().restore_s, gib(bank->stats().restore_bytes), bank->stats().saved,
                  gib(bank->stats().save_bytes), bank->stats().save_s, bank->stats().skipped, bank->stats().evicted,
                  bank->describe().c_str());
    if (!state_path.empty()) eng.dump_state(state_path);
    if (spec_on) std::printf("%s", spec_report(sstats, lookup.get()).c_str());
    if (!sampler.greedy()) std::printf("[quasar] sampler draws %llu\n", (unsigned long long)sampler.draws());
    if (!dec_path.empty()) {
      eng.write_decisions(dec_path);
      std::printf("[quasar] decisions: %zu positions -> %s\n", eng.decisions().size(), dec_path.c_str());
    }
    const EngineStats& s = eng.stats();
    if (bank)
      std::printf("[quasar] prefix bank: %d prompt tokens restored (%.3f s), %zu prefilled\n", start, restore_s,
                  prompt.size() - size_t(start));
    std::printf("[quasar] prompt %zu tok in %.3f s (%.2f tok/s), gen %zu tok in %.3f s (%.2f tok/s)\n", prompt.size(),
                tp, (prompt.size() - size_t(start)) / std::max(tp, 1e-9), generated.size(), tg,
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
                "evictions %llu warm-direct %llu | cold writes %llu fetches(cold->warm) %llu | host gathers %llu (units %llu) device "
                "gathers %llu | bytes h2d %.1f MiB d2h %.1f MiB d2d %.1f MiB cold-read %.1f MiB cold-write %.1f MiB "
                "| syncs %llu | warm alloc %lld/%lld blocks | cold %s\n",
                (unsigned long long)kc.hot_hits, (unsigned long long)kc.hot_misses,
                (unsigned long long)kc.hot_evictions, (unsigned long long)kc.warm_writes,
                (unsigned long long)kc.warm_fetches, (unsigned long long)kc.warm_evictions,
                (unsigned long long)kc.warm_direct,
                (unsigned long long)kc.cold_writes, (unsigned long long)kc.cold_fetches,
                (unsigned long long)kc.host_gathers, (unsigned long long)kc.gathered_units,
                (unsigned long long)kc.device_gathers, mib(kc.bytes_h2d), mib(kc.bytes_d2h), mib(kc.bytes_d2d),
                mib(kc.bytes_cold_read), mib(kc.bytes_cold_write), (unsigned long long)kc.stream_syncs,
                (long long)eng.kv().warm_allocated_units(), (long long)eng.kv().warm_capacity_units(),
                eng.kv().cold_backend());
    std::printf("[quasar] VRAM device used at end %.3f GiB, peak sampled %.3f GiB (limit 15.6 GiB)\n", vram_used_gib(),
                vram_peak);
    // ---- expert cache + timing report
    const ExpertCacheStats& cs = eng.cache().stats();
    const double gen_steps = double(std::max<size_t>(1, hashA.size() + hashB.size()));
    const uint64_t dec_hits = cs.hits[0], dec_miss = cs.misses[0];
    std::printf("[cache] decode/verify: hits %llu misses %llu (hit rate %.2f%%, %.2f misses/token) | prefill: hits "
                "%llu misses %llu (hit rate %.2f%%, %.2f misses/token) | prefetch issued %llu used %llu wasted %llu "
                "already-resident %llu | copies %llu = %.2f GiB over PCIe (preload %llu), copy waits on compute %llu, "
                "pageable staged %llu, host issue %.3f s\n",
                (unsigned long long)dec_hits, (unsigned long long)dec_miss,
                100.0 * dec_hits / std::max<double>(1, dec_hits + dec_miss),
                dec_miss / std::max<double>(1, double(s.rows_phase[0])), (unsigned long long)cs.hits[1],
                (unsigned long long)cs.misses[1], 100.0 * cs.hits[1] / std::max<double>(1, cs.hits[1] + cs.misses[1]),
                cs.misses[1] / std::max<double>(1, double(s.rows_phase[1])), (unsigned long long)cs.prefetch_issued,
                (unsigned long long)cs.prefetch_used, (unsigned long long)cs.prefetch_wasted,
                (unsigned long long)cs.prefetch_resident, (unsigned long long)cs.copies, gib(cs.bytes_h2d),
                (unsigned long long)cs.preload, (unsigned long long)cs.copy_waits_on_compute,
                (unsigned long long)cs.staged_pageable, cs.host_issue_s);
    std::printf("[quasar] PLE: ids+submit %.3f s, wait at layer 1 %.3f s total (%.4f ms/forward); decode/verify "
                "%.4f ms/forward (%llu), prefill %.3f ms/forward (%llu)\n",
                s.ple_read_s, s.ple_wait_s, 1e3 * s.ple_wait_s / std::max<double>(1, double(s.forwards)),
                1e3 * s.ple_wait_phase_s[0] / std::max<double>(1, double(s.forwards_phase[0])),
                (unsigned long long)s.forwards_phase[0],
                1e3 * s.ple_wait_phase_s[1] / std::max<double>(1, double(s.forwards_phase[1])),
                (unsigned long long)s.forwards_phase[1]);
    if (cfg.timing) {
      for (int ph = 0; ph < 2; ++ph) {
        const double rows = double(std::max<uint64_t>(1, s.timed_rows[ph]));
        double tot = 0;
        for (int c = 0; c < T_NCAT; ++c) tot += s.gpu_ms[ph][c];
        if (tot <= 0) continue;
        std::printf("[timing] %s (%llu timed rows, %llu timed forwards) GPU ms/token: total %.3f |",
                    ph ? "prefill" : "decode", (unsigned long long)s.timed_rows[ph],
                    (unsigned long long)s.timed_forwards[ph], tot / rows);
        for (int c = 0; c < T_NCAT; ++c) std::printf(" %s %.3f", time_cat_name(c), s.gpu_ms[ph][c] / rows);
        std::printf("\n");
      }
    }
    {
      const double rss = proc_kb("VmRSS:") / 1048576.0, rss_anon = proc_kb("RssAnon:") / 1048576.0;
      const long long avail_end = mem_available_bytes();
      std::printf("[stats] prompt_tok=%zu prefill_s=%.3f prefill_tps=%.2f gen_tok=%zu gen_s=%.3f decode_tps=%.3f "
                  "slots=%d policy=%s prefetch=%d dec_hit_rate=%.4f dec_misses_per_tok=%.3f pre_hit_rate=%.4f "
                  "pre_misses_per_tok=%.3f pcie_gib=%.3f vram_used_end_gib=%.3f vram_peak_gib=%.3f rss_gib=%.2f "
                  "rss_anon_gib=%.2f memavail_start_gib=%.2f memavail_end_gib=%.2f warm_alloc_blocks=%lld "
                  "warm_cap_blocks=%lld cold_writes=%llu cold_reads=%llu load_s=%.2f arena_fill_s=%.2f "
                  "ple_wait_ms_per_fwd=%.4f ple_wait_dec_ms=%.4f ple_wait_pre_ms=%.3f\n",
                  prompt.size(), tp, (prompt.size() - size_t(start)) / std::max(tp, 1e-9), generated.size(), tg,
                  generated.size() > 1 ? (generated.size() - 1) / std::max(tg, 1e-9) : 0.0, s.slots,
                  cfg.cache_policy == CachePolicy::LRU ? "lru" : "lfu", cfg.prefetch,
                  dec_hits / std::max<double>(1, dec_hits + dec_miss), dec_miss / std::max<double>(1, double(s.rows_phase[0])),
                  cs.hits[1] / std::max<double>(1, cs.hits[1] + cs.misses[1]),
                  cs.misses[1] / std::max<double>(1, double(s.rows_phase[1])), gib(cs.bytes_h2d), vram_used_gib(),
                  vram_peak, rss, rss_anon, avail_start / 1073741824.0, avail_end / 1073741824.0,
                  (long long)eng.kv().warm_allocated_units(), (long long)eng.kv().warm_capacity_units(),
                  (unsigned long long)kc.cold_writes, (unsigned long long)kc.cold_fetches, s0.load_s,
                  eng.host_arena().stats().fill_s, 1e3 * s.ple_wait_s / std::max<double>(1, double(s.forwards)),
                  1e3 * s.ple_wait_phase_s[0] / std::max<double>(1, double(s.forwards_phase[0])),
                  1e3 * s.ple_wait_phase_s[1] / std::max<double>(1, double(s.forwards_phase[1])));
      (void)gen_steps;
    }
    if (profile_save) eng.save_profile();
    std::printf("[quasar] host RSS %.2f GiB (anon %.2f GiB), peak RSS %.2f GiB\n", proc_kb("VmRSS:") / 1048576.0,
                proc_kb("RssAnon:") / 1048576.0, proc_kb("VmHWM:") / 1048576.0);
    std::printf("[quasar] finite: %s\n", all_finite ? "yes" : "NO (NaN/Inf found)");
    return all_finite ? 0 : 3;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[quasar] error: %s\n", ex.what());
    return 1;
  }
}
