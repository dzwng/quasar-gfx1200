// quasar — Phase-1 baseline CLI (token ids in, greedy token ids out; tokenisation lives in scripts/tok.py).
//
//   quasar --model DIR --tokens FILE [--gen N] [--dump-layers FILE] [--max-ctx N] [--expert-slots N]
//          [--out-tokens FILE] [--no-stop] [--ple uring|pread]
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

struct DumpWriter {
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

void usage() {
  std::fprintf(stderr,
               "usage: quasar --model DIR --tokens FILE [--gen N] [--dump-layers FILE] [--max-ctx N]\n"
               "              [--expert-slots N] [--out-tokens FILE] [--no-stop] [--ple uring|pread]\n"
               "              [--dump-from POS]   (dump only positions >= POS)\n");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    EngineConfig cfg;
    const char* envm = std::getenv("MODEL");
    cfg.model_dir = envm ? envm : "/home/zwng/Documents/Models/qwen4-35b-a3b/uncens--dealignai--nvfp4";
    std::string tokens_path, dump_path, out_tokens;
    int gen = 0, dump_from = 0;
    bool stop = true;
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
      else if (a == "--max-ctx") cfg.max_ctx = std::stoi(next());
      else if (a == "--expert-slots") cfg.expert_slots = std::stoi(next());
      else if (a == "--out-tokens") out_tokens = next();
      else if (a == "--no-stop") stop = false;
      else if (a == "--ple") cfg.ple_uring = next() != "pread";
      else if (a == "-h" || a == "--help") { usage(); return 0; }
      else { usage(); fail("unknown argument " + a); }
    }
    if (tokens_path.empty()) { usage(); return 2; }
    std::vector<int> prompt = read_ids(tokens_path);
    if (prompt.empty()) fail("empty prompt");
    if (int(prompt.size()) + gen > cfg.max_ctx) fail("prompt + gen exceeds --max-ctx");

    size_t free0 = 0, total = 0;
    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipMemGetInfo(&free0, &total));
    Engine eng(cfg);
    const EngineStats& s0 = eng.stats();
    std::printf("[quasar] load %.2f s (dense upload %.2f s, %.2f GiB BF16), PLE backend %s %s\n", s0.load_s,
                s0.upload_s, gib(s0.dense_bytes), eng.ple_backend(), eng.ple_note().c_str());
    size_t free1 = 0;
    HIP_CHECK(hipMemGetInfo(&free1, &total));
    std::printf("[quasar] VRAM engine arena %.3f GiB:", gib(eng.arena().total()));
    for (auto& c : eng.arena().by_category()) std::printf(" %s=%.1fMiB", c.first.c_str(), mib(c.second));
    std::printf("\n[quasar] VRAM device used after load %.3f GiB of %.3f GiB (before start %.3f GiB)\n",
                gib(total - free1), gib(total), gib(total - free0));

    std::unique_ptr<DumpWriter> dw;
    if (!dump_path.empty()) dw = std::make_unique<DumpWriter>(dump_path);
    std::vector<float> resid(dw ? size_t(kLayers) * kWidth : 0);
    bool all_finite = true;
    auto t0 = std::chrono::steady_clock::now();
    const float* logits = nullptr;
    for (size_t i = 0; i < prompt.size(); ++i) {
      const bool dump_here = dw && int(i) >= dump_from;
      logits = eng.step(prompt[i], dump_here ? resid.data() : nullptr);
      all_finite &= finite_all(logits, kVocab);
      if (dump_here) {
        all_finite &= finite_all(resid.data(), resid.size());
        dw->write(int(i), prompt[i], resid.data(), logits);
      }
    }
    auto t1 = std::chrono::steady_clock::now();
    std::vector<int> seq = prompt, generated;
    std::vector<float> margins;
    for (int g = 0; g < gen; ++g) {
      float margin = 0.f;
      const int nxt = argmax(logits, kVocab, &margin);
      generated.push_back(nxt);
      margins.push_back(margin);
      seq.push_back(nxt);
      if ((stop && (nxt == 248046 || nxt == 248044)) || g == gen - 1) break;
      logits = eng.step(nxt, dw ? resid.data() : nullptr);
      all_finite &= finite_all(logits, kVocab);
      if (dw) {
        all_finite &= finite_all(resid.data(), resid.size());
        dw->write(int(seq.size()) - 1, nxt, resid.data(), logits);
      }
    }
    auto t2 = std::chrono::steady_clock::now();
    const double tp = std::chrono::duration<double>(t1 - t0).count();
    const double tg = std::chrono::duration<double>(t2 - t1).count();
    if (gen == 0) {  // report the argmax after the last prompt token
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
    size_t free2 = 0;
    HIP_CHECK(hipMemGetInfo(&free2, &total));
    const EngineStats& s = eng.stats();
    std::printf("[quasar] prompt %zu tok in %.2f s (%.2f tok/s), gen %zu tok in %.2f s (%.2f tok/s)\n",
                prompt.size(), tp, prompt.size() / std::max(tp, 1e-9), generated.size(), tg,
                generated.size() > 1 ? (generated.size() - 1) / std::max(tg, 1e-9) : 0.0);
    std::printf("[quasar] experts: hits %llu misses %llu (host pack+DMA issue %.2f s), PLE read %.3f s\n",
                (unsigned long long)s.expert_hits, (unsigned long long)s.expert_misses, s.expert_upload_s,
                s.ple_read_s);
    std::printf("[quasar] VRAM device used at end %.3f GiB (limit 15.6 GiB)\n", gib(total - free2));
    std::printf("[quasar] host RSS %.2f GiB (anon %.2f GiB, file-backed mmap/page-cache %.2f GiB), peak RSS %.2f GiB\n",
                proc_kb("VmRSS:") / 1048576.0, proc_kb("RssAnon:") / 1048576.0, proc_kb("RssFile:") / 1048576.0,
                proc_kb("VmHWM:") / 1048576.0);
    std::printf("[quasar] finite: %s\n", all_finite ? "yes" : "NO (NaN/Inf found)");
    return all_finite ? 0 : 3;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[quasar] error: %s\n", ex.what());
    return 1;
  }
}
