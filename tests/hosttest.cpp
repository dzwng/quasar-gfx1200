// Host-only checks of the loader pieces (no GPU work). Compared against Python by ref/test_host.py.
//   hosttest header                         parse all shards, print tensor count / bytes / parse time
//   hosttest ple TOKENS OUT [uring|pread]   per position: 16 x int64 row ids + 16 x 128 FP8 bytes
//   hosttest pack LAYER EXPERT OUT          one packed expert record
//   hosttest rope                           RoPE inv_freq as written by the engine (hex floats)
#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>

#include "expert_pack.hpp"
#include "ple.hpp"
#include "safetensors.hpp"

using namespace qsr;

int main(int argc, char** argv) {
  try {
    const char* envm = std::getenv("MODEL");
    const std::string dir = envm ? envm : "/home/zwng/Documents/Models/qwen4-35b-a3b/uncens--dealignai--nvfp4";
    if (argc < 2) fail("usage: hosttest header|ple|pack|rope ...");
    const std::string cmd = argv[1];
    if (cmd == "rope") {
      for (int i = 0; i < 32; ++i) std::printf("%a\n", 1.0f / powf(kRopeTheta, float(2 * i) / float(kRot)));
      return 0;
    }
    ShardSet st(dir);
    if (cmd == "header") {
      std::printf("shards %d tensors %zu bytes %zu parse %.3f s\n", st.num_shards(), st.count(), st.total_bytes(),
                  st.parse_seconds());
      return 0;
    }
    if (cmd == "ple") {
      if (argc < 4) fail("hosttest ple TOKENS OUT [uring|pread]");
      std::vector<int> hist;
      {
        std::ifstream in(argv[2]);
        long long x;
        while (in >> x) hist.push_back(int(x));
      }
      const bool uring = argc < 5 || std::string(argv[4]) != "pread";
      PleHash h(st);
      PleReader rd(st, uring ? PleReader::Backend::IoUring : PleReader::Backend::Pread);
      FILE* f = std::fopen(argv[3], "wb");
      auto t0 = std::chrono::steady_clock::now();
      std::vector<uint8_t> buf(kPleHeads * kPleRowBytes);
      for (size_t p = 0; p < hist.size(); ++p) {
        int64_t ids[kPleHeads];
        h.ids(hist, int64_t(p), ids);
        rd.read_rows(ids, kPleHeads, buf.data());
        std::fwrite(ids, 8, kPleHeads, f);
        std::fwrite(buf.data(), 1, buf.size(), f);
      }
      std::fclose(f);
      const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::printf("ple backend %s %s: %zu positions, %.3f ms/token, weight_scale %.8g\n", rd.backend_name(),
                  rd.note().c_str(), hist.size(), 1e3 * dt / std::max<size_t>(1, hist.size()), h.weight_scale);
      return 0;
    }
    if (cmd == "pack") {
      if (argc < 5) fail("hosttest pack LAYER EXPERT OUT");
      std::vector<uint8_t> rec(ExpertRecord::kBytes);
      pack_expert(st, std::atoi(argv[2]), std::atoi(argv[3]), rec.data());
      FILE* f = std::fopen(argv[4], "wb");
      std::fwrite(rec.data(), 1, rec.size(), f);
      std::fclose(f);
      std::printf("record %zu bytes\n", rec.size());
      return 0;
    }
    fail("unknown command " + cmd);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "hosttest error: %s\n", ex.what());
    return 1;
  }
}
