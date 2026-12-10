// GPU kernel test of the QSA indexer block scoring + exact top-512 selection (k::idx_scores + k::idx_select)
// beyond 2048 tokens, with exact ties.
//   select_test OUT.bin  -> cases written for ref/test_select.py (Python implementation of the lock's rule)
// Per case: int32 nb, int32 pos, float iq[4*128], uint16 bk[nb*128], int32 n_tok, int32 tok[n_tok]
#include <cstdio>
#include <random>
#include <vector>

#include "common.hpp"
#include "kernels.hpp"

using namespace qsr;

static uint16_t f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: select_test OUT.bin\n"); return 2; }
  HIP_CHECK(hipSetDevice(0));
  FILE* f = std::fopen(argv[1], "wb");
  std::mt19937 rng(1234);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int nbs[] = {512, 513, 600, 777, 1000, 2047, 8191, 65536};
  int cases = 0;
  for (int nb : nbs)
    for (int tail = 0; tail < 4; ++tail) {
      const int pos = nb * 4 + tail - 1 + (tail == 0 ? 4 : 0);  // (pos+1)//4 == nb
      const int nbb = (pos + 1) / 4;
      std::vector<float> iq(4 * 128);
      for (auto& v : iq) v = nd(rng);
      std::vector<uint16_t> bk(size_t(nbb) * 128);
      for (auto& v : bk) v = f2bf(nd(rng));
      // exact ties: duplicated keys, and zero keys (score exactly 0 after relu)
      for (int j = 0; j < nbb / 10; ++j) {
        const int a = int(rng() % nbb), b = int(rng() % nbb);
        std::memcpy(&bk[size_t(a) * 128], &bk[size_t(b) * 128], 256);
      }
      for (int j = 0; j < nbb / 4; ++j) std::memset(&bk[size_t(rng() % nbb) * 128], 0, 256);
      float *d_iq, *d_sc;
      uint16_t* d_bk;
      int* d_sel;
      HIP_CHECK(hipMalloc(&d_iq, iq.size() * 4));
      HIP_CHECK(hipMalloc(&d_bk, bk.size() * 2));
      HIP_CHECK(hipMalloc(&d_sc, size_t(nbb + 8) * 4));
      HIP_CHECK(hipMalloc(&d_sel, 512 * 4));
      HIP_CHECK(hipMemcpy(d_iq, iq.data(), iq.size() * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(d_bk, bk.data(), bk.size() * 2, hipMemcpyHostToDevice));
      k::QsaFrontier fr{nullptr, nullptr, d_bk, 1};  // every block committed: frontier block keys unused
      k::idx_scores(d_iq, d_bk, nbb, fr, pos, 1, d_sc, nbb + 8, nullptr);
      k::idx_select(d_sc, nbb + 8, pos, 1, d_sel, nullptr);
      HIP_CHECK(hipDeviceSynchronize());
      std::vector<int> tok;
      if (nbb <= 512) {
        for (int t = 0; t <= pos; ++t) tok.push_back(t);
      } else {
        std::vector<int> sel(512);
        HIP_CHECK(hipMemcpy(sel.data(), d_sel, 512 * 4, hipMemcpyDeviceToHost));
        for (int b : sel)
          for (int t = 0; t < 4; ++t) tok.push_back(b * 4 + t);
        for (int t = nbb * 4; t <= pos; ++t) tok.push_back(t);
      }
      int n = int(tok.size());
      const int32_t h[2] = {nbb, pos};
      std::fwrite(h, 4, 2, f);
      std::fwrite(iq.data(), 4, iq.size(), f);
      std::fwrite(bk.data(), 2, bk.size(), f);
      std::fwrite(&n, 4, 1, f);
      std::fwrite(tok.data(), 4, tok.size(), f);
      (void)hipFree(d_iq); (void)hipFree(d_bk); (void)hipFree(d_sc); (void)hipFree(d_sel);
      ++cases;
    }
  std::fclose(f);
  std::printf("select_test: %d cases written\n", cases);
  return 0;
}
