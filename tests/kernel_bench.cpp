// kernel_bench: time each kernel class with model shapes (random data, exact formats) and report
// microseconds per call and effective GB/s of the bytes the kernel must read (weights + activations).
// Weight sets are rotated over >= 512 MiB so the 32 MB last-level cache cannot hold them (as in decode,
// where every weight is touched once per token).
//   kernel_bench [iters]
#include <hip/hip_runtime.h>

#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "common.hpp"
#include "expert_pack.hpp"
#include "kernels.hpp"

using namespace qsr;
using k::bf16;

namespace {

std::mt19937 rng(7);
hipStream_t S;

template <class T>
T* dalloc(size_t n) {
  T* p = nullptr;
  HIP_CHECK(hipMalloc(&p, n * sizeof(T)));
  return p;
}
void fill_bf16(bf16* d, size_t n, float sc = 0.02f) {
  std::vector<bf16> h(n);
  std::normal_distribution<float> nd(0.f, sc);
  for (auto& v : h) {
    float f = nd(rng);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    v = uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  }
  HIP_CHECK(hipMemcpy(d, h.data(), n * 2, hipMemcpyHostToDevice));
}
void fill_f32(float* d, size_t n, float sc = 1.f) {
  std::vector<float> h(n);
  std::normal_distribution<float> nd(0.f, sc);
  for (auto& v : h) v = nd(rng);
  HIP_CHECK(hipMemcpy(d, h.data(), n * 4, hipMemcpyHostToDevice));
}

// time fn(copy index) over iters, rotating `copies`
double time_us(int iters, int copies, const std::function<void(int)>& fn) {
  for (int i = 0; i < 3; ++i) fn(i % copies);
  hipEvent_t a, b;
  HIP_CHECK(hipEventCreate(&a));
  HIP_CHECK(hipEventCreate(&b));
  HIP_CHECK(hipStreamSynchronize(S));
  HIP_CHECK(hipEventRecord(a, S));
  for (int i = 0; i < iters; ++i) fn(i % copies);
  HIP_CHECK(hipEventRecord(b, S));
  HIP_CHECK(hipEventSynchronize(b));
  float ms = 0;
  HIP_CHECK(hipEventElapsedTime(&ms, a, b));
  (void)hipEventDestroy(a);
  (void)hipEventDestroy(b);
  return 1e3 * ms / iters;
}

void report(const std::string& name, int M, double us, double bytes) {
  std::printf("%-34s M=%-3d %9.2f us  %8.1f GB/s  (%.2f MiB)\n", name.c_str(), M, us, bytes / us * 1e-3,
              bytes / 1048576.0);
}

int copies_for(size_t bytes) { return int(std::max<size_t>(2, std::min<size_t>(64, (512ull << 20) / bytes + 1))); }

void bench_gemv(const char* name, std::vector<int> Ns, int K, int iters) {
  size_t wbytes = 0;
  for (int n : Ns) wbytes += size_t(n) * K * 2;
  const int C = copies_for(wbytes);
  std::vector<std::vector<bf16*>> W(C);
  for (int c = 0; c < C; ++c)
    for (int n : Ns) {
      bf16* w = dalloc<bf16>(size_t(n) * K);
      fill_bf16(w, size_t(n) * K);
      W[c].push_back(w);
    }
  int Ntot = 0;
  for (int n : Ns) Ntot += n;
  float* X8 = dalloc<float>(size_t(8) * K);
  fill_f32(X8, size_t(8) * K);
  float* Y8 = dalloc<float>(size_t(8) * Ntot);
  float* Xb = dalloc<float>(size_t(512) * K);
  fill_f32(Xb, size_t(512) * K);
  float* Yb = dalloc<float>(size_t(512) * Ntot);
  for (int Mv : {1, 2, 4, 8, 16, 64, 512, -64, -512}) {  // negative: Phase-2 8-row tiles for comparison
    const int M = Mv < 0 ? -Mv : Mv;
    k::set_gemm_tile(Mv > 0);
    float* X = M > 8 ? Xb : X8;
    float* Y = M > 8 ? Yb : Y8;
    const double us = time_us(M >= 512 ? std::max(3, iters / 10) : iters, C, [&](int c) {
      k::Gemv g;
      g.K = K;
      g.X = X;
      g.ldx = K;
      int col = 0;
      for (size_t i = 0; i < Ns.size(); ++i) {
        g.add(W[c][i], Y + col, Ns[i], Ntot);
        col += Ns[i];
      }
      k::gemv(g, M, S);
    });
    report(std::string(name) + (Mv < 0 ? " [P2 tile]" : ""), M, us, double(wbytes) + double(M) * K * 4);
    if (M > 8) std::printf("%-34s        %9.2f us/row\n", "", us / M);
  }
  k::set_gemm_tile(true);
  for (auto& v : W)
    for (auto* p : v) (void)hipFree(p);
  (void)hipFree(X8);
  (void)hipFree(Y8);
  (void)hipFree(Xb);
  (void)hipFree(Yb);
}

void make_expert(uint8_t* rec_dev) {
  std::vector<uint8_t> h(ExpertRecord::kBytes);
  for (size_t i = ExpertRecord::kHeader; i < ExpertRecord::kGateS; ++i) h[i] = uint8_t(rng());
  for (size_t i = ExpertRecord::kGateS; i < ExpertRecord::kBytes; ++i) h[i] = uint8_t(94 + rng() % 33);
  const float s2[3] = {1e-3f, 1.2e-3f, 0.9e-3f};
  std::memcpy(h.data() + ExpertRecord::kOffS2, s2, 12);
  HIP_CHECK(hipMemcpy(rec_dev, h.data(), h.size(), hipMemcpyHostToDevice));
}

void bench_moe(int iters) {
  const int NE = 320;  // rotate over 320 distinct experts (540 MiB)
  uint8_t* recs = dalloc<uint8_t>(size_t(NE) * ExpertRecord::kBytes);
  for (int e = 0; e < NE; ++e) make_expert(recs + size_t(e) * ExpertRecord::kBytes);
  float* X = dalloc<float>(8 * kHidden);
  fill_f32(X, 8 * kHidden);
  float* H = dalloc<float>(64 * kInter);
  float* Y = dalloc<float>(64 * kHidden);
  int* members = dalloc<int>(64);
  const int C = NE / 8;
  for (int M : {1, 8}) {
    // M = 1: 8 items with one member each. M = 8: realistic overlap -> 40 unique experts, 64 memberships.
    const int nitems = M == 1 ? 8 : 40;
    std::vector<int> mem(size_t(M) * 8);
    for (int i = 0; i < M * 8; ++i) mem[i] = i;
    HIP_CHECK(hipMemcpy(members, mem.data(), mem.size() * 4, hipMemcpyHostToDevice));
    std::vector<std::vector<k::MoeItem>> it(C);
    for (int c = 0; c < C; ++c)
      for (int i = 0; i < nitems; ++i) {
        const int cnt = M == 1 ? 1 : (i < 24 ? 2 : 1);  // 24*2 + 16 = 64
        int first = 0;
        for (int j = 0; j < i; ++j) first += M == 1 ? 1 : (j < 24 ? 2 : 1);
        it[c].push_back(k::MoeItem{recs + size_t((c * 8 + i) % NE) * ExpertRecord::kBytes, first, cnt});
      }
    std::vector<k::MoeItem*> itd(C);
    for (int c = 0; c < C; ++c) {
      itd[c] = dalloc<k::MoeItem>(nitems);
      HIP_CHECK(hipMemcpy(itd[c], it[c].data(), nitems * sizeof(k::MoeItem), hipMemcpyHostToDevice));
    }
    const double wb = double(nitems) * ExpertRecord::kPayload;
    const double us_gu = time_us(iters, C, [&](int c) {
      k::moe_gateup(itd[c], nitems, members, M == 1 ? 1 : 2, X, kHidden, H, S);
    });
    const double us_dn = time_us(iters, C, [&](int c) {
      k::moe_down(itd[c], nitems, members, M == 1 ? 1 : 2, H, Y, S);
    });
    report("moe gate+up (NVFP4)", M, us_gu, wb * 2.0 / 3.0);
    report("moe down (NVFP4)", M, us_dn, wb / 3.0);
    report("moe total (8 routed/row)", M, us_gu + us_dn, wb);
    for (auto* p : itd) (void)hipFree(p);
  }
  (void)hipFree(recs);
}

void bench_gdn(int iters) {
  const int C = 16;  // 16 layers of state (32 MiB) rotating
  float* Sst = dalloc<float>(size_t(C) * kGdnVH * kGdnDK * kGdnDV);
  fill_f32(Sst, size_t(C) * kGdnVH * kGdnDK * kGdnDV, 0.01f);
  float* conv = dalloc<float>(size_t(C) * kGdnQkv * 3);
  fill_f32(conv, size_t(C) * kGdnQkv * 3);
  const int ldp = kGdnQkv + kGdnZ + 2 * kGdnVH;
  float* P = dalloc<float>(size_t(8) * ldp);
  fill_f32(P, size_t(8) * ldp);
  float* Cb = dalloc<float>(size_t(8) * kGdnQkv);
  float* Y = dalloc<float>(size_t(8) * kGdnZ);
  bf16* w = dalloc<bf16>(kGdnQkv * 4 + 256);
  fill_bf16(w, kGdnQkv * 4 + 256, 0.3f);
  for (int M : {1, 8}) {
    const double us_c = time_us(iters, C, [&](int c) {
      k::gdn_conv(P, ldp, conv + size_t(c) * kGdnQkv * 3, w, Cb, M, S);
    });
    const double us_r = time_us(iters, C, [&](int c) {
      k::gdn_recurrent(Cb, P, ldp, Sst + size_t(c) * kGdnVH * kGdnDK * kGdnDV, w, w + 32, w + 64, Y, M, S);
    });
    report("gdn conv", M, us_c, double(kGdnQkv) * (12 * 2 + 8 + M * 8));
    report("gdn recurrent+gated norm (state rw)", M, us_r, double(kGdnVH) * kGdnDK * kGdnDV * 8);
  }
}

void bench_attn(int iters) {
  // decode: one row attending 2051 keys (top-512 blocks + tail); staging of 513 units
  const int units = 513;
  uint8_t* stg = dalloc<uint8_t>(size_t(units) * k::kUnitBytes);
  fill_bf16(reinterpret_cast<bf16*>(stg), size_t(units) * k::kUnitBytes / 2, 0.5f);
  float* q = dalloc<float>(8 * kQH * kHd);
  float* gate = dalloc<float>(8 * kQH * kHd);
  fill_f32(q, 8 * kQH * kHd, 0.1f);
  fill_f32(gate, 8 * kQH * kHd);
  float* out = dalloc<float>(8 * kQH * kHd);
  k::AttnScratch sc;
  const size_t rh = 8 * kQH;
  sc.S = dalloc<float>(rh * k::kMaxAttnChunks * k::kAttnChunk);
  sc.O = dalloc<float>(rh * k::kMaxAttnChunks * kHd);
  sc.mx = dalloc<float>(rh * k::kMaxAttnChunks);
  sc.sum = dalloc<float>(rh * k::kMaxAttnChunks);
  k::AttnRow* rows = dalloc<k::AttnRow>(8);
  int* lists = dalloc<int>(8 * 512);
  std::vector<int> l(8 * 512);
  for (int m = 0; m < 8; ++m)
    for (int i = 0; i < 512; ++i) l[m * 512 + i] = i;
  HIP_CHECK(hipMemcpy(lists, l.data(), l.size() * 4, hipMemcpyHostToDevice));
  for (int n_keys : {512, 2051}) {
    std::vector<k::AttnRow> r(8, k::AttnRow{n_keys / 4, n_keys / 4, n_keys % 4, 0});
    HIP_CHECK(hipMemcpy(rows, r.data(), 8 * sizeof(k::AttnRow), hipMemcpyHostToDevice));
    for (int M : {1, 8}) {
      const double us = time_us(iters, 1, [&](int) {
        k::qsa_attention(q, gate, stg, rows, lists, 512, M, n_keys, sc, out, S);
      });
      report("qsa attention " + std::to_string(n_keys) + " keys", M, us, double(n_keys) * 2048 * M);
    }
  }
  // indexer: scores over nb blocks + exact top-512
  for (int nb : {2048, 16384, 65536}) {
    bf16* bk = dalloc<bf16>(size_t(nb) * kIdxD);
    fill_bf16(bk, size_t(nb) * kIdxD, 0.5f);
    float* iq = dalloc<float>(8 * 512);
    fill_f32(iq, 8 * 512);
    float* scores = dalloc<float>(size_t(8) * nb);
    int* sel = dalloc<int>(8 * 512);
    k::QsaFrontier fr{nullptr, nullptr, bk, 1};
    const int pos = nb * 4 - 1;
    for (int M : {1, 8}) {
      const double us_s = time_us(iters, 1, [&](int) {
        k::idx_scores(iq, bk, nb, fr, pos - M + 1, M, scores, nb, S);
      });
      const double us_t = time_us(iters, 1, [&](int) { k::idx_select(scores, nb, pos - M + 1, M, sel, S); });
      report("indexer scores nb=" + std::to_string(nb), M, us_s, double(nb) * 256);
      report("indexer top-512 select nb=" + std::to_string(nb), M, us_t, double(nb) * 4 * M * 5);
    }
    (void)hipFree(bk); (void)hipFree(iq); (void)hipFree(scores); (void)hipFree(sel);
  }
}

void bench_hc(int iters) {
  const int C = 32;
  std::vector<bf16*> up(C), nw(C);
  for (int c = 0; c < C; ++c) {
    up[c] = dalloc<bf16>(size_t(kWidth) * kHcLow);
    fill_bf16(up[c], size_t(kWidth) * kHcLow);
    nw[c] = dalloc<bf16>(kWidth);
    fill_bf16(nw[c], kWidth);
  }
  float* x = dalloc<float>(8 * kWidth);
  fill_f32(x, 8 * kWidth);
  float* n = dalloc<float>(8 * kWidth);
  float* o = dalloc<float>(8 * kHidden);
  fill_f32(o, 8 * kHidden);
  float* inj = dalloc<float>(8 * 4);
  fill_f32(inj, 32);
  float* dd = dalloc<float>(8 * 264);
  fill_f32(dd, 8 * 264);
  float* mixed = dalloc<float>(8 * kHidden);
  float* injo = dalloc<float>(32);
  for (int M : {1, 8}) {
    const double us_n = time_us(iters, C, [&](int c) {
      k::add_norm(x, kWidth, o, kHidden, inj, 4, nw[c], n, kWidth, 4, true, M, S);
    });
    const double us_u = time_us(iters, C, [&](int c) {
      k::hc_up_mix(dd, 264, up[c], n, kWidth, mixed, kHidden, injo, M, S);
    });
    report("hc add+grouped norm", M, us_n, double(M) * kWidth * 4 * 3);
    report("hc up+sigmoid+mix (8192x256)", M, us_u, double(kWidth) * kHcLow * 2 + M * kWidth * 4);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? std::atoi(argv[1]) : 50;
  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreate(&S));
  std::printf("kernel_bench: %d iterations per case, weights rotated over >= 512 MiB\n", iters);
  bench_gemv("gemv GDN in_proj (12352x2048)", {kGdnQkv, kGdnZ, kGdnVH, kGdnVH}, kHidden, iters);
  bench_gemv("gemv GDN out_proj (2048x4096)", {kHidden}, kGdnZ, iters);
  bench_gemv("gemv QSA q|k|v|idx (9856x2048)", {2 * kQH * kHd, kKvH * kHd, kKvH * kHd, (kIdxH + 1) * kIdxD}, kHidden,
             iters);
  bench_gemv("gemv QSA o_proj (2048x4096)", {kHidden}, kQH * kHd, iters);
  bench_gemv("gemv HC down+inject (260x8192)", {kHcLow, kHc}, kWidth, iters);
  bench_gemv("gemv router+shared g/u (1281x2048)", {kExperts, kSharedInter, kSharedInter, 1}, kHidden, iters);
  bench_gemv("gemv shared down (2048x512)", {kHidden}, kSharedInter, iters);
  bench_gemv("gemv lm_head (248320x2048)", {kVocab}, kHidden, iters / 5 + 1);
  bench_hc(iters);
  bench_moe(iters);
  bench_gdn(iters);
  bench_attn(iters);
  return 0;
}
