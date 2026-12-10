// kernel_tests: ARCHITECTURE_LOCK §2 / §7.2 bitwise checks for every kernel class.
//   * multi-row == single-row (memcmp) for each kernel with M in {2..8, 16, 64} as applicable; stateful kernels
//     (GDN conv / recurrence, PLE conv, QSA frontier writes, block keys) compare M tokens in one call against
//     M one-token calls, including the final states;
//   * attention over a union staging buffer == attention over each row's own staging buffer;
//   * FP64 CPU cross-checks of the dense GEMV and the NVFP4 expert decode (tolerance, not bitwise);
//   * KvStore paged (tiny tiers: hot eviction, warm overflow, cold reads) vs contiguous: staging bytes,
//     indexer keys and committed units identical, plus rollback leaves committed data untouched.
//   kernel_tests [cold_dir]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "arena.hpp"
#include "common.hpp"
#include "expert_pack.hpp"
#include "kdraft.hpp"
#include "kernels.hpp"
#include "kv_store.hpp"

using namespace qsr;
using k::bf16;

namespace {

std::mt19937 rng(1234);
hipStream_t S;
int n_pass = 0, n_fail = 0;

template <class T>
T* dalloc(size_t n) {
  T* p = nullptr;
  HIP_CHECK(hipMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
  HIP_CHECK(hipMemset(p, 0, std::max<size_t>(1, n) * sizeof(T)));
  return p;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
  std::vector<T> h(n);
  HIP_CHECK(hipStreamSynchronize(S));
  HIP_CHECK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
  return h;
}
template <class T>
void upload(T* d, const std::vector<T>& h) {
  HIP_CHECK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
}
uint16_t f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf2f(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
std::vector<float> randf(size_t n, float sc = 1.f) {
  std::normal_distribution<float> nd(0.f, sc);
  std::vector<float> v(n);
  for (auto& x : v) x = nd(rng);
  return v;
}
std::vector<bf16> randbf(size_t n, float sc = 0.05f) {
  std::vector<bf16> v(n);
  std::normal_distribution<float> nd(0.f, sc);
  for (auto& x : v) x = f2bf(nd(rng));
  return v;
}
float* dF(const std::vector<float>& h) {
  float* d = dalloc<float>(h.size());
  upload(d, h);
  return d;
}
bf16* dB(const std::vector<bf16>& h) {
  bf16* d = dalloc<bf16>(h.size());
  upload(d, h);
  return d;
}

void check(const std::string& name, bool ok, const std::string& detail = "") {
  std::printf("%-64s %s%s%s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.empty() ? "" : "  ", detail.c_str());
  (ok ? n_pass : n_fail)++;
}
template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}
template <class T>
bool same_rows(const std::vector<T>& a, size_t ofs_a, const std::vector<T>& b, size_t ofs_b, size_t n) {
  return std::memcmp(a.data() + ofs_a, b.data() + ofs_b, n * sizeof(T)) == 0;
}

const int kMs[] = {2, 3, 4, 5, 7, 8, 16, 64};

// ------------------------------------------------------------------ dense GEMV (all segment shapes)
void test_gemv() {
  struct Case {
    const char* name;
    std::vector<int> N;
    int K;
  } cases[] = {{"GDN in_proj", {kGdnQkv, kGdnZ, kGdnVH, kGdnVH}, kHidden},
               {"QSA q|k|v|idx", {2 * kQH * kHd, kKvH * kHd, kKvH * kHd, (kIdxH + 1) * kIdxD}, kHidden},
               {"out_proj / o_proj", {kHidden}, kGdnZ},
               {"HC down+inject", {kHcLow, kHc}, kWidth},
               {"router+shared", {kExperts, kSharedInter, kSharedInter, 1}, kHidden},
               {"shared down", {kHidden}, kSharedInter},
               {"PLE key|value", {kWidth, kHidden}, kHidden}};
  for (auto& c : cases) {
    int Nt = 0;
    std::vector<bf16*> W;
    std::vector<std::vector<bf16>> Wh;
    for (int n : c.N) {
      Wh.push_back(randbf(size_t(n) * c.K));
      W.push_back(dB(Wh.back()));
      Nt += n;
    }
    const int Mmax = 200;  // prefill tile path (M > 8) incl. partial 8-row tiles: 100, 137, 200
    auto Xh = randf(size_t(Mmax) * c.K);
    float* X = dF(Xh);
    float* Y = dalloc<float>(size_t(Mmax) * Nt);
    float* Y1 = dalloc<float>(size_t(Nt));
    auto run = [&](const float* x, float* y, int M) {
      k::Gemv g;
      g.K = c.K;
      g.X = x;
      g.ldx = c.K;
      int col = 0;
      for (size_t i = 0; i < W.size(); ++i) {
        g.add(W[i], y + col, c.N[i], Nt);
        col += c.N[i];
      }
      k::gemv(g, M, S);
    };
    std::vector<std::vector<float>> single(Mmax);
    for (int m = 0; m < Mmax; ++m) {
      run(X + size_t(m) * c.K, Y1, 1);
      single[m] = host(Y1, Nt);
    }
    bool ok = true;
    for (int M : {2, 3, 4, 5, 7, 8, 9, 16, 64, 100, 137, 200}) {
      run(X, Y, M);
      auto y = host(Y, size_t(M) * Nt);
      for (int m = 0; m < M; ++m) ok &= same_rows(y, size_t(m) * Nt, single[m], 0, Nt);
    }
    // Phase-3 prefill tile vs the Phase-2 8-row GEMV tiles (both must equal single rows; checked directly too)
    bool ok_p2 = true;
    {
      run(X, Y, Mmax);
      auto yt = host(Y, size_t(Mmax) * Nt);
      k::set_gemm_tile(false);
      run(X, Y, Mmax);
      auto yp = host(Y, size_t(Mmax) * Nt);
      k::set_gemm_tile(true);
      ok_p2 = same(yt, yp);
    }
    check(std::string("gemv ") + c.name + ": prefill tile (M=200) == Phase-2 8-row tiles", ok_p2);
    // FP64 cross-check of row 0 (first 64 outputs of each segment)
    double worst = 0;
    int col = 0;
    for (size_t i = 0; i < W.size(); ++i) {
      for (int n = 0; n < std::min(c.N[i], 64); ++n) {
        double acc = 0, mag = 0;
        for (int kx = 0; kx < c.K; ++kx) {
          const double t = double(bf2f(Wh[i][size_t(n) * c.K + kx])) * Xh[kx];
          acc += t;
          mag += std::fabs(t);
        }
        worst = std::max(worst, std::fabs(acc - single[0][col + n]) / (mag + 1e-30));
      }
      col += c.N[i];
    }
    char d[96];
    std::snprintf(d, sizeof d, "fp64 rel err %.2e", worst);
    check(std::string("gemv ") + c.name + ": M rows == single row (M=2..9, 16, 64, 100, 137, 200)", ok, d);
    check(std::string("gemv ") + c.name + ": FP64 cross-check", worst < 1e-5, d);
    for (auto* w : W) (void)hipFree(w);
    (void)hipFree(X);
    (void)hipFree(Y);
    (void)hipFree(Y1);
  }
}

// ------------------------------------------------------------------ HC: add_norm, hc_up_mix, embed_rows
void test_hc() {
  const int Mmax = 100;
  auto xh = randf(size_t(Mmax) * kWidth), oh = randf(size_t(Mmax) * kHidden), ih = randf(size_t(Mmax) * kHc);
  auto nw = randbf(kWidth, 0.2f), up = randbf(size_t(kWidth) * kHcLow);
  auto ddh = randf(size_t(Mmax) * 264);
  bf16 *dnw = dB(nw), *dup = dB(up);
  float *x = dalloc<float>(size_t(Mmax) * kWidth), *o = dF(oh), *inj = dF(ih), *n = dalloc<float>(size_t(Mmax) * kWidth);
  float *dd = dF(ddh), *mixed = dalloc<float>(size_t(Mmax) * kHidden), *io = dalloc<float>(size_t(Mmax) * kHc);
  float* act = dalloc<float>(size_t(Mmax) * kHcLow);
  bool ok_n = true, ok_x = true, ok_u = true, ok_i = true, ok_ua = true, ok_ia = true;
  std::vector<float> sx(size_t(Mmax) * kWidth), sn(sx.size()), sm(size_t(Mmax) * kHidden), si(size_t(Mmax) * kHc);
  for (int m = 0; m < Mmax; ++m) {
    upload(x, xh);
    k::add_norm(x + size_t(m) * kWidth, kWidth, o + size_t(m) * kHidden, kHidden, inj + size_t(m) * kHc, kHc, dnw,
                n + size_t(m) * kWidth, kWidth, kHc, true, 1, S);
    k::hc_up_mix(dd + size_t(m) * 264, 264, dup, n + size_t(m) * kWidth, kWidth, mixed + size_t(m) * kHidden,
                 kHidden, io + size_t(m) * kHc, 1, S);
    auto a = host(x + size_t(m) * kWidth, kWidth), b = host(n + size_t(m) * kWidth, kWidth);
    auto c = host(mixed + size_t(m) * kHidden, kHidden), d = host(io + size_t(m) * kHc, kHc);
    std::copy(a.begin(), a.end(), sx.begin() + size_t(m) * kWidth);
    std::copy(b.begin(), b.end(), sn.begin() + size_t(m) * kWidth);
    std::copy(c.begin(), c.end(), sm.begin() + size_t(m) * kHidden);
    std::copy(d.begin(), d.end(), si.begin() + size_t(m) * kHc);
  }
  for (int M : {2, 3, 4, 5, 7, 8, 16, 64, 100}) {
    upload(x, xh);
    k::add_norm(x, kWidth, o, kHidden, inj, kHc, dnw, n, kWidth, kHc, true, M, S);
    k::hc_up_mix(dd, 264, dup, n, kWidth, mixed, kHidden, io, M, S);
    ok_x &= same_rows(host(x, size_t(M) * kWidth), 0, sx, 0, size_t(M) * kWidth);
    ok_n &= same_rows(host(n, size_t(M) * kWidth), 0, sn, 0, size_t(M) * kWidth);
    ok_u &= same_rows(host(mixed, size_t(M) * kHidden), 0, sm, 0, size_t(M) * kHidden);
    ok_i &= same_rows(host(io, size_t(M) * kHc), 0, si, 0, size_t(M) * kHc);
    // Phase-3 prefill path: silu(d/4) precomputed once per row (act scratch), M > 8
    k::hc_up_mix(dd, 264, dup, n, kWidth, mixed, kHidden, io, M, S, act);
    ok_ua &= same_rows(host(mixed, size_t(M) * kHidden), 0, sm, 0, size_t(M) * kHidden);
    ok_ia &= same_rows(host(io, size_t(M) * kHc), 0, si, 0, size_t(M) * kHc);
  }
  check("add_norm (x += out*inj, grouped RMSNorm): residual M == single", ok_x);
  check("add_norm: normalised rows M == single", ok_n);
  check("hc_up_mix: mixed M == single", ok_u);
  check("hc_up_mix: inject M == single", ok_i);
  check("hc_up_mix prefill path (precomputed silu(d/4), M=16/64/100): mixed M == single", ok_ua);
  check("hc_up_mix prefill path: inject M == single", ok_ia);
  // embed_rows
  auto eh = randbf(size_t(8) * kHidden, 0.5f);
  bf16* e = dB(eh);
  k::embed_rows(e, x, 8, S);
  auto xx = host(x, size_t(8) * kWidth);
  bool ok_e = true;
  for (int m = 0; m < 8; ++m)
    for (int s = 0; s < kHc; ++s)
      for (int i = 0; i < kHidden; ++i) ok_e &= xx[size_t(m) * kWidth + s * kHidden + i] == bf2f(eh[size_t(m) * kHidden + i]);
  check("embed_rows: exact BF16 copy into 4 streams", ok_e);
  for (void* p : {(void*)dnw, (void*)dup, (void*)x, (void*)o, (void*)inj, (void*)n, (void*)dd, (void*)mixed, (void*)io,
                  (void*)e, (void*)act})
    (void)hipFree(p);
}

// ------------------------------------------------------------------ Phase 5: verify-row kernels == Phase-4 kernels
void test_verify_kernels() {
  {  // HC mixer, 2 <= M <= 8: hc_up_mix_v_k vs hc_up_mix_pre_k<8> (both on the precomputed silu path) and vs M x 1
    const int Mmax = 8;
    auto nh = randf(size_t(Mmax) * kWidth), ddh = randf(size_t(Mmax) * 264, 3.0f);
    auto up = randbf(size_t(kWidth) * kHcLow);
    bf16* dup = dB(up);
    float *n = dF(nh), *dd = dF(ddh), *mixed = dalloc<float>(size_t(Mmax) * kHidden),
          *io = dalloc<float>(size_t(Mmax) * kHc), *act = dalloc<float>(size_t(Mmax) * kHcLow);
    bool ok_old = true, ok_one = true;
    std::vector<float> one_m(size_t(Mmax) * kHidden), one_i(size_t(Mmax) * kHc);
    for (int m = 0; m < Mmax; ++m) {
      k::hc_up_mix(dd + size_t(m) * 264, 264, dup, n + size_t(m) * kWidth, kWidth, mixed, kHidden, io, 1, S);
      auto a = host(mixed, kHidden), b = host(io, kHc);
      std::copy(a.begin(), a.end(), one_m.begin() + size_t(m) * kHidden);
      std::copy(b.begin(), b.end(), one_i.begin() + size_t(m) * kHc);
    }
    for (int M = 2; M <= 8; ++M) {
      k::set_hc_verify(false);
      k::hc_up_mix(dd, 264, dup, n, kWidth, mixed, kHidden, io, M, S, act);
      auto om = host(mixed, size_t(M) * kHidden), oi = host(io, size_t(M) * kHc);
      k::set_hc_verify(true);
      HIP_CHECK(hipMemset(mixed, 0, size_t(Mmax) * kHidden * 4));
      HIP_CHECK(hipMemset(io, 0, size_t(Mmax) * kHc * 4));
      k::hc_up_mix(dd, 264, dup, n, kWidth, mixed, kHidden, io, M, S, act);
      auto vm = host(mixed, size_t(M) * kHidden), vi = host(io, size_t(M) * kHc);
      ok_old &= same(om, vm) && same(oi, vi);
      ok_one &= same_rows(vm, 0, one_m, 0, size_t(M) * kHidden) && same_rows(vi, 0, one_i, 0, size_t(M) * kHc);
    }
    check("hc_up_mix_v (verify rows, M = 2..8) == Phase-4 hc_up_mix_pre<8>", ok_old);
    check("hc_up_mix_v (verify rows, M = 2..8) == M single-row calls", ok_one);
    for (void* p : {(void*)dup, (void*)n, (void*)dd, (void*)mixed, (void*)io, (void*)act}) (void)hipFree(p);
  }
  {  // GDN recurrence: gdn_rec_v_k vs gdn_rec_k for M = 1..8 (and 16, 64), in place and out of place
    const int ldp = kGdnQkv + kGdnZ + 2 * kGdnVH, Mmax = 64;
    auto Ph = randf(size_t(Mmax) * ldp), Ch = randf(size_t(Mmax) * kGdnQkv);
    auto S0 = randf(size_t(kGdnVH) * kGdnDK * kGdnDV, 0.05f);
    auto Al = randbf(kGdnVH, 0.5f), dt = randbf(kGdnVH, 0.5f), gw = randbf(kGdnDV, 0.3f);
    float *P = dF(Ph), *C = dF(Ch), *St = dalloc<float>(S0.size()), *St2 = dalloc<float>(S0.size());
    float* Y = dalloc<float>(size_t(Mmax) * kGdnZ);
    bf16 *dAl = dB(Al), *ddt = dB(dt), *dgw = dB(gw);
    bool ok = true, ok_oop = true;
    for (int M : {1, 2, 3, 4, 5, 6, 7, 8, 16, 64}) {
      k::set_gdn_verify(false);
      upload(St, S0);
      k::gdn_recurrent(C, P, ldp, St, dAl, ddt, dgw, Y, M, S);
      auto y0 = host(Y, size_t(M) * kGdnZ), s0 = host(St, S0.size());
      k::set_gdn_verify(true);
      k::set_gdn_verify_min(1);
      upload(St, S0);
      HIP_CHECK(hipMemset(Y, 0, size_t(Mmax) * kGdnZ * 4));
      k::gdn_recurrent(C, P, ldp, St, dAl, ddt, dgw, Y, M, S);
      ok &= same(y0, host(Y, size_t(M) * kGdnZ)) && same(s0, host(St, S0.size()));
      upload(St, S0);
      k::gdn_recurrent(C, P, ldp, St, dAl, ddt, dgw, Y, M, S, St2);
      ok_oop &= same(y0, host(Y, size_t(M) * kGdnZ)) && same(s0, host(St2, S0.size())) && same(S0, host(St, S0.size()));
      k::set_gdn_verify_min(1);
    }
    check("gdn_rec_v (1024-thread verify kernel) == Phase-4 gdn_rec, M = 1..8, 16, 64 (outputs + FP32 state)", ok);
    check("gdn_rec_v out of place: outputs + state == in place, input state untouched", ok_oop);
    for (void* p : {(void*)P, (void*)C, (void*)St, (void*)St2, (void*)Y, (void*)dAl, (void*)ddt, (void*)dgw})
      (void)hipFree(p);
  }
}

// ------------------------------------------------------------------ GDN conv + recurrence (stateful)
void test_gdn() {
  const int ldp = kGdnQkv + kGdnZ + 2 * kGdnVH, Mmax = 64;
  auto Ph = randf(size_t(Mmax) * ldp);
  auto S0 = randf(size_t(kGdnVH) * kGdnDK * kGdnDV, 0.05f), c0 = randf(size_t(kGdnQkv) * 3);
  auto cw = randbf(size_t(kGdnQkv) * kConvK, 0.3f), Al = randbf(kGdnVH, 0.5f), dt = randbf(kGdnVH, 0.5f),
       gw = randbf(kGdnDV, 0.3f);
  float *P = dF(Ph), *St = dalloc<float>(S0.size()), *cs = dalloc<float>(c0.size());
  float *C = dalloc<float>(size_t(Mmax) * kGdnQkv), *Y = dalloc<float>(size_t(Mmax) * kGdnZ);
  bf16 *dcw = dB(cw), *dAl = dB(Al), *ddt = dB(dt), *dgw = dB(gw);
  for (int M : kMs) {
    upload(St, S0);
    upload(cs, c0);
    for (int m = 0; m < M; ++m) {
      k::gdn_conv(P + size_t(m) * ldp, ldp, cs, dcw, C + size_t(m) * kGdnQkv, 1, S);
      k::gdn_recurrent(C + size_t(m) * kGdnQkv, P + size_t(m) * ldp, ldp, St, dAl, ddt, dgw, Y + size_t(m) * kGdnZ, 1,
                       S);
    }
    auto y1 = host(Y, size_t(M) * kGdnZ), c1 = host(C, size_t(M) * kGdnQkv), s1 = host(St, S0.size()),
         cs1 = host(cs, c0.size());
    upload(St, S0);
    upload(cs, c0);
    HIP_CHECK(hipMemset(Y, 0, size_t(Mmax) * kGdnZ * 4));
    k::gdn_conv(P, ldp, cs, dcw, C, M, S);
    k::gdn_recurrent(C, P, ldp, St, dAl, ddt, dgw, Y, M, S);
    const bool ok = same(y1, host(Y, size_t(M) * kGdnZ)) && same(c1, host(C, size_t(M) * kGdnQkv)) &&
                    same(s1, host(St, S0.size())) && same(cs1, host(cs, c0.size()));
    if (M == 2 || M == 8 || M == 64 || !ok)
      check("gdn conv+recurrence+gated norm: " + std::to_string(M) + " tokens in one call == token by token "
            "(outputs, FP32 state, conv state)", ok);
  }
  for (void* p : {(void*)P, (void*)St, (void*)cs, (void*)C, (void*)Y, (void*)dcw, (void*)dAl, (void*)ddt, (void*)dgw})
    (void)hipFree(p);
}

// ------------------------------------------------------------------ QSA prep + block keys + indexer + attention
void test_qsa() {
  const int ldp = 2 * kQH * kHd + 2 * kKvH * kHd + (kIdxH + 1) * kIdxD, fcap = 64, Mmax = 64;
  auto Ph = randf(size_t(Mmax) * ldp);
  auto qn = randbf(kHd, 0.3f), kn = randbf(kHd, 0.3f), iqn = randbf(kIdxD, 0.3f), ikn = randbf(kIdxD, 0.3f);
  float* P = dF(Ph);
  bf16 *dqn = dB(qn), *dkn = dB(kn), *diqn = dB(iqn), *dikn = dB(ikn);
  float *q = dalloc<float>(size_t(Mmax) * 4096), *g = dalloc<float>(size_t(Mmax) * 4096),
        *iq = dalloc<float>(size_t(Mmax) * 512);
  k::QsaFrontier f{dalloc<uint8_t>(size_t(fcap) * k::kUnitBytes), dalloc<bf16>(size_t(fcap) * 4 * kIdxD),
                   dalloc<bf16>(size_t(fcap) * kIdxD), fcap};
  auto zero_f = [&]() {
    HIP_CHECK(hipMemset(f.units, 0, size_t(fcap) * k::kUnitBytes));
    HIP_CHECK(hipMemset(f.rawk, 0, size_t(fcap) * 4 * kIdxD * 2));
    HIP_CHECK(hipMemset(f.bk, 0, size_t(fcap) * kIdxD * 2));
  };
  bool ok_all = true;
  for (int M : kMs)
    for (int pos0 : {0, 5, 1000003}) {  // large pos0 also exercises ring wrap and large RoPE angles
      zero_f();
      for (int m = 0; m < M; ++m) {
        const int p = pos0 + m;
        k::qsa_prep(P + size_t(m) * ldp, ldp, dqn, dkn, diqn, p, 1, q + size_t(m) * 4096, g + size_t(m) * 4096,
                    iq + size_t(m) * 512, f, S);
        k::idx_blockkey(dikn, p / 4, (p + 1) / 4 - p / 4, f, S);
      }
      auto q1 = host(q, size_t(M) * 4096), g1 = host(g, size_t(M) * 4096), i1 = host(iq, size_t(M) * 512);
      auto u1 = host(f.units, size_t(fcap) * k::kUnitBytes);
      auto r1 = host(f.rawk, size_t(fcap) * 4 * kIdxD), b1 = host(f.bk, size_t(fcap) * kIdxD);
      zero_f();
      k::qsa_prep(P, ldp, dqn, dkn, diqn, pos0, M, q, g, iq, f, S);
      k::idx_blockkey(dikn, pos0 / 4, (pos0 + M) / 4 - pos0 / 4, f, S);
      ok_all &= same(q1, host(q, size_t(M) * 4096)) && same(g1, host(g, size_t(M) * 4096)) &&
                same(i1, host(iq, size_t(M) * 512)) && same(u1, host(f.units, size_t(fcap) * k::kUnitBytes)) &&
                same(r1, host(f.rawk, size_t(fcap) * 4 * kIdxD)) && same(b1, host(f.bk, size_t(fcap) * kIdxD));
    }
  check("qsa_prep + idx_blockkey: M rows == single rows (q, gate, iq, K/V units, raw keys, block keys)", ok_all);
  {  // Phase 5 multimodal RoPE: a position table with t = h = w (text) or an empty table + delta 0 == the 1-D path
    const int M = 64, pos0 = 5;
    std::vector<int> tab(size_t(pos0 + M) * 3);
    for (int p = 0; p < pos0 + M; ++p) tab[3 * p] = tab[3 * p + 1] = tab[3 * p + 2] = p;
    int* dtab = dalloc<int>(tab.size());
    upload(dtab, tab);
    auto run = [&](const int* rp, int rn) {
      zero_f();
      k::QsaFrontier f2 = f;
      f2.rpos = rp;
      f2.rpos_n = rn;
      f2.rpos_delta = 0;
      k::qsa_prep(P, ldp, dqn, dkn, diqn, pos0, M, q, g, iq, f2, S);
      k::idx_blockkey(dikn, pos0 / 4, (pos0 + M) / 4 - pos0 / 4, f2, S);
      auto a = host(q, size_t(M) * 4096), b = host(iq, size_t(M) * 512);
      auto c = host(f.units, size_t(fcap) * k::kUnitBytes);
      auto d = host(f.bk, size_t(fcap) * kIdxD);
      a.insert(a.end(), b.begin(), b.end());
      std::vector<float> cu(c.size() / 4);
      std::memcpy(cu.data(), c.data(), c.size());
      a.insert(a.end(), cu.begin(), cu.end());
      for (auto v : d) a.push_back(float(v));
      return a;
    };
    const auto base = run(nullptr, 0);
    check("qsa_prep + idx_blockkey multimodal RoPE: text table (t = h = w = pos) == 1-D positions",
          same(base, run(dtab, pos0 + M)));
    check("qsa_prep + idx_blockkey multimodal RoPE: empty table, delta 0 == 1-D positions", same(base, run(dtab, 0)));
    (void)hipFree(dtab);
  }

  // ---- indexer scores + exact top-512: M rows vs single rows; committed + frontier block keys; ties
  {
    const int nbc = 3000, fb = 20;  // committed blocks, frontier blocks beyond
    auto bkh = randbf(size_t(nbc) * kIdxD, 0.5f);
    for (int j = 0; j < 300; ++j)  // exact ties: duplicates and zero keys
      std::memcpy(&bkh[size_t(rng() % nbc) * kIdxD], &bkh[size_t(rng() % nbc) * kIdxD], 256);
    for (int j = 0; j < 300; ++j) std::memset(&bkh[size_t(rng() % nbc) * kIdxD], 0, 256);
    bf16* bk = dB(bkh);
    upload(f.bk, randbf(size_t(fcap) * kIdxD, 0.5f));
    auto iqh = randf(size_t(Mmax) * 512);
    upload(iq, iqh);
    const int ld = nbc + fb + 8;
    float* sc = dalloc<float>(size_t(Mmax) * ld);
    int* sel = dalloc<int>(size_t(Mmax) * 512);
    const int pos0 = nbc * 4 + 1;
    std::vector<std::vector<int>> s1(Mmax);
    std::vector<std::vector<float>> sc1(Mmax);
    for (int m = 0; m < 16; ++m) {
      k::idx_scores(iq + size_t(m) * 512, bk, nbc, f, pos0 + m, 1, sc, ld, S);
      k::idx_select(sc, ld, pos0 + m, 1, sel, S);
      s1[m] = host(sel, 512);
      sc1[m] = host(sc, size_t((pos0 + m + 1) / 4));
    }
    bool ok = true, asc = true;
    for (int M : {2, 5, 8, 16}) {
      k::idx_scores(iq, bk, nbc, f, pos0, M, sc, ld, S);
      k::idx_select(sc, ld, pos0, M, sel, S);
      auto s = host(sel, size_t(M) * 512);
      auto c = host(sc, size_t(M) * ld);
      for (int m = 0; m < M; ++m) {
        ok &= same_rows(s, size_t(m) * 512, s1[m], 0, 512);
        ok &= same_rows(c, size_t(m) * ld, sc1[m], 0, sc1[m].size());
      }
    }
    // selection rule vs host (higher score first, ties -> lower index)
    bool rule = true;
    for (int m = 0; m < 16; ++m) {
      const int nb = (pos0 + m + 1) / 4;
      std::vector<int> idx(nb);
      std::iota(idx.begin(), idx.end(), 0);
      std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return sc1[m][a] > sc1[m][b]; });
      idx.resize(512);
      std::sort(idx.begin(), idx.end());
      rule &= idx == s1[m];
      asc &= std::is_sorted(s1[m].begin(), s1[m].end());
    }
    check("idx_scores + idx_select: M rows == single rows (scores and top-512 sets, with exact ties)", ok);
    check("idx_select: exact top-512 rule (score desc, ties -> lower block) vs host, ascending output", rule && asc);
    (void)hipFree(bk);
    (void)hipFree(sc);
    (void)hipFree(sel);
  }

  // ---- attention: union staging (M rows) == each row with its own staging
  {
    const int U = 1100, M = 8;
    std::vector<bf16> stg = randbf(size_t(U) * k::kUnitBytes / 2, 0.6f);
    uint8_t* dstg = reinterpret_cast<uint8_t*>(dB(stg));
    uint8_t* own = dalloc<uint8_t>(size_t(513) * k::kUnitBytes);
    auto qh = randf(size_t(M) * 4096, 0.3f), gh = randf(size_t(M) * 4096);
    upload(q, qh);
    upload(g, gh);
    const int nsels[M] = {512, 1, 0, 37, 512, 256, 64, 300}, tails[M] = {3, 0, 2, 1, 0, 3, 2, 1};
    std::vector<k::AttnRow> rows(M);
    std::vector<int> lists(size_t(M) * 512, 0);
    int maxk = 0;
    for (int m = 0; m < M; ++m) {
      std::vector<int> pool(U - 1);
      std::iota(pool.begin(), pool.end(), 0);
      std::shuffle(pool.begin(), pool.end(), rng);
      std::vector<int> pick(pool.begin(), pool.begin() + nsels[m]);
      std::sort(pick.begin(), pick.end());
      std::copy(pick.begin(), pick.end(), lists.begin() + size_t(m) * 512);
      rows[m] = k::AttnRow{nsels[m], U - 1 - m, tails[m], 0};
      maxk = std::max(maxk, nsels[m] * 4 + tails[m]);
    }
    k::AttnRow* drows = dalloc<k::AttnRow>(M);
    int* dl = dalloc<int>(size_t(M) * 512);
    upload(drows, rows);
    upload(dl, lists);
    k::AttnScratch scr{dalloc<float>(size_t(M) * 16 * k::kMaxAttnChunks * 256), dalloc<float>(size_t(M) * 16 * 9),
                       dalloc<float>(size_t(M) * 16 * 9), dalloc<float>(size_t(M) * 16 * 9 * 256)};
    float* out = dalloc<float>(size_t(M) * 4096);
    k::qsa_attention(q, g, dstg, drows, dl, 512, M, maxk, scr, out, S);
    auto om = host(out, size_t(M) * 4096);
    bool ok = true;
    std::vector<int> ident(512);
    std::iota(ident.begin(), ident.end(), 0);
    upload(dl, ident);
    for (int m = 0; m < M; ++m) {
      for (int i = 0; i < nsels[m]; ++i)
        HIP_CHECK(hipMemcpy(own + size_t(i) * k::kUnitBytes, dstg + size_t(lists[size_t(m) * 512 + i]) * k::kUnitBytes,
                            k::kUnitBytes, hipMemcpyDeviceToDevice));
      HIP_CHECK(hipMemcpy(own + size_t(nsels[m]) * k::kUnitBytes, dstg + size_t(rows[m].tail_unit) * k::kUnitBytes,
                          k::kUnitBytes, hipMemcpyDeviceToDevice));
      k::AttnRow r{nsels[m], nsels[m], tails[m], 0};
      HIP_CHECK(hipMemcpy(drows, &r, sizeof r, hipMemcpyHostToDevice));
      k::qsa_attention(q + size_t(m) * 4096, g + size_t(m) * 4096, own, drows, dl, 512, 1, nsels[m] * 4 + tails[m],
                       scr, out, S);
      ok &= same_rows(host(out, 4096), 0, om, size_t(m) * 4096, 4096);
    }
    check("qsa_attention: 8 rows over union staging == each row over its own staging", ok);
    for (void* p : {(void*)dstg, (void*)own, (void*)drows, (void*)dl, (void*)scr.S, (void*)scr.mx, (void*)scr.sum,
                    (void*)scr.O, (void*)out})
      (void)hipFree(p);
  }
  for (void* p : {(void*)P, (void*)dqn, (void*)dkn, (void*)diqn, (void*)dikn, (void*)q, (void*)g, (void*)iq,
                  (void*)f.units, (void*)f.rawk, (void*)f.bk})
    (void)hipFree(p);
}

// ------------------------------------------------------------------ MoE
float e4m3_host(uint8_t v) {
  const int s = v >> 7, e = (v >> 3) & 15, m = v & 7;
  float r = e == 0 ? std::ldexp(float(m) / 8.f, -6) : std::ldexp(1.f + float(m) / 8.f, e - 7);
  if (e == 15 && m == 7) r = NAN;
  return s ? -r : r;
}
double nvfp4_w(const uint8_t* rec, size_t woff, size_t soff, int which, int row, int col, int K) {
  static const float lut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const uint8_t b = rec[woff + (size_t(row) * K + col) / 2];
  const int nib = (col & 1) ? (b >> 4) : (b & 15);
  const float v = (nib & 8 ? -1.f : 1.f) * lut[nib & 7];
  const float sc = e4m3_host(rec[soff + (size_t(row) * K + col) / 16]);
  float s2;
  std::memcpy(&s2, rec + ExpertRecord::kOffS2 + 4 * which, 4);
  return double((v * sc) * s2);
}

void test_moe() {
  const int NE = 12, Mmax = 64;
  std::vector<std::vector<uint8_t>> rh(NE);
  uint8_t* recs = dalloc<uint8_t>(size_t(NE) * ExpertRecord::kBytes);
  for (int e = 0; e < NE; ++e) {
    rh[e].resize(ExpertRecord::kBytes);
    for (size_t i = ExpertRecord::kHeader; i < ExpertRecord::kGateS; ++i) rh[e][i] = uint8_t(rng());
    for (size_t i = ExpertRecord::kGateS; i < ExpertRecord::kBytes; ++i) rh[e][i] = uint8_t(80 + rng() % 47);  // e4m3 scales 80..126 (0x7f is NaN)
    const float s2[3] = {1.1e-3f, 0.9e-3f, 1.3e-3f};
    std::memcpy(rh[e].data() + ExpertRecord::kOffS2, s2, 12);
    HIP_CHECK(hipMemcpy(recs + size_t(e) * ExpertRecord::kBytes, rh[e].data(), ExpertRecord::kBytes,
                        hipMemcpyHostToDevice));
  }
  // router: logits rows with ties
  const int ldl = 1284;
  auto Lh = randf(size_t(Mmax) * ldl, 2.f);
  for (int m = 0; m < Mmax; m += 3) Lh[size_t(m) * ldl + 17] = Lh[size_t(m) * ldl + 200] = 9.f;  // exact tie in top-8
  float* L = dF(Lh);
  int *ids = dalloc<int>(size_t(Mmax) * 8), *sid = dalloc<int>(size_t(Mmax) * 8);
  float *w = dalloc<float>(size_t(Mmax) * 8), *sw = dalloc<float>(size_t(Mmax) * 8);
  std::vector<int> ids1, sid1;
  std::vector<float> w1, sw1;
  for (int m = 0; m < Mmax; ++m) {
    k::router_topk(L + size_t(m) * ldl, ldl, 1, ids, w, sid, sw, S);
    auto a = host(ids, 8), b = host(sid, 8);
    auto c = host(w, 8), d = host(sw, 8);
    ids1.insert(ids1.end(), a.begin(), a.end());
    sid1.insert(sid1.end(), b.begin(), b.end());
    w1.insert(w1.end(), c.begin(), c.end());
    sw1.insert(sw1.end(), d.begin(), d.end());
  }
  bool ok_r = true, rule = true;
  for (int M : kMs) {
    k::router_topk(L, ldl, M, ids, w, sid, sw, S);
    ok_r &= same_rows(host(ids, size_t(M) * 8), 0, ids1, 0, size_t(M) * 8) &&
            same_rows(host(sid, size_t(M) * 8), 0, sid1, 0, size_t(M) * 8) &&
            same_rows(host(w, size_t(M) * 8), 0, w1, 0, size_t(M) * 8) &&
            same_rows(host(sw, size_t(M) * 8), 0, sw1, 0, size_t(M) * 8);
  }
  for (int m = 0; m < Mmax; ++m) {  // rank rule on logits (softmax is monotone): desc, ties -> lower id
    std::vector<int> idx(kExperts);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(),
                     [&](int a, int b) { return Lh[size_t(m) * ldl + a] > Lh[size_t(m) * ldl + b]; });
    for (int j = 0; j < 8; ++j) rule &= ids1[size_t(m) * 8 + j] == idx[j];
    rule &= std::is_sorted(sid1.begin() + m * 8, sid1.begin() + m * 8 + 8);
  }
  check("router_topk: M rows == single rows (ids, weights, id-sorted copies)", ok_r);
  check("router_topk: rank order (prob desc, ties -> lower id), combination order ascending id", rule);

  // gate/up + down: M rows sharing experts (items with several members) vs each row alone
  auto Xh = randf(size_t(Mmax) * kHidden, 0.5f);
  float* X = dF(Xh);
  float *H = dalloc<float>(size_t(Mmax) * 8 * kInter), *Y = dalloc<float>(size_t(Mmax) * 8 * kHidden);
  k::MoeItem* items = dalloc<k::MoeItem>(NE);
  int* mem = dalloc<int>(size_t(Mmax) * 8);
  std::vector<int> rid(size_t(Mmax) * 8);  // per row 8 distinct experts of NE, sorted
  for (int m = 0; m < Mmax; ++m) {
    std::vector<int> p(NE);
    std::iota(p.begin(), p.end(), 0);
    std::shuffle(p.begin(), p.end(), rng);
    std::sort(p.begin(), p.begin() + 8);
    std::copy(p.begin(), p.begin() + 8, rid.begin() + m * 8);
  }
  auto build = [&](int r0, int M) {  // items for rows r0..r0+M-1 (members = (row - r0)*8 + slot)
    std::vector<k::MoeItem> it;
    std::vector<int> mm;
    int maxc = 0;
    for (int e = 0; e < NE; ++e) {
      const int first = int(mm.size());
      for (int i = 0; i < M * 8; ++i)
        if (rid[size_t(r0) * 8 + i] == e) mm.push_back(i);
      const int cnt = int(mm.size()) - first;
      if (cnt) it.push_back(k::MoeItem{recs + size_t(e) * ExpertRecord::kBytes, first, cnt});
      maxc = std::max(maxc, cnt);
    }
    upload(items, it);
    upload(mem, mm);
    return std::make_pair(int(it.size()), maxc);
  };
  std::vector<float> H1(size_t(Mmax) * 8 * kInter), Y1(size_t(Mmax) * 8 * kHidden);
  for (int m = 0; m < Mmax; ++m) {
    auto [ni, mc] = build(m, 1);
    k::moe_gateup(items, ni, mem, mc, X + size_t(m) * kHidden, kHidden, H, S);
    k::moe_down(items, ni, mem, mc, H, Y, S);
    auto h = host(H, size_t(8) * kInter), y = host(Y, size_t(8) * kHidden);
    std::copy(h.begin(), h.end(), H1.begin() + size_t(m) * 8 * kInter);
    std::copy(y.begin(), y.end(), Y1.begin() + size_t(m) * 8 * kHidden);
  }
  bool ok_m = true;
  for (int M : kMs) {
    auto [ni, mc] = build(0, M);
    k::moe_gateup(items, ni, mem, mc, X, kHidden, H, S);
    k::moe_down(items, ni, mem, mc, H, Y, S);
    ok_m &= same_rows(host(H, size_t(M) * 8 * kInter), 0, H1, 0, size_t(M) * 8 * kInter) &&
            same_rows(host(Y, size_t(M) * 8 * kHidden), 0, Y1, 0, size_t(M) * 8 * kHidden);
  }
  check("moe_gateup + moe_down (NVFP4): M rows sharing experts == single rows", ok_m);
  // FP64 reference of row 0 slot 0 (expert rid[0]): exact on-the-fly NVFP4 decode
  {
    const uint8_t* r = rh[rid[0]].data();
    double worst_h = 0, worst_y = 0;
    std::vector<double> h(kInter);
    for (int i = 0; i < kInter; ++i) {
      double gs = 0, us = 0, gm = 0, um = 0;
      for (int kx = 0; kx < kHidden; ++kx) {
        const double gt = nvfp4_w(r, ExpertRecord::kGateW, ExpertRecord::kGateS, 0, i, kx, kHidden) * Xh[kx];
        const double ut = nvfp4_w(r, ExpertRecord::kUpW, ExpertRecord::kUpS, 1, i, kx, kHidden) * Xh[kx];
        gs += gt; us += ut; gm += std::fabs(gt); um += std::fabs(ut);
      }
      h[i] = gs / (1.0 + std::exp(-gs)) * us;
      const double mag = gm * um + 1e-30;  // error bound scale of a product of two FP32 dot products
      const double eh = std::fabs(h[i] - H1[i]) / mag;
      worst_h = std::isfinite(eh) ? std::max(worst_h, eh) : INFINITY;
    }
    for (int j = 0; j < 256; ++j) {
      double ys = 0, ym = 0;
      for (int i = 0; i < kInter; ++i) {
        const double t = nvfp4_w(r, ExpertRecord::kDownW, ExpertRecord::kDownS, 2, j, i, kInter) * double(H1[i]);
        ys += t; ym += std::fabs(t);
      }
      const double ey = std::fabs(ys - Y1[j]) / (ym + 1e-30);
      worst_y = std::isfinite(ey) ? std::max(worst_y, ey) : INFINITY;
    }
    std::printf("  sample: H1[0..2] %.6e %.6e %.6e ref %.6e %.6e %.6e | Y1[0..1] %.6e %.6e\n", H1[0], H1[1], H1[2], h[0], h[1],
                h[2], Y1[0], Y1[1]);
    char d[96];
    std::snprintf(d, sizeof d, "gate/up rel %.2e, down rel %.2e", worst_h, worst_y);
    check("moe NVFP4 decode + FP32 dot vs FP64 host decode (e2m1 x e4m3 x s2)", worst_h < 1e-5 && worst_y < 1e-5, d);
  }
  // combine + silu_mul
  {
    auto shh = randf(size_t(Mmax) * kHidden);
    float *sh = dF(shh), *out = dalloc<float>(size_t(Mmax) * kHidden), *hh = dalloc<float>(size_t(Mmax) * 512);
    upload(Y, Y1);
    upload(sw, sw1);
    std::vector<float> o1, s1;
    for (int m = 0; m < Mmax; ++m) {
      k::moe_combine(Y + size_t(m) * 8 * kHidden, sw + m * 8, sh + size_t(m) * kHidden, L + size_t(m) * ldl + 1280,
                     ldl, out, 1, S);
      k::silu_mul(L + size_t(m) * ldl + 256, ldl, L + size_t(m) * ldl + 768, ldl, hh, 512, 1, S);
      auto a = host(out, kHidden), b = host(hh, 512);
      o1.insert(o1.end(), a.begin(), a.end());
      s1.insert(s1.end(), b.begin(), b.end());
    }
    bool ok = true;
    for (int M : kMs) {
      k::moe_combine(Y, sw, sh, L + 1280, ldl, out, M, S);
      k::silu_mul(L + 256, ldl, L + 768, ldl, hh, 512, M, S);
      ok &= same_rows(host(out, size_t(M) * kHidden), 0, o1, 0, size_t(M) * kHidden) &&
            same_rows(host(hh, size_t(M) * 512), 0, s1, 0, size_t(M) * 512);
    }
    check("moe_combine + silu_mul: M rows == single rows", ok);
    (void)hipFree(sh); (void)hipFree(out); (void)hipFree(hh);
  }
  for (void* p : {(void*)recs, (void*)L, (void*)ids, (void*)sid, (void*)w, (void*)sw, (void*)X, (void*)H, (void*)Y,
                  (void*)items, (void*)mem})
    (void)hipFree(p);
}

// ------------------------------------------------------------------ PLE (stateful conv)
void test_ple() {
  const int Mmax = 64;
  std::vector<uint8_t> raw(size_t(Mmax) * kPleHeads * kPleRowBytes);
  for (auto& b : raw) b = uint8_t(rng() % 0x7f) | uint8_t((rng() & 1) << 7);
  uint8_t* draw = dalloc<uint8_t>(raw.size());
  upload(draw, raw);
  float* emb = dalloc<float>(size_t(Mmax) * kHidden);
  auto keyh = randf(size_t(Mmax) * kWidth), qh = randf(size_t(Mmax) * kWidth), vh = randf(size_t(Mmax) * kHidden);
  auto gvnh = randf(size_t(Mmax) * kWidth), xh = randf(size_t(Mmax) * kWidth), st0 = randf(size_t(kPleState) * kWidth);
  auto cw = randbf(size_t(kWidth) * 4, 0.3f);
  float *key = dF(keyh), *qq = dF(qh), *val = dF(vh), *gv = dalloc<float>(size_t(Mmax) * kWidth), *gvn = dF(gvnh);
  float *x = dalloc<float>(xh.size()), *st = dalloc<float>(st0.size());
  bf16* dcw = dB(cw);
  bool ok_d = true, ok_g = true, ok_c = true;
  for (int M : kMs) {
    upload(x, xh);
    upload(st, st0);
    for (int m = 0; m < M; ++m) {
      k::ple_decode(draw + size_t(m) * kPleHeads * kPleRowBytes, 0.37f, emb + size_t(m) * kHidden, 1, S);
      k::ple_gate(key + size_t(m) * kWidth, qq + size_t(m) * kWidth, val + size_t(m) * kHidden, gv + size_t(m) * kWidth,
                  1, S);
      k::ple_conv_add(gvn + size_t(m) * kWidth, st, dcw, gv + size_t(m) * kWidth, x + size_t(m) * kWidth, 1, S);
    }
    auto e1 = host(emb, size_t(M) * kHidden), g1 = host(gv, size_t(M) * kWidth), x1 = host(x, size_t(M) * kWidth),
         s1 = host(st, st0.size());
    upload(x, xh);
    upload(st, st0);
    k::ple_decode(draw, 0.37f, emb, M, S);
    k::ple_gate(key, qq, val, gv, M, S);
    k::ple_conv_add(gvn, st, dcw, gv, x, M, S);
    ok_d &= same(e1, host(emb, size_t(M) * kHidden));
    ok_g &= same(g1, host(gv, size_t(M) * kWidth));
    ok_c &= same(x1, host(x, size_t(M) * kWidth)) && same(s1, host(st, st0.size()));
  }
  // exact FP8 decode
  auto e = host(emb, size_t(kHidden));
  bool exact = true;
  for (int i = 0; i < kHidden; ++i) exact &= e[i] == e4m3_host(raw[i]) * 0.37f;
  check("ple_decode: M rows == single rows", ok_d);
  check("ple_decode: exact FP8-E4M3 x scale", exact);
  check("ple_gate: M rows == single rows", ok_g);
  check("ple_conv_add: M tokens in one call == token by token (residual + 9-state)", ok_c);
  for (void* p : {(void*)draw, (void*)emb, (void*)key, (void*)qq, (void*)val, (void*)gv, (void*)gvn, (void*)x,
                  (void*)st, (void*)dcw})
    (void)hipFree(p);
}


// ------------------------------------------------------------------ Phase 4: verify ping-pong + replay, taps, drafts
void test_spec() {
  constexpr int kTapWidth = 5 * kHidden;
  // GDN: an out-of-place verify of M rows leaves the input state untouched and equals the in-place run; replaying
  // the first a rows from the pre-verify state (Engine::accept) == a tokens decoded one at a time.
  const int ldp = kGdnQkv + kGdnZ + 2 * kGdnVH, Mmax = 8;
  auto Ph = randf(size_t(Mmax) * ldp);
  auto S0 = randf(size_t(kGdnVH) * kGdnDK * kGdnDV, 0.05f), c0 = randf(size_t(kGdnQkv) * 3);
  auto cw = randbf(size_t(kGdnQkv) * kConvK, 0.3f), Al = randbf(kGdnVH, 0.5f), dt = randbf(kGdnVH, 0.5f),
       gw = randbf(kGdnDV, 0.3f);
  float *P = dF(Ph), *St = dalloc<float>(S0.size()), *cs = dalloc<float>(c0.size());
  float *St2 = dalloc<float>(S0.size()), *cs2 = dalloc<float>(c0.size());
  float *C = dalloc<float>(size_t(Mmax) * kGdnQkv), *Y = dalloc<float>(size_t(Mmax) * kGdnZ);
  bf16 *dcw = dB(cw), *dAl = dB(Al), *ddt = dB(dt), *dgw = dB(gw);
  bool ok_full = true, ok_keep = true, ok_rep = true;
  int cases = 0;
  for (int M = 1; M <= Mmax; ++M) {
    upload(St, S0);
    upload(cs, c0);
    k::gdn_conv(P, ldp, cs, dcw, C, M, S);
    k::gdn_recurrent(C, P, ldp, St, dAl, ddt, dgw, Y, M, S);
    auto sM = host(St, S0.size()), cM = host(cs, c0.size()), yM = host(Y, size_t(M) * kGdnZ);
    upload(St, S0);
    upload(cs, c0);
    k::gdn_conv(P, ldp, cs, dcw, C, M, S, cs2);
    k::gdn_recurrent(C, P, ldp, St, dAl, ddt, dgw, Y, M, S, St2);
    ok_full &= same(sM, host(St2, S0.size())) && same(cM, host(cs2, c0.size())) && same(yM, host(Y, size_t(M) * kGdnZ));
    ok_keep &= same(S0, host(St, S0.size())) && same(c0, host(cs, c0.size()));
    for (int a = 1; a <= M; ++a) {
      upload(St2, S0);  // reference: a tokens one at a time, in place
      upload(cs2, c0);
      for (int m = 0; m < a; ++m) {
        k::gdn_conv(P + size_t(m) * ldp, ldp, cs2, dcw, C, 1, S);
        k::gdn_recurrent(C, P + size_t(m) * ldp, ldp, St2, dAl, ddt, dgw, Y, 1, S);
      }
      auto sr = host(St2, S0.size()), cr = host(cs2, c0.size());
      HIP_CHECK(hipMemset(St2, 0, S0.size() * 4));
      HIP_CHECK(hipMemset(cs2, 0, c0.size() * 4));
      k::gdn_conv(P, ldp, cs, dcw, C, a, S, cs2);  // replay from the untouched pre-verify state
      k::gdn_recurrent(C, P, ldp, St, dAl, ddt, dgw, Y, a, S, St2);
      ok_rep &= same(sr, host(St2, S0.size())) && same(cr, host(cs2, c0.size()));
      ++cases;
    }
  }
  check("gdn out-of-place (verify) == in-place, M = 1..8", ok_full);
  check("gdn out-of-place: pre-verify state untouched", ok_keep);
  check("gdn replay of a rows (accept) == a single-token steps, all " + std::to_string(cases) + " (M, a)", ok_rep);
  for (void* p : {(void*)P, (void*)St, (void*)cs, (void*)St2, (void*)cs2, (void*)C, (void*)Y, (void*)dcw, (void*)dAl,
                  (void*)ddt, (void*)dgw})
    (void)hipFree(p);

  // PLE conv: out-of-place == in-place; ple_state_roll(a) == the state after a rows
  {
    auto gvnh = randf(size_t(Mmax) * kWidth), gvh = randf(size_t(Mmax) * kWidth), xh = randf(size_t(Mmax) * kWidth),
         st0 = randf(size_t(kPleState) * kWidth);
    auto pw = randbf(size_t(kWidth) * 4, 0.3f);
    float *gvn = dF(gvnh), *gv = dF(gvh), *x = dalloc<float>(xh.size()), *st = dalloc<float>(st0.size()),
          *st2 = dalloc<float>(st0.size());
    bf16* dpw = dB(pw);
    bool ok_o = true, ok_r = true;
    for (int M = 1; M <= Mmax; ++M) {
      upload(x, xh);
      upload(st, st0);
      k::ple_conv_add(gvn, st, dpw, gv, x, M, S);
      auto xr = host(x, size_t(M) * kWidth), sr = host(st, st0.size());
      upload(x, xh);
      upload(st, st0);
      k::ple_conv_add(gvn, st, dpw, gv, x, M, S, st2);
      ok_o &= same(xr, host(x, size_t(M) * kWidth)) && same(sr, host(st2, st0.size())) && same(st0, host(st, st0.size()));
      for (int a = 1; a <= M; ++a) {
        upload(x, xh);
        upload(st, st0);
        k::ple_conv_add(gvn, st, dpw, gv, x, a, S);
        auto sa = host(st, st0.size());
        upload(st, st0);
        HIP_CHECK(hipMemset(st2, 0, st0.size() * 4));
        k::ple_state_roll(st, gvn, st2, a, S);
        ok_r &= same(sa, host(st2, st0.size()));
      }
    }
    check("ple_conv_add out-of-place == in-place (input state untouched)", ok_o);
    check("ple_state_roll(a) == state after a rows, all (M, a)", ok_r);
    for (void* p : {(void*)gvn, (void*)gv, (void*)x, (void*)st, (void*)st2, (void*)dpw}) (void)hipFree(p);
  }

  // taps: mean of the 4 streams, exact expression, M rows == single rows
  {
    const int M = 64;
    auto xh = randf(size_t(M) * kWidth);
    float *x = dF(xh), *o = dalloc<float>(size_t(M) * kTapWidth), *o1 = dalloc<float>(size_t(M) * kTapWidth);
    k::tap_mean(x, kWidth, o + kHidden, kTapWidth, M, S);
    for (int m = 0; m < M; ++m) k::tap_mean(x + size_t(m) * kWidth, kWidth, o1 + size_t(m) * kTapWidth + kHidden, kTapWidth, 1, S);
    auto a = host(o, size_t(M) * kTapWidth), b = host(o1, size_t(M) * kTapWidth);
    bool exact = true;
    for (int m = 0; m < M; ++m)
      for (int i = 0; i < kHidden; ++i) {
        const float* r = xh.data() + size_t(m) * kWidth;
        const float v = (((r[i] + r[kHidden + i]) + r[2 * kHidden + i]) + r[3 * kHidden + i]) * 0.25f;
        exact &= a[size_t(m) * kTapWidth + kHidden + i] == v;
      }
    check("tap_mean: M rows == single rows", same(a, b));
    check("tap_mean: exact (((x0+x1)+x2)+x3)*0.25", exact);
    (void)hipFree(x); (void)hipFree(o); (void)hipFree(o1);
  }

  // draft kernels (affect only proposals): rms rows, conv, top-K, BF16 experts
  {
    const int M = 8;
    auto xh = randf(size_t(M) * kWidth);
    auto w = randbf(kWidth, 0.2f);
    float *x = dF(xh), *y = dalloc<float>(size_t(M) * kWidth), *y1 = dalloc<float>(size_t(M) * kWidth);
    bf16* dw = dB(w);
    bool ok = true;
    for (int zc = 0; zc < 2; ++zc)
      for (int n : {kHidden, kWidth}) {
        k::rms_rows(x, kWidth, dw, y, kWidth, n, M, zc, kEps, S);
        for (int m = 0; m < M; ++m)
          k::rms_rows(x + size_t(m) * kWidth, kWidth, dw, y1 + size_t(m) * kWidth, kWidth, n, 1, zc, kEps, S);
        ok &= same(host(y, size_t(M) * kWidth), host(y1, size_t(M) * kWidth));
      }
    check("rms_rows (draft norms): M rows == single rows", ok);
    // DFlash2 conv vs a host replica of the same expression order
    auto dyn = randf(size_t(M) * 512), res = randf(size_t(M) * kHidden);
    auto base = randbf(size_t(2) * kHidden, 0.5f);
    float *ddyn = dF(dyn), *dres = dF(res);
    bf16* dbase = dB(base);
    k::df2_conv(x, ddyn, 512, 256, dbase, dres, y, M, S);
    auto g = host(y, size_t(M) * kHidden);
    bool cex = true;
    for (int r = 0; r < M; ++r)
      for (int i = 0; i < kHidden; ++i) {
        const float x0 = xh[size_t(r) * kHidden + i], x1 = r ? xh[size_t(r - 1) * kHidden + i] : 0.f;
        const float* d = dyn.data() + size_t(r) * 512 + 256;
        float c = 0.f;
        c = c + bf2f(base[i]) * x0;
        c = c + d[i >> 4] * x0;
        c = c + bf2f(base[kHidden + i]) * x1;
        c = c + d[128 + (i >> 4)] * x1;
        cex &= g[size_t(r) * kHidden + i] == res[size_t(r) * kHidden + i] + c;
      }
    check("df2_conv == host replica (bitwise)", cex);
    // top-16 over the vocabulary with planted ties
    const int R = 7;
    auto L = randf(size_t(R) * kVocab);
    for (int r = 0; r < R; ++r) {
      L[size_t(r) * kVocab + 1000] = 9.f;
      L[size_t(r) * kVocab + 5] = 9.f;
      L[size_t(r) * kVocab + 200000] = 9.f;
    }
    float* dL = dF(L);
    void* scr = dalloc<uint8_t>(k::topk_scratch_bytes(R, kVocab));
    float* tv = dalloc<float>(size_t(R) * k::kTopKMax);
    int* ti = dalloc<int>(size_t(R) * k::kTopKMax);
    k::topk_rows(dL, kVocab, kVocab, R, 16, scr, tv, ti, S);
    auto hv = host(tv, size_t(R) * 16);
    auto hi = host(ti, size_t(R) * 16);
    bool tk = true;
    for (int r = 0; r < R; ++r) {
      std::vector<int> id(kVocab);
      std::iota(id.begin(), id.end(), 0);
      const float* lr = L.data() + size_t(r) * kVocab;
      std::partial_sort(id.begin(), id.begin() + 16, id.end(),
                        [&](int a, int b) { return lr[a] > lr[b] || (lr[a] == lr[b] && a < b); });
      for (int j = 0; j < 16; ++j) tk &= hi[size_t(r) * 16 + j] == id[j] && hv[size_t(r) * 16 + j] == lr[id[j]];
    }
    check("topk_rows: exact top-16 (ties -> lower id) per row", tk);
    // BF16 routed experts: M rows (own expert sets) == single rows
    const int E = 4;
    auto Wgu = randbf(size_t(E) * 1024 * kHidden, 0.03f), Wd = randbf(size_t(E) * kHidden * 512, 0.03f);
    bf16 *dgu = dB(Wgu), *dd = dB(Wd);
    std::vector<int> sid(size_t(M) * kTopK);
    for (auto& v : sid) v = int(rng() % E);
    int* dsid = dalloc<int>(sid.size());
    upload(dsid, sid);
    float *H = dalloc<float>(size_t(M) * kTopK * 512), *Ye = dalloc<float>(size_t(M) * kTopK * kHidden);
    float *H1 = dalloc<float>(size_t(M) * kTopK * 512), *Ye1 = dalloc<float>(size_t(M) * kTopK * kHidden);
    k::bf16_moe_gateup(dsid, dgu, x, H, M, S);
    k::bf16_moe_down(dsid, dd, H, Ye, M, S);
    for (int m = 0; m < M; ++m) {
      k::bf16_moe_gateup(dsid + m * kTopK, dgu, x + size_t(m) * kHidden, H1 + size_t(m) * kTopK * 512, 1, S);
      k::bf16_moe_down(dsid + m * kTopK, dd, H1 + size_t(m) * kTopK * 512, Ye1 + size_t(m) * kTopK * kHidden, 1, S);
    }
    check("bf16_moe (MTP experts): M rows == single rows",
          same(host(Ye, size_t(M) * kTopK * kHidden), host(Ye1, size_t(M) * kTopK * kHidden)));
    for (void* p : {(void*)x, (void*)y, (void*)y1, (void*)dw, (void*)ddyn, (void*)dres, (void*)dbase, (void*)dL, scr,
                    (void*)tv, (void*)ti, (void*)dgu, (void*)dd, (void*)dsid, (void*)H, (void*)Ye, (void*)H1, (void*)Ye1})
      (void)hipFree(p);
  }
}

// ------------------------------------------------------------------ KvStore paged vs contiguous
void test_kv(const std::string& cold_dir, bool warm_direct) {
  const std::string tag = warm_direct ? "kv[warm-direct]: " : "kv[tier-1 fill, Phase 2]: ";
  KvConfig pc, cc;
  pc.warm_direct = warm_direct;
  pc.paged = true;
  pc.max_ctx = 4096;
  pc.hot_units = 24;   // 10 layers share 24 hot slots: constant eviction
  pc.warm_units = 96;  // ~9.6 blocks per layer in RAM: the rest goes to the cold file
  pc.cold_dir = cold_dir;
  pc.frontier_tokens = 64;
  pc.stage_units = 600;
  pc.verbose = false;
  cc = pc;
  cc.paged = false;
  DeviceArena ap, ac;
  KvStore P(pc, ap, S), C(cc, ac, S);
  std::vector<std::vector<uint8_t>> truth(kNumQsa);  // expected committed units per layer
  std::vector<std::vector<bf16>> tbk(kNumQsa);
  int total = 0;
  auto write_tokens = [&](KvStore& kv, int p0, int n, uint32_t seed) {  // random K/V + block keys for the new blocks
    std::mt19937 r(seed);
    for (int qi = 0; qi < kNumQsa; ++qi) {
      const k::QsaFrontier f = kv.frontier(qi);
      for (int b = p0 / 4; b < (p0 + n + 3) / 4; ++b) {
        std::vector<uint8_t> u(k::kUnitBytes);
        for (auto& x : u) x = uint8_t(r());
        std::vector<bf16> key(kIdxD);
        for (auto& x : key) x = bf16(r() & 0x7f7f);
        HIP_CHECK(hipMemcpy(f.units + size_t(b & (f.fcap_units - 1)) * k::kUnitBytes, u.data(), u.size(),
                            hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(f.bk + size_t(b & (f.fcap_units - 1)) * kIdxD, key.data(), 256, hipMemcpyHostToDevice));
        if (&kv == &P) {
          if (int(truth[qi].size()) < (b + 1) * k::kUnitBytes) truth[qi].resize(size_t(b + 1) * k::kUnitBytes);
          std::memcpy(truth[qi].data() + size_t(b) * k::kUnitBytes, u.data(), u.size());
          if (int(tbk[qi].size()) < (b + 1) * kIdxD) tbk[qi].resize(size_t(b + 1) * kIdxD);
          std::memcpy(tbk[qi].data() + size_t(b) * kIdxD, key.data(), 256);
        }
      }
    }
  };
  bool ok_stage = true, ok_truth = true, ok_dev = true;
  int gathers = 0;
  for (int step = 0; step < 100; ++step) {
    const int n = 4 * (1 + int(rng() % 8));  // whole blocks per step (the engine's partial blocks stay in the frontier)
    const uint32_t seed = rng();
    for (KvStore* kv : {&P, &C}) {
      kv->append(n);
      write_tokens(*kv, total, n, seed);
      kv->commit(total + n);
    }
    total += n;
    if (step % 5 == 4) {  // rollback of uncommitted data never touches committed data
      for (KvStore* kv : {&P, &C}) {
        kv->append(8);
        std::vector<uint8_t> junk(k::kUnitBytes, 0xEE);
        for (int qi = 0; qi < kNumQsa; ++qi)
          for (int b = total / 4; b < total / 4 + 2; ++b)
            HIP_CHECK(hipMemcpy(kv->frontier(qi).units + size_t(b & 15) * k::kUnitBytes, junk.data(), junk.size(),
                                hipMemcpyHostToDevice));
        kv->rollback_to(total);
      }
    }
    // random gathers: ascending subsets of committed blocks
    for (int qi = 0; qi < kNumQsa; qi += 3) {
      const int nb = total / 4;
      std::vector<int> bl(nb);
      std::iota(bl.begin(), bl.end(), 0);
      std::shuffle(bl.begin(), bl.end(), rng);
      bl.resize(std::min<int>(nb, 1 + int(rng() % 520)));
      std::sort(bl.begin(), bl.end());
      P.gather(qi, bl.data(), int(bl.size()));
      auto sp = host(P.staging(), bl.size() * k::kUnitBytes);
      C.gather(qi, bl.data(), int(bl.size()));
      auto sc = host(C.staging(), bl.size() * k::kUnitBytes);
      ok_stage &= same(sp, sc);
      for (size_t i = 0; i < bl.size(); ++i)
        ok_truth &= std::memcmp(sp.data() + i * k::kUnitBytes, truth[qi].data() + size_t(bl[i]) * k::kUnitBytes,
                                k::kUnitBytes) == 0;
      ++gathers;
    }
  }
  // device single-row gather (contiguous always; paged when every committed block of the layer is hot)
  {
    const int pos = total - 1, nb = (pos + 1) / 4;
    int* dsel = dalloc<int>(512);
    std::vector<int> sel(nb);
    std::iota(sel.begin(), sel.end(), 0);
    std::shuffle(sel.begin(), sel.end(), rng);
    sel.resize(std::min(nb, 512));
    std::sort(sel.begin(), sel.end());
    upload(dsel, sel);
    k::AttnRow* row = dalloc<k::AttnRow>(1);
    int* list = dalloc<int>(512);
    C.gather_single_dev(0, dsel, pos, row, list);
    auto sd = host(C.staging(), sel.size() * k::kUnitBytes);
    for (size_t i = 0; i < sel.size(); ++i)
      ok_dev &= std::memcmp(sd.data() + i * k::kUnitBytes, truth[0].data() + size_t(sel[i]) * k::kUnitBytes,
                            k::kUnitBytes) == 0;
    (void)hipFree(dsel); (void)hipFree(row); (void)hipFree(list);
  }
  bool ok_bk = true, ok_unit = true;
  for (int qi = 0; qi < kNumQsa; ++qi) {
    const int nb = total / 4;
    auto a = host(P.bk(qi), size_t(nb) * kIdxD), b = host(C.bk(qi), size_t(nb) * kIdxD);
    ok_bk &= same(a, b) && std::memcmp(a.data(), tbk[qi].data(), a.size() * 2) == 0;
    std::vector<uint8_t> u(k::kUnitBytes);
    for (int bb = 0; bb < nb; bb += 7) {
      P.read_committed_unit(qi, bb, u.data());
      ok_unit &= std::memcmp(u.data(), truth[qi].data() + size_t(bb) * k::kUnitBytes, k::kUnitBytes) == 0;
    }
  }
  const KvCounters& c = P.counters();
  char d[400];
  std::snprintf(d, sizeof d,
                "%d tokens, %d gathers; hot hits %llu misses %llu evictions %llu, warm fetches %llu evictions %llu, "
                "cold writes %llu fetches %llu, warm-direct units %llu (%s)",
                total, gathers, (unsigned long long)c.hot_hits, (unsigned long long)c.hot_misses,
                (unsigned long long)c.hot_evictions, (unsigned long long)c.warm_fetches,
                (unsigned long long)c.warm_evictions, (unsigned long long)c.cold_writes,
                (unsigned long long)c.cold_fetches, (unsigned long long)c.warm_direct, P.cold_backend());
  check(tag + "paged (tiny tiers) staging == contiguous staging", ok_stage, d);
  check(tag + "staging bytes == written blocks (after rollbacks)", ok_truth);
  check(tag + "indexer key arrays paged == contiguous == written", ok_bk);
  check(tag + "committed units read back exactly (paged)", ok_unit);
  check(tag + "device single-row gather (contiguous)", ok_dev);
  check(tag + "tiny tiers exercised hot eviction, warm eviction and cold reads",
        c.hot_evictions > 0 && c.warm_evictions > 0 && c.cold_fetches > 0 && c.cold_writes > 0 &&
            (c.warm_direct > 0) == warm_direct);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string cold_dir = argc > 1 ? argv[1] : "./kv_cold";
  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipStreamCreate(&S));
  {
    float inv[kRot / 2];
    for (int i = 0; i < kRot / 2; ++i) inv[i] = 1.0f / powf(kRopeTheta, float(2 * i) / float(kRot));
    k::set_rope_inv_freq(inv);
  }
  test_gemv();
  test_hc();
  test_verify_kernels();
  test_gdn();
  test_qsa();
  test_moe();
  test_ple();
  test_spec();
  test_kv(cold_dir, true);
  test_kv(cold_dir, false);
  std::printf("kernel_tests: %d passed, %d failed -> %s\n", n_pass, n_fail, n_fail ? "FAIL" : "PASS");
  return n_fail ? 1 : 0;
}
