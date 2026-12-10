// Routed NVFP4 experts (W4A16): weights = checkpoint bits, decoded exactly per element as
// w = (e2m1(nibble) * e4m3(scale)) * weight_scale_2 (e2m1 * e4m3 is exact in FP32; the product with
// weight_scale_2 is the one rounding the reference makes too), FP32 activations, FP32 FMA accumulation.
//
// Per (weight row, token) order, identical for every member count: the row is cut in 16-byte chunks of 32
// elements; chunk c is owned by lane c % L (L = 32 for gate/up rows of 2048, L = 16 lanes = half a wave for
// down rows of 512) in round c / L; inside a lane, element e of each chunk goes to FMA chain e % 4, chunks
// in round order; then sum4 and the lane butterfly (32 or 16 lanes).
#include <hip/hip_runtime.h>

#include "common.hpp"
#include "expert_pack.hpp"
#include "kernels.hpp"
#include "kutil.hpp"

namespace qsr::k {
namespace {
using namespace dev;

__host__ __device__ inline int cdiv(int a, int b) { return (a + b - 1) / b; }

// 8 E2M1 nibbles of one word (low nibble = even element) -> exact fp32 via E4M3 codes (v_perm LUT) and
// v_cvt_pk_f32_fp8 ({0,.5,1,1.5,2,3,4,6} are exact E4M3 values). Port of inkling FmtNv::word; checked
// against the scalar decoder in tests/kernel_tests.cpp.
__device__ __forceinline__ void e2m1x8(uint32_t w, float* o) {
  const uint32_t LUT_LO = 0x3C383000u, LUT_HI = 0x4C484440u;
  const uint32_t lo = __builtin_amdgcn_perm(LUT_HI, LUT_LO, w & 0x07070707u) | ((w << 4) & 0x80808080u);
  const uint32_t hi = __builtin_amdgcn_perm(LUT_HI, LUT_LO, (w >> 4) & 0x07070707u) | (w & 0x80808080u);
  const auto a = __builtin_amdgcn_cvt_pk_f32_fp8(int(lo), false), b = __builtin_amdgcn_cvt_pk_f32_fp8(int(lo), true);
  const auto c = __builtin_amdgcn_cvt_pk_f32_fp8(int(hi), false), d = __builtin_amdgcn_cvt_pk_f32_fp8(int(hi), true);
  o[0] = a[0]; o[1] = c[0]; o[2] = a[1]; o[3] = c[1]; o[4] = b[0]; o[5] = d[0]; o[6] = b[1]; o[7] = d[1];
}
// decode one 16-byte chunk (32 weights) with its two block scales and weight_scale_2
__device__ __forceinline__ void decode_chunk(uint4 w, uint32_t sc2, float s2, float (&o)[32]) {
  e2m1x8(w.x, o);
  e2m1x8(w.y, o + 8);
  e2m1x8(w.z, o + 16);
  e2m1x8(w.w, o + 24);
  const float sa = e4m3(sc2 & 0xffu), sb = e4m3((sc2 >> 8) & 0xffu);
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i] = (o[i] * sa) * s2;
#pragma unroll
  for (int i = 16; i < 32; ++i) o[i] = (o[i] * sb) * s2;
}
__device__ __forceinline__ void dot_chunk(const float (&w)[32], const float* x, float (&acc)[4]) {
  const float4* xp = reinterpret_cast<const float4*>(x);
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const float4 v = xp[q];
    acc[0] = fmaf(w[4 * q + 0], v.x, acc[0]);
    acc[1] = fmaf(w[4 * q + 1], v.y, acc[1]);
    acc[2] = fmaf(w[4 * q + 2], v.z, acc[2]);
    acc[3] = fmaf(w[4 * q + 3], v.w, acc[3]);
  }
}
__device__ __forceinline__ float half_wave_sum(float v) {  // butterfly 8, 4, 2, 1 inside 16-lane rows
  v += QSR_DPP_XMASK(v, 8);
  v += QSR_DPP_XMASK(v, 4);
  v += QSR_DPP_XMASK(v, 2);
  v += QSR_DPP_XMASK(v, 1);
  return v;
}

using R = ExpertRecord;

// grid (512/8, nitems, member tiles of MT); wave -> weight row r of gate and up.
template <int MT>
__global__ __launch_bounds__(256) void moe_gateup_k(const MoeItem* __restrict__ items, const int* __restrict__ members,
                                                    const float* __restrict__ X, int ldx, float* __restrict__ H) {
  const MoeItem it = items[blockIdx.y];
  const int ms = blockIdx.z * MT;
  if (ms >= it.count) return;
  const int cnt = min(MT, it.count - ms);
  const int w = wave_id(), lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + w;
  const uint8_t* rec = it.rec;
  const float s2g = *reinterpret_cast<const float*>(rec + R::kOffS2);
  const float s2u = *reinterpret_cast<const float*>(rec + R::kOffS2 + 4);
  const uint4* gw = reinterpret_cast<const uint4*>(rec + R::kGateW + size_t(r) * (kHidden / 2));
  const uint4* uw = reinterpret_cast<const uint4*>(rec + R::kUpW + size_t(r) * (kHidden / 2));
  const uint16_t* gs = reinterpret_cast<const uint16_t*>(rec + R::kGateS + size_t(r) * (kHidden / 16));
  const uint16_t* us = reinterpret_cast<const uint16_t*>(rec + R::kUpS + size_t(r) * (kHidden / 16));
  int mem[MT];
  const float* xr[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    mem[m] = members[it.first + ms + (m < cnt ? m : 0)];
    xr[m] = X + size_t(mem[m] >> 3) * ldx;
  }
  float ag[MT][4], au[MT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int j = 0; j < 4; ++j) { ag[m][j] = 0.f; au[m][j] = 0.f; }
  constexpr int kChunks = kHidden / 32;  // 64 chunks per row
  const uint4 g0 = gw[lane], g1 = gw[lane + 32], u0 = uw[lane], u1 = uw[lane + 32];
  const uint32_t gs0 = gs[lane], gs1 = gs[lane + 32], us0 = us[lane], us1 = us[lane + 32];
#pragma unroll
  for (int round = 0; round < kChunks / 32; ++round) {
    const int c = lane + 32 * round;
    float wg[32], wu[32];
    decode_chunk(round ? g1 : g0, round ? gs1 : gs0, s2g, wg);
    decode_chunk(round ? u1 : u0, round ? us1 : us0, s2u, wu);
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      if (m < cnt) {
        dot_chunk(wg, xr[m] + c * 32, ag[m]);
        dot_chunk(wu, xr[m] + c * 32, au[m]);
      }
    }
  }
  float t[2 * MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) { t[2 * m] = sum4(ag[m]); t[2 * m + 1] = sum4(au[m]); }
  wave_sum_n<2 * MT>(t);
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < MT; ++m)
      if (m < cnt) H[size_t(mem[m]) * kInter + r] = siluf_(t[2 * m]) * t[2 * m + 1];
  }
}

// grid (2048/16, nitems, tiles); half-wave -> down row j (lanes 0-15 row 2w', 16-31 row 2w'+1), lane -> chunk.
template <int MT>
__global__ __launch_bounds__(256) void moe_down_k(const MoeItem* __restrict__ items, const int* __restrict__ members,
                                                  const float* __restrict__ Hb, float* __restrict__ Y) {
  const MoeItem it = items[blockIdx.y];
  const int ms = blockIdx.z * MT;
  if (ms >= it.count) return;
  const int cnt = min(MT, it.count - ms);
  const int w = wave_id(), lane = threadIdx.x & 31;
  const int j = blockIdx.x * 16 + w * 2 + (lane >> 4);
  const int c = lane & 15;  // chunk of 32 elements (row of 512 = 16 chunks)
  const uint8_t* rec = it.rec;
  const float s2d = *reinterpret_cast<const float*>(rec + R::kOffS2 + 8);
  const uint4 wv = reinterpret_cast<const uint4*>(rec + R::kDownW + size_t(j) * (kInter / 2))[c];
  const uint32_t sc = reinterpret_cast<const uint16_t*>(rec + R::kDownS + size_t(j) * (kInter / 16))[c];
  float wd[32];
  decode_chunk(wv, sc, s2d, wd);
  int mem[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) mem[m] = members[it.first + ms + (m < cnt ? m : 0)];
  float t[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (m < cnt) dot_chunk(wd, Hb + size_t(mem[m]) * kInter + c * 32, acc);
    t[m] = half_wave_sum(sum4(acc));
  }
  if (c == 0) {
#pragma unroll
    for (int m = 0; m < MT; ++m)
      if (m < cnt) Y[size_t(mem[m]) * kHidden + j] = t[m];
  }
}

}  // namespace

void moe_gateup(const MoeItem* items, int nitems, const int* members, int max_count, const float* X, int ldx, float* H,
                hipStream_t s) {
  if (nitems <= 0) return;
  if (max_count <= 1) moe_gateup_k<1><<<dim3(kInter / 8, nitems, 1), 256, 0, s>>>(items, members, X, ldx, H);
  else if (max_count <= 2) moe_gateup_k<2><<<dim3(kInter / 8, nitems, 1), 256, 0, s>>>(items, members, X, ldx, H);
  else if (max_count <= 4) moe_gateup_k<4><<<dim3(kInter / 8, nitems, 1), 256, 0, s>>>(items, members, X, ldx, H);
  else moe_gateup_k<8><<<dim3(kInter / 8, nitems, cdiv(max_count, 8)), 256, 0, s>>>(items, members, X, ldx, H);
}
void moe_down(const MoeItem* items, int nitems, const int* members, int max_count, const float* H, float* Y,
              hipStream_t s) {
  if (nitems <= 0) return;
  if (max_count <= 1) moe_down_k<1><<<dim3(kHidden / 16, nitems, 1), 256, 0, s>>>(items, members, H, Y);
  else if (max_count <= 2) moe_down_k<2><<<dim3(kHidden / 16, nitems, 1), 256, 0, s>>>(items, members, H, Y);
  else if (max_count <= 4) moe_down_k<4><<<dim3(kHidden / 16, nitems, 1), 256, 0, s>>>(items, members, H, Y);
  else moe_down_k<8><<<dim3(kHidden / 16, nitems, cdiv(max_count, 8)), 256, 0, s>>>(items, members, H, Y);
}

}  // namespace qsr::k
