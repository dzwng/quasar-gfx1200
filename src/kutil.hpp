// Device-side helpers shared by the kernel translation units (exact decoders, fixed-order reductions).
// Included only from .hip files. Numerics contract (see kernels.hpp):
//   * every reduction has ONE fixed order that depends only on the reduced index, never on how many rows
//     (tokens) a launch processes -> multi-row launches are bit-identical to single-row launches;
//   * translation units are compiled with -ffp-contract=off: a*b+c is two roundings unless fmaf() is written.
#pragma once
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace qsr::k::dev {

constexpr int kWarp = 32;

__device__ __forceinline__ float bf2f(uint32_t v) { return __uint_as_float((v & 0xffffu) << 16); }  // low 16 bits
__device__ __forceinline__ float bf2f_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ uint16_t f2bf(float f) {  // round-to-nearest-even (torch .to(bfloat16))
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40);  // NaN stays NaN
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}
__device__ __forceinline__ float bfround(float f) { return bf2f(f2bf(f)); }

__device__ __forceinline__ float e4m3(uint32_t v) {  // OCP float8_e4m3fn, exact
  const uint32_t s = (v >> 7) & 1u, e = (v >> 3) & 15u, m = v & 7u;
  float r;
  if (e == 0) r = float(m) * 0.001953125f;  // m * 2^-9
  else if (e == 15 && m == 7) r = __uint_as_float(0x7fc00000u);
  else r = __uint_as_float(((e + 120u) << 23) | (m << 20));
  return s ? -r : r;
}
// E2M1 nibble -> fp32 {0,.5,1,1.5,2,3,4,6} with sign bit 3. Exact, branch-free.
__device__ __forceinline__ float e2m1(uint32_t n) {
  const uint32_t i = n & 7u;
  const float v = (i < 2u) ? 0.5f * float(i) : __uint_as_float((((i >> 1) + 126u) << 23) | ((i & 1u) << 22));
  return (n & 8u) ? -v : v;
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }

// ---- wave32 reductions on VALU (permlanex16 + DPP row_xmask): butterfly order 16, 8, 4, 2, 1.
// Every lane ends with the full 32-lane result. Port of inkling kernel_util.hpp (verified on gfx1200).
__device__ __forceinline__ float lane_xor16(float v) {
  const unsigned u = __float_as_uint(v);
  return __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xFEDCBA98u, false, false));
}
#define QSR_DPP_XMASK(v, m) \
  __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(v), __float_as_uint(v), 0x160 | (m), 0xF, 0xF, false))
__device__ __forceinline__ float wave_sum(float v) {
  v += lane_xor16(v);
  v += QSR_DPP_XMASK(v, 8);
  v += QSR_DPP_XMASK(v, 4);
  v += QSR_DPP_XMASK(v, 2);
  v += QSR_DPP_XMASK(v, 1);
  return v;
}
__device__ __forceinline__ float wave_max(float v) {
  v = fmaxf(v, lane_xor16(v));
  v = fmaxf(v, QSR_DPP_XMASK(v, 8));
  v = fmaxf(v, QSR_DPP_XMASK(v, 4));
  v = fmaxf(v, QSR_DPP_XMASK(v, 2));
  v = fmaxf(v, QSR_DPP_XMASK(v, 1));
  return v;
}
// N independent wave sums interleaved stage by stage (same per-value order as wave_sum).
template <int N>
__device__ __forceinline__ void wave_sum_n(float (&v)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] += lane_xor16(v[i]);
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] += QSR_DPP_XMASK(v[i], 8);
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] += QSR_DPP_XMASK(v[i], 4);
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] += QSR_DPP_XMASK(v[i], 2);
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] += QSR_DPP_XMASK(v[i], 1);
}

__device__ __forceinline__ int wave_id() { return __builtin_amdgcn_readfirstlane(int(threadIdx.x) / kWarp); }

// Block sum over NW waves: wave tree, then the NW wave totals pairwise (fixed tree). All threads get the
// result. `red` must hold >= NW floats in LDS. Ends synchronised.
template <int NW>
__device__ __forceinline__ float block_sum(float v, float* red) {
  v = wave_sum(v);
  const int w = threadIdx.x / kWarp, l = threadIdx.x % kWarp;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float t[NW];
#pragma unroll
  for (int i = 0; i < NW; ++i) t[i] = red[i];
#pragma unroll
  for (int s = 1; s < NW; s *= 2)
#pragma unroll
    for (int i = 0; i + s < NW; i += 2 * s) t[i] = t[i] + t[i + s];
  __syncthreads();
  return t[0];
}
template <int NW>
__device__ __forceinline__ float block_max(float v, float* red) {
  v = wave_max(v);
  const int w = threadIdx.x / kWarp, l = threadIdx.x % kWarp;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = red[0];
#pragma unroll
  for (int i = 1; i < NW; ++i) t = fmaxf(t, red[i]);
  __syncthreads();
  return t;
}

// 8 bf16 (one dwordx4) times 8 fp32 into 4 FMA chains: chain j gets elements j and j + 4.
__device__ __forceinline__ void fma8_bf16(uint4 w, float4 x0, float4 x1, float (&acc)[4]) {
  acc[0] = fmaf(bf2f(w.x), x0.x, acc[0]);
  acc[1] = fmaf(bf2f_hi(w.x), x0.y, acc[1]);
  acc[2] = fmaf(bf2f(w.y), x0.z, acc[2]);
  acc[3] = fmaf(bf2f_hi(w.y), x0.w, acc[3]);
  acc[0] = fmaf(bf2f(w.z), x1.x, acc[0]);
  acc[1] = fmaf(bf2f_hi(w.z), x1.y, acc[1]);
  acc[2] = fmaf(bf2f(w.w), x1.z, acc[2]);
  acc[3] = fmaf(bf2f_hi(w.w), x1.w, acc[3]);
}
__device__ __forceinline__ float sum4(const float (&a)[4]) { return (a[0] + a[1]) + (a[2] + a[3]); }
__device__ __forceinline__ float sum8(const float (&p)[8]) {
  return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}

// RoPE (rotate_half on the first 64 dims). cos/sin computed in double from the FP32 angle pos * inv_freq
// (the FP32 product is what torch forms; the transcendental is evaluated to < 1 ulp then rounded).
__device__ __forceinline__ void rope_cs(int pos, float inv, float& c, float& s) {
  const float f = float(pos) * inv;
  c = float(cos(double(f)));
  s = float(sin(double(f)));
}

}  // namespace qsr::k::dev
