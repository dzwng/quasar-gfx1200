// Phase-4 draft-model kernels: DFlash2 block drafter + native MTP helpers (see kdraft.hpp).
#include <hip/hip_runtime.h>

#include <cfloat>
#include <climits>

#include "common.hpp"
#include "kdraft.hpp"
#include "kutil.hpp"

namespace qsr::k {
namespace {
using namespace dev;

__host__ __device__ inline int cdiv(int a, int b) { return (a + b - 1) / b; }

constexpr int kDHd = 128;           // DFlash2 head dim
constexpr float kDTheta = 10000000.0f;

// ------------------------------------------------------------------ RMSNorm rows
__global__ __launch_bounds__(256) void rms_rows_k(const float* __restrict__ x, int ldx, const uint16_t* __restrict__ w,
                                                  float* __restrict__ y, int ldy, int n, int zc, float eps) {
  __shared__ float red[8];
  const int r = blockIdx.x, t = threadIdx.x;
  const float* xr = x + size_t(r) * ldx;
  float p = 0.f;
  for (int i = t; i < n; i += 256) p = fmaf(xr[i], xr[i], p);
  const float ss = block_sum<8>(p, red);
  const float rs = 1.0f / sqrtf(ss / float(n) + eps);
  float* yr = y + size_t(r) * ldy;
  for (int i = t; i < n; i += 256) {
    const float wv = bf2f(w[i]);
    yr[i] = (xr[i] * rs) * (zc ? 1.0f + wv : wv);
  }
}

// ------------------------------------------------------------------ DFlash2 grouped dynamic conv
__global__ __launch_bounds__(256) void df2_conv_k(const float* __restrict__ x, const float* __restrict__ dyn, int lddyn,
                                                  int off, const uint16_t* __restrict__ base,
                                                  const float* __restrict__ resid, float* __restrict__ out) {
  const int i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
  const float x0 = x[size_t(r) * kHidden + i];
  const float x1 = r > 0 ? x[size_t(r - 1) * kHidden + i] : 0.f;
  const int g = i >> 4;
  const float b0 = bf2f(base[i]), b1 = bf2f(base[kHidden + i]);
  const float* d = dyn + size_t(r) * lddyn + off;
  float c = 0.f;
  c = c + b0 * x0;
  c = c + d[g] * x0;
  c = c + b1 * x1;
  c = c + d[128 + g] * x1;
  out[size_t(r) * kHidden + i] = resid ? resid[size_t(r) * kHidden + i] + c : c;
}

// per-head norm + NeoX RoPE over all 128 dims; 128 threads
__device__ __forceinline__ float df2_rope(const float* v, int t, int pos) {
  const int f = t & 63;
  const float inv = float(1.0 / pow(double(kDTheta), double(2 * f) / double(kDHd)));
  const float ang = float(pos) * inv;
  const float c = float(cos(double(ang))), s = float(sin(double(ang)));
  return t < 64 ? v[t] * c - v[t + 64] * s : v[t] * c + v[t - 64] * s;
}
__global__ __launch_bounds__(128) void df2_norm_rope_k(const float* __restrict__ in, int ld_in,
                                                       const uint16_t* __restrict__ w, int pos0, float* __restrict__ out,
                                                       int ld_out) {
  __shared__ float v[kDHd];
  __shared__ float red[4];
  const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  const float x = in[size_t(r) * ld_in + h * kDHd + t];
  const float ss = block_sum<4>(x * x, red);
  v[t] = (x * (1.0f / sqrtf(ss / float(kDHd) + kEps))) * bf2f(w[t]);
  __syncthreads();
  out[size_t(r) * ld_out + h * kDHd + t] = df2_rope(v, t, pos0 + r);
}
__global__ __launch_bounds__(128) void df2_ctx_kv_k(const float* __restrict__ kv, const uint16_t* __restrict__ kn,
                                                    int pos0, uint16_t* __restrict__ rk, uint16_t* __restrict__ rv,
                                                    int ring) {
  __shared__ float v[kDHd];
  __shared__ float red[4];
  const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  const int pos = pos0 + r;
  const float x = kv[size_t(r) * 512 + h * kDHd + t];
  const float ss = block_sum<4>(x * x, red);
  v[t] = (x * (1.0f / sqrtf(ss / float(kDHd) + kEps))) * bf2f(kn[t]);
  __syncthreads();
  const size_t slot = size_t(pos % ring) * 256 + h * kDHd + t;
  rk[slot] = f2bf(df2_rope(v, t, pos));
  rv[slot] = f2bf(kv[size_t(r) * 512 + 256 + h * kDHd + t]);
}

// grid (16 heads, 8 rows), 256 threads. Scores per key by one wave (lane owns 4 dims), softmax in LDS, PV by
// two half-blocks (even / odd keys).
constexpr int kDf2MaxKeys = 2048 + 8;
__global__ __launch_bounds__(256) void df2_attention_k(const float* __restrict__ q, const float* __restrict__ kb,
                                                       int ldk, const float* __restrict__ vb, int ldv,
                                                       const uint16_t* __restrict__ rk,
                                                       const uint16_t* __restrict__ rv, int ring, int s, int win,
                                                       float* __restrict__ out, int causal) {
  __shared__ float sc[kDf2MaxKeys];
  __shared__ float red[8];
  __shared__ float part[kDHd];
  const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x, w = wave_id(), lane = t & 31;
  const int g = h / 8;
  const int pos = s + r;
  const int lo = max(0, pos - win + 1);
  const int nctx = max(0, s - lo);
  const int n = nctx + (causal ? r + 1 : 8);
  const float4 qv = *reinterpret_cast<const float4*>(q + (size_t(r) * 16 + h) * kDHd + 4 * lane);
  const float scale = 0.08838834764831845f;  // 128^-0.5
  for (int i = w; i < n; i += 8) {
    float k0, k1, k2, k3;
    if (i < nctx) {
      const uint2 kk = *reinterpret_cast<const uint2*>(rk + size_t((lo + i) % ring) * 256 + g * kDHd + 4 * lane);
      k0 = bf2f(kk.x); k1 = bf2f_hi(kk.x); k2 = bf2f(kk.y); k3 = bf2f_hi(kk.y);
    } else {
      const float4 kk = *reinterpret_cast<const float4*>(kb + size_t(i - nctx) * ldk + g * kDHd + 4 * lane);
      k0 = kk.x; k1 = kk.y; k2 = kk.z; k3 = kk.w;
    }
    float d = (qv.x * k0 + qv.y * k1) + (qv.z * k2 + qv.w * k3);
    d = wave_sum(d);
    if (lane == 0) sc[i] = d * scale;
  }
  __syncthreads();
  float mx = -FLT_MAX;
  for (int i = t; i < n; i += 256) mx = fmaxf(mx, sc[i]);
  mx = block_max<8>(mx, red);
  float sum = 0.f;
  for (int i = t; i < n; i += 256) {
    const float e = expf(sc[i] - mx);
    sc[i] = e;
    sum += e;
  }
  sum = block_sum<8>(sum, red);  // ends synchronised (sc visible)
  const int d = t & 127, half = t >> 7;
  float acc = 0.f;
  for (int i = half; i < n; i += 2) {
    const float vv = i < nctx ? bf2f(rv[size_t((lo + i) % ring) * 256 + g * kDHd + d])
                              : vb[size_t(i - nctx) * ldv + g * kDHd + d];
    acc = fmaf(sc[i], vv, acc);
  }
  if (half == 1) part[d] = acc;
  __syncthreads();
  if (half == 0) out[size_t(r) * kHidden + h * kDHd + d] = (acc + part[d]) / sum;
}

__global__ void bf16_rows_to_f32_k(const uint16_t* __restrict__ src, float* __restrict__ dst, int n) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n) dst[i] = bf2f(src[i]);
}

// ------------------------------------------------------------------ top-K
constexpr int kTopChunk = 4096;  // elements per pass-1 block (16 per thread)
__device__ __forceinline__ bool better(float v1, int i1, float v2, int i2) {
  return v1 > v2 || (v1 == v2 && i1 < i2);
}
// block argmax over (v, i) pairs of 256 threads; result in all threads
__device__ __forceinline__ void block_best(float& v, int& i, float* sv, int* si) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(v, o, kWarp);
    const int oi = __shfl_xor(i, o, kWarp);
    if (better(ov, oi, v, i)) { v = ov; i = oi; }
  }
  const int w = threadIdx.x / kWarp;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) { sv[w] = v; si[w] = i; }
  __syncthreads();
  v = sv[0];
  i = si[0];
#pragma unroll
  for (int k = 1; k < 8; ++k)
    if (better(sv[k], si[k], v, i)) { v = sv[k]; i = si[k]; }
}
template <int PER>
__device__ void topk_block(const float (&vals)[PER], const int (&ids)[PER], int K, float* ov, int* oi) {
  __shared__ float sv[8];
  __shared__ int si[8];
  unsigned taken = 0;
  for (int k = 0; k < K; ++k) {
    float bv = -INFINITY;
    int bi = INT_MAX;
#pragma unroll
    for (int j = 0; j < PER; ++j)
      if (!(taken >> j & 1u) && better(vals[j], ids[j], bv, bi)) { bv = vals[j]; bi = ids[j]; }
    block_best(bv, bi, sv, si);
#pragma unroll
    for (int j = 0; j < PER; ++j)
      if (ids[j] == bi) taken |= 1u << j;
    if (threadIdx.x == 0) { ov[k] = bv; oi[k] = bi; }
  }
}
__global__ __launch_bounds__(256) void topk_pass1_k(const float* __restrict__ L, int ld, int n, int K,
                                                    float* __restrict__ pv, int* __restrict__ pi, int nb) {
  const int b = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
  float v[16];
  int id[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int i = b * kTopChunk + j * 256 + t;
    id[j] = i < n ? i : INT_MAX;
    v[j] = i < n ? L[size_t(r) * ld + i] : -INFINITY;
  }
  const size_t o = (size_t(r) * nb + b) * kTopKMax;
  topk_block<16>(v, id, K, pv + o, pi + o);
}
__global__ __launch_bounds__(256) void topk_pass2_k(const float* __restrict__ pv, const int* __restrict__ pi, int nb,
                                                    int K, float* __restrict__ vals, int* __restrict__ idx) {
  const int r = blockIdx.x, t = threadIdx.x;
  const int ncand = nb * kTopKMax;
  float v[4];
  int id[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = j * 256 + t;
    const bool ok = c < ncand && (c % kTopKMax) < K;
    v[j] = ok ? pv[size_t(r) * ncand + c] : -INFINITY;
    id[j] = ok ? pi[size_t(r) * ncand + c] : INT_MAX;
  }
  topk_block<4>(v, id, K, vals + size_t(r) * kTopKMax, idx + size_t(r) * kTopKMax);
}

// ------------------------------------------------------------------ DFlash2 selector walk (one block)
__global__ __launch_bounds__(256) void df2_select_k(const float* __restrict__ hp, const float* __restrict__ vals,
                                                    const int* __restrict__ idx, const uint16_t* __restrict__ A,
                                                    const uint16_t* __restrict__ B, int anchor, int k,
                                                    int* __restrict__ out) {
  __shared__ float sc[16];
  __shared__ int pred_s;
  const int t = threadIdx.x, c = t >> 4, sub = t & 15;
  if (t == 0) pred_s = anchor;
  __syncthreads();
  for (int i = 0; i < k; ++i) {
    const int pred = pred_s;
    const int cand = idx[i * kTopKMax + c];
    const uint16_t* a = A + size_t(pred) * 256 + sub * 16;
    const uint16_t* b = B + size_t(cand) * 256 + sub * 16;
    const float* h = hp + size_t(i) * 256 + sub * 16;
    float acc = 0.f;
#pragma unroll
    for (int d = 0; d < 16; ++d) acc = fmaf(bf2f(b[d]), bf2f(a[d]) * h[d], acc);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 16);
    if (sub == 0) sc[c] = vals[i * kTopKMax + c] + acc;
    __syncthreads();
    if (t == 0) {
      int j = 0;
      for (int c2 = 1; c2 < 16; ++c2)
        if (sc[c2] > sc[j]) j = c2;
      pred_s = idx[i * kTopKMax + j];
      out[i] = pred_s;
    }
    __syncthreads();
  }
}

// ------------------------------------------------------------------ MTP helpers
__global__ void add_bcast_k(const float* __restrict__ h, const float* __restrict__ e, float* __restrict__ R) {
  const int i = blockIdx.x * 256 + threadIdx.x, s = blockIdx.y, m = blockIdx.z;
  const size_t o = size_t(m) * kWidth + size_t(s) * kHidden + i;
  R[o] = h[o] + e[size_t(m) * kHidden + i];
}
// grid (512/8, 8 slots, M): wave -> output row r (gate row r and up row 512 + r)
__global__ __launch_bounds__(256) void bf16_moe_gateup_k(const int* __restrict__ sid, const uint16_t* __restrict__ W,
                                                         const float* __restrict__ X, float* __restrict__ H) {
  const int w = wave_id(), lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + w, slot = blockIdx.y, m = blockIdx.z;
  const int e = sid[m * kTopK + slot];
  const uint4* gw = reinterpret_cast<const uint4*>(W + (size_t(e) * 1024 + r) * kHidden) + lane;
  const uint4* uw = reinterpret_cast<const uint4*>(W + (size_t(e) * 1024 + 512 + r) * kHidden) + lane;
  const float* x = X + size_t(m) * kHidden + lane * 8;
  float ag[4] = {0.f, 0.f, 0.f, 0.f}, au[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int it = 0; it < kHidden / 256; ++it) {
    const float4* xp = reinterpret_cast<const float4*>(x + it * 256);
    const float4 x0 = xp[0], x1 = xp[1];
    fma8_bf16(gw[it * 32], x0, x1, ag);
    fma8_bf16(uw[it * 32], x0, x1, au);
  }
  float tt[2] = {sum4(ag), sum4(au)};
  wave_sum_n<2>(tt);
  if (lane == 0) H[(size_t(m) * kTopK + slot) * 512 + r] = siluf_(tt[0]) * tt[1];
}
// grid (2048/8, 8 slots, M): wave -> output j
__global__ __launch_bounds__(256) void bf16_moe_down_k(const int* __restrict__ sid, const uint16_t* __restrict__ W,
                                                       const float* __restrict__ H, float* __restrict__ Y) {
  const int w = wave_id(), lane = threadIdx.x & 31;
  const int j = blockIdx.x * 8 + w, slot = blockIdx.y, m = blockIdx.z;
  const int e = sid[m * kTopK + slot];
  const uint4* dw = reinterpret_cast<const uint4*>(W + (size_t(e) * kHidden + j) * 512) + lane;
  const float* h = H + (size_t(m) * kTopK + slot) * 512 + lane * 8;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const float4* hp = reinterpret_cast<const float4*>(h + it * 256);
    fma8_bf16(dw[it * 32], hp[0], hp[1], acc);
  }
  const float v = wave_sum(sum4(acc));
  if (lane == 0) Y[(size_t(m) * kTopK + slot) * kHidden + j] = v;
}

}  // namespace

// ================================================================== launchers
void rms_rows(const float* x, int ldx, const bf16* w, float* y, int ldy, int n, int rows, bool zc, float eps,
              hipStream_t s) {
  if (rows > 0) rms_rows_k<<<rows, 256, 0, s>>>(x, ldx, w, y, ldy, n, zc ? 1 : 0, eps);
}
void df2_conv(const float* x, const float* dyn, int lddyn, int dyn_off, const bf16* base, const float* resid,
              float* out, int rows, hipStream_t s) {
  if (rows > 0) df2_conv_k<<<dim3(kHidden / 256, rows), 256, 0, s>>>(x, dyn, lddyn, dyn_off, base, resid, out);
}
void df2_norm_rope(const float* in, int ld_in, const bf16* w, int heads, int pos0, float* out, int ld_out, int rows,
                   hipStream_t s) {
  if (rows > 0) df2_norm_rope_k<<<dim3(heads, rows), kDHd, 0, s>>>(in, ld_in, w, pos0, out, ld_out);
}
void df2_ctx_kv(const float* kv, const bf16* knorm, int pos0, int n, bf16* ring_k, bf16* ring_v, int ring,
                hipStream_t s) {
  if (n > 0) df2_ctx_kv_k<<<dim3(2, n), kDHd, 0, s>>>(kv, knorm, pos0, ring_k, ring_v, ring);
}
void df2_attention(const float* q, const float* kb, int ldk, const float* vb, int ldv, const bf16* ring_k,
                   const bf16* ring_v, int ring, int s, int win, float* out, hipStream_t st, bool causal) {
  if (win > 2048) fail("df2_attention: window > 2048");
  df2_attention_k<<<dim3(16, 8), 256, 0, st>>>(q, kb, ldk, vb, ldv, ring_k, ring_v, ring, s, win, out, causal ? 1 : 0);
}
void bf16_rows_to_f32(const bf16* src, float* dst, int n, hipStream_t s) {
  if (n > 0) bf16_rows_to_f32_k<<<cdiv(n, 256), 256, 0, s>>>(src, dst, n);
}
size_t topk_scratch_bytes(int rows, int n) {
  return size_t(rows) * size_t(cdiv(n, kTopChunk)) * kTopKMax * 8;
}
void topk_rows(const float* logits, int ld, int n, int rows, int K, void* scratch, float* vals, int* idx,
               hipStream_t s) {
  if (rows <= 0) return;
  if (K < 1 || K > kTopKMax) fail("topk_rows: K must be in [1, 16]");
  const int nb = cdiv(n, kTopChunk);
  if (nb * kTopKMax > 1024) fail("topk_rows: n too large");
  float* pv = static_cast<float*>(scratch);
  int* pi = reinterpret_cast<int*>(pv + size_t(rows) * nb * kTopKMax);
  topk_pass1_k<<<dim3(nb, rows), 256, 0, s>>>(logits, ld, n, K, pv, pi, nb);
  topk_pass2_k<<<rows, 256, 0, s>>>(pv, pi, nb, K, vals, idx);
}
void df2_select(const float* hp, const float* vals, const int* idx, const bf16* A, const bf16* B, int anchor, int k,
                int* out, hipStream_t s) {
  if (k > 0) df2_select_k<<<1, 256, 0, s>>>(hp, vals, idx, A, B, anchor, k, out);
}
void add_bcast_streams(const float* h, const float* e, float* R, int M, hipStream_t s) {
  if (M > 0) add_bcast_k<<<dim3(kHidden / 256, kHc, M), 256, 0, s>>>(h, e, R);
}
void bf16_moe_gateup(const int* sid, const bf16* Wgu, const float* X, float* H, int M, hipStream_t s) {
  if (M > 0) bf16_moe_gateup_k<<<dim3(512 / 8, kTopK, M), 256, 0, s>>>(sid, Wgu, X, H);
}
void bf16_moe_down(const int* sid, const bf16* Wd, const float* H, float* Y, int M, hipStream_t s) {
  if (M > 0) bf16_moe_down_k<<<dim3(kHidden / 8, kTopK, M), 256, 0, s>>>(sid, Wd, H, Y);
}

}  // namespace qsr::k
