// Phase-1 baseline kernels for gfx1200 (wave32). See kernels.hpp for the contract.
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>

#include "common.hpp"
#include "kernels.hpp"

namespace qsr::k {
namespace {

constexpr int kWarp = 32;

__device__ __forceinline__ float bf2f(uint32_t v) { return __uint_as_float(v << 16); }  // low 16 bits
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
__constant__ float kE2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = kWarp / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, kWarp);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = kWarp / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, kWarp));
  return v;
}
// block-wide tree sum / max (blockDim.x multiple of 32, <= 1024); result broadcast to all threads
__device__ float block_sum(float v) {
  __shared__ float sh[32];
  v = warp_sum(v);
  const int w = threadIdx.x / kWarp, l = threadIdx.x % kWarp, nw = blockDim.x / kWarp;
  __syncthreads();
  if (l == 0) sh[w] = v;
  __syncthreads();
  v = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.f;
  if (w == 0) v = warp_sum(v);
  if (threadIdx.x == 0) sh[0] = v;
  __syncthreads();
  v = sh[0];
  __syncthreads();
  return v;
}
__device__ float block_max(float v) {
  __shared__ float sh[32];
  v = warp_max(v);
  const int w = threadIdx.x / kWarp, l = threadIdx.x % kWarp, nw = blockDim.x / kWarp;
  __syncthreads();
  if (l == 0) sh[w] = v;
  __syncthreads();
  v = (threadIdx.x < nw) ? sh[threadIdx.x] : -FLT_MAX;
  if (w == 0) v = warp_max(v);
  if (threadIdx.x == 0) sh[0] = v;
  __syncthreads();
  v = sh[0];
  __syncthreads();
  return v;
}
// sum_i a[i]*b[i] for n multiple of 8 by one thread: 8 interleaved partials, pairwise-combined
__device__ __forceinline__ float dot_serial(const float* a, const float* b, int n) {
  float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int i = 0; i < n; i += 8) {
#pragma unroll
    for (int j = 0; j < 8; ++j) p[j] += a[i + j] * b[i + j];
  }
  return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}

// ------------------------------------------------------------------ generic
__global__ void embed_repeat_k(const uint16_t* __restrict__ row, float* __restrict__ x) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kHidden) return;
  const float v = bf2f(row[i]);
#pragma unroll
  for (int s = 0; s < kHc; ++s) x[s * kHidden + i] = v;
}

// one wave per output row; lane handles 8 consecutive weights per step (pairwise inside the chunk),
// per-lane running sum over chunks, then a wave tree. K % 256 == 0.
__global__ __launch_bounds__(256) void gemv_bf16_k(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                                   float* __restrict__ y, int N, int K) {
  const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
  const int n = blockIdx.x * 8 + warp;
  if (n >= N) return;
  const uint16_t* wr = W + size_t(n) * K;
  float acc = 0.f;
  for (int k = lane * 8; k < K; k += kWarp * 8) {
    const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
    const float4 xa = *reinterpret_cast<const float4*>(x + k);
    const float4 xb = *reinterpret_cast<const float4*>(x + k + 4);
    const float p0 = bf2f(wv.x) * xa.x + bf2f_hi(wv.x) * xa.y;
    const float p1 = bf2f(wv.y) * xa.z + bf2f_hi(wv.y) * xa.w;
    const float p2 = bf2f(wv.z) * xb.x + bf2f_hi(wv.z) * xb.y;
    const float p3 = bf2f(wv.w) * xb.z + bf2f_hi(wv.w) * xb.w;
    acc += (p0 + p1) + (p2 + p3);
  }
  acc = warp_sum(acc);
  if (lane == 0) y[n] = acc;
}

__global__ __launch_bounds__(256) void rmsnorm_k(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                 float* __restrict__ y, int D, int zero_centred) {
  const float* xg = x + size_t(blockIdx.x) * D;
  float* yg = y + size_t(blockIdx.x) * D;
  const uint16_t* wg = w + size_t(blockIdx.x) * D;
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xg[i] * xg[i];
  ss = block_sum(ss);
  const float r = 1.0f / sqrtf(ss / float(D) + kEps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float sc = zero_centred ? 1.0f + bf2f(wg[i]) : bf2f(wg[i]);
    yg[i] = (xg[i] * r) * sc;
  }
}

__global__ void silu_div_k(float* x, int n, float div) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = siluf_(x[i] / div);
}
__global__ void sigmoid_k(float* x, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = sigmoidf_(x[i]);
}
__global__ void hc_mix_k(const float* __restrict__ m, const float* __restrict__ nr, float* __restrict__ mixed) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kHidden) return;
  float s = m[i] * nr[i];
#pragma unroll
  for (int st = 1; st < kHc; ++st) s += m[st * kHidden + i] * nr[st * kHidden + i];
  mixed[i] = s / float(kHc);
}
__global__ void hc_inject_k(float* inj) {
  const int i = threadIdx.x;
  if (i < kHc) inj[i] = 2.0f * sigmoidf_(inj[i] / float(kHc));
}
__global__ void hc_add_k(float* __restrict__ x, const float* __restrict__ out, const float* __restrict__ inj) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kHidden) return;
  const float o = out[i];
#pragma unroll
  for (int s = 0; s < kHc; ++s) x[s * kHidden + i] = x[s * kHidden + i] + o * inj[s];
}
__global__ void add_k(float* x, const float* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = x[i] + y[i];
}

// ------------------------------------------------------------------ GDN
// causal depthwise conv k=4 over [state(3), x] + silu; state shifts. w: (8192, 1, 4) BF16.
__global__ void gdn_conv_k(const float* __restrict__ in, float* __restrict__ st, const uint16_t* __restrict__ w,
                           float* __restrict__ out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= kGdnQkv) return;
  const float s0 = st[c * 3 + 0], s1 = st[c * 3 + 1], s2 = st[c * 3 + 2], xc = in[c];
  const float acc = ((bf2f(w[c * 4 + 0]) * s0 + bf2f(w[c * 4 + 1]) * s1) + bf2f(w[c * 4 + 2]) * s2) +
                    bf2f(w[c * 4 + 3]) * xc;
  out[c] = siluf_(acc);
  st[c * 3 + 0] = s1;
  st[c * 3 + 1] = s2;
  st[c * 3 + 2] = xc;
}
// blocks 0..15: l2norm of q head b and k head b (+ q / sqrt(128)); block 16: beta, g for 32 v heads
__global__ __launch_bounds__(128) void gdn_prep_k(float* __restrict__ qkv, const float* __restrict__ a,
                                                  const float* __restrict__ b, const uint16_t* __restrict__ A_log,
                                                  const uint16_t* __restrict__ dt_bias, float* __restrict__ g,
                                                  float* __restrict__ beta) {
  const int t = threadIdx.x;
  if (blockIdx.x == kGdnKH) {
    if (t < kGdnVH) {
      beta[t] = sigmoidf_(b[t]);
      const float xa = a[t] + bf2f(dt_bias[t]);
      const float sp = xa > 20.f ? xa : log1pf(expf(xa));  // F.softplus(beta=1, threshold=20)
      g[t] = -expf(bf2f(A_log[t])) * sp;
    }
    return;
  }
  float* q = qkv + blockIdx.x * kGdnDK;
  float* k = qkv + kGdnKH * kGdnDK + blockIdx.x * kGdnDK;
  const float qv = q[t], kv = k[t];
  const float qs = block_sum(qv * qv);
  const float ks = block_sum(kv * kv);
  q[t] = (qv * (1.0f / sqrtf(qs + 1e-6f))) / 11.313708498984761f;  // l2norm, then / sqrt(128)
  k[t] = kv * (1.0f / sqrtf(ks + 1e-6f));
}
// block per value head h (32), thread j = value dim; S[h][i][j] (i = key dim) kept in registers.
__global__ __launch_bounds__(128) void gdn_recurrent_k(float* __restrict__ S, const float* __restrict__ qkv,
                                                       const float* __restrict__ g, const float* __restrict__ beta,
                                                       float* __restrict__ out) {
  const int h = blockIdx.x, j = threadIdx.x, kh = h / (kGdnVH / kGdnKH);
  __shared__ float qs[kGdnDK], ks[kGdnDK];
  qs[j] = qkv[kh * kGdnDK + j];
  ks[j] = qkv[kGdnKH * kGdnDK + kh * kGdnDK + j];
  __syncthreads();
  const float v = qkv[2 * kGdnKH * kGdnDK + h * kGdnDV + j];
  float* Sh = S + size_t(h) * kGdnDK * kGdnDV;
  const float decay = expf(g[h]);
  float s[kGdnDK];
  float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < kGdnDK; ++i) {
    s[i] = Sh[i * kGdnDV + j] * decay;
    p[i & 7] += s[i] * ks[i];
  }
  const float kv_mem = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
  const float delta = (v - kv_mem) * beta[h];
#pragma unroll
  for (int i = 0; i < 8; ++i) p[i] = 0.f;
#pragma unroll
  for (int i = 0; i < kGdnDK; ++i) {
    s[i] = s[i] + ks[i] * delta;
    p[i & 7] += s[i] * qs[i];
    Sh[i * kGdnDV + j] = s[i];
  }
  out[h * kGdnDV + j] = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
}
// Qwen4ExpTextRMSNormGated: weight used directly (stored ~1.0, not zero-centred), sigmoid gate
__global__ __launch_bounds__(128) void gdn_gated_norm_k(const float* __restrict__ core, const float* __restrict__ z,
                                                        const uint16_t* __restrict__ w, float* __restrict__ out) {
  const int h = blockIdx.x, j = threadIdx.x, i = h * kGdnDV + j;
  const float x = core[i];
  const float ss = block_sum(x * x);
  const float r = 1.0f / sqrtf(ss / float(kGdnDV) + kEps);
  out[i] = (bf2f(w[j]) * (x * r)) * sigmoidf_(z[i]);
}

// ------------------------------------------------------------------ RoPE helper (first 64 dims, rotate_half)
// v: shared array holding the normalised head vector; returns rotated value of dim d
__device__ __forceinline__ float rope_at(const float* v, int d, const float* cosr, const float* sinr) {
  if (d >= kRot) return v[d];
  const int f = d % (kRot / 2);
  const float c = cosr[f], sn = sinr[f];
  return d < kRot / 2 ? v[d] * c + (-v[d + kRot / 2]) * sn : v[d] * c + v[d - kRot / 2] * sn;
}

// ------------------------------------------------------------------ QSA indexer
// blocks 0..3: query heads (q_layernorm + RoPE at pos); block 4: raw key -> BF16 store, block key when complete
__global__ __launch_bounds__(128) void idx_prep_k(const float* __restrict__ qk, const uint16_t* __restrict__ qln,
                                                  const uint16_t* __restrict__ kln, const float* __restrict__ cos_t,
                                                  const float* __restrict__ sin_t, int pos, float* __restrict__ iq,
                                                  uint16_t* __restrict__ rawk, uint16_t* __restrict__ bk) {
  __shared__ float v[kIdxD];
  const int d = threadIdx.x;
  if (blockIdx.x < kIdxH) {
    const float x = qk[blockIdx.x * kIdxD + d];
    const float ss = block_sum(x * x);
    v[d] = (x * (1.0f / sqrtf(ss / float(kIdxD) + kEps))) * (1.0f + bf2f(qln[d]));
    __syncthreads();
    iq[blockIdx.x * kIdxD + d] = rope_at(v, d, cos_t + size_t(pos) * 32, sin_t + size_t(pos) * 32);
    return;
  }
  const uint16_t kb = f2bf(qk[kIdxH * kIdxD + d]);
  rawk[size_t(pos) * kIdxD + d] = kb;
  if ((pos + 1) % kIdxBlk != 0) return;
  const int p0 = pos - (kIdxBlk - 1);
  float sum = 0.f;
  for (int t = 0; t < kIdxBlk - 1; ++t) sum += bf2f(rawk[size_t(p0 + t) * kIdxD + d]);
  sum += bf2f(kb);
  const float pooled = bfround(sum / float(kIdxBlk));  // mean in FP32 -> BF16 (raw key dtype)
  const float ss = block_sum(pooled * pooled);
  v[d] = (pooled * (1.0f / sqrtf(ss / float(kIdxD) + kEps))) * (1.0f + bf2f(kln[d]));
  __syncthreads();
  bk[size_t(pos / kIdxBlk) * kIdxD + d] = f2bf(rope_at(v, d, cos_t + size_t(p0) * 32, sin_t + size_t(p0) * 32));
}

// one block of 1024 threads: scores for the nb complete blocks, exact top-512 (higher score first, ties ->
// lower block index), token list = selected blocks ascending (4 tokens each) + always-attended tail.
__global__ __launch_bounds__(1024) void idx_select_k(const float* __restrict__ iq, const uint16_t* __restrict__ bk,
                                                     int pos, float* __restrict__ scores, int* __restrict__ tok,
                                                     int* __restrict__ n_tok) {
  const int nb = (pos + 1) / kIdxBlk;
  if (nb <= kIdxTopBlocks) {  // every complete block selected: dense causal attention
    for (int t = threadIdx.x; t <= pos; t += blockDim.x) tok[t] = t;
    if (threadIdx.x == 0) *n_tok = pos + 1;
    return;
  }
  for (int b = threadIdx.x; b < nb; b += blockDim.x) {
    float kf[kIdxD];
    for (int d = 0; d < kIdxD; ++d) kf[d] = bf2f(bk[size_t(b) * kIdxD + d]);
    float sc = 0.f;
    for (int h = 0; h < kIdxH; ++h) sc += fmaxf(dot_serial(iq + h * kIdxD, kf, kIdxD), 0.f);
    scores[b] = sc / 11.313708498984761f;
  }
  __syncthreads();
  for (int b = threadIdx.x; b < nb; b += blockDim.x) {  // rank = #blocks strictly ahead of b
    const float sb = scores[b];
    int rank = 0;
    for (int o = 0; o < nb; ++o) {
      const float so = scores[o];
      rank += (so > sb) || (so == sb && o < b);
    }
    scores[nb + b] = rank < kIdxTopBlocks ? 1.f : 0.f;  // flag
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int n = 0;
    for (int b = 0; b < nb; ++b)
      if (scores[nb + b] != 0.f)
        for (int t = 0; t < kIdxBlk; ++t) tok[n++] = b * kIdxBlk + t;
    for (int t = nb * kIdxBlk; t <= pos; ++t) tok[n++] = t;
    *n_tok = n;
  }
}

// ------------------------------------------------------------------ QSA attention
// block per q head: q = q_norm(query) + RoPE; gate copied out
__global__ __launch_bounds__(256) void qsa_q_prep_k(const float* __restrict__ qg, const uint16_t* __restrict__ qn,
                                                    const float* __restrict__ cos_t, const float* __restrict__ sin_t,
                                                    int pos, float* __restrict__ q, float* __restrict__ gate) {
  __shared__ float v[kHd];
  const int h = blockIdx.x, d = threadIdx.x;
  const float x = qg[h * 2 * kHd + d];
  gate[h * kHd + d] = qg[h * 2 * kHd + kHd + d];
  const float ss = block_sum(x * x);
  v[d] = (x * (1.0f / sqrtf(ss / float(kHd) + kEps))) * (1.0f + bf2f(qn[d]));
  __syncthreads();
  q[h * kHd + d] = rope_at(v, d, cos_t + size_t(pos) * 32, sin_t + size_t(pos) * 32);
}
// block per kv head: K = k_norm + RoPE -> BF16 cache, V -> BF16 cache. Cache layout [pos][2][256].
__global__ __launch_bounds__(256) void qsa_kv_prep_k(const float* __restrict__ kr, const float* __restrict__ vr,
                                                     const uint16_t* __restrict__ kn, const float* __restrict__ cos_t,
                                                     const float* __restrict__ sin_t, int pos,
                                                     uint16_t* __restrict__ Kc, uint16_t* __restrict__ Vc) {
  __shared__ float v[kHd];
  const int h = blockIdx.x, d = threadIdx.x;
  const float x = kr[h * kHd + d];
  const float ss = block_sum(x * x);
  v[d] = (x * (1.0f / sqrtf(ss / float(kHd) + kEps))) * (1.0f + bf2f(kn[d]));
  __syncthreads();
  const size_t o = (size_t(pos) * kKvH + h) * kHd + d;
  Kc[o] = f2bf(rope_at(v, d, cos_t + size_t(pos) * 32, sin_t + size_t(pos) * 32));
  Vc[o] = f2bf(vr[h * kHd + d]);
}
// block per q head; scores in dynamic shared memory; out = (softmax(q.K * 256^-0.5) V) * sigmoid(gate)
__global__ __launch_bounds__(256) void qsa_attn_k(const float* __restrict__ q, const uint16_t* __restrict__ Kc,
                                                  const uint16_t* __restrict__ Vc, const int* __restrict__ tok,
                                                  const int* __restrict__ n_tok_p, const float* __restrict__ gate,
                                                  float* __restrict__ out) {
  extern __shared__ float sc[];
  __shared__ float qs[kHd];
  const int h = blockIdx.x, kvh = h / (kQH / kKvH), n = *n_tok_p;
  qs[threadIdx.x] = q[h * kHd + threadIdx.x];
  __syncthreads();
  float mx = -FLT_MAX;
  for (int t = threadIdx.x; t < n; t += blockDim.x) {
    const uint16_t* kr = Kc + (size_t(tok[t]) * kKvH + kvh) * kHd;
    float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int d = 0; d < kHd; d += 8) {
      const uint4 kv = *reinterpret_cast<const uint4*>(kr + d);
      p[0] += bf2f(kv.x) * qs[d + 0];
      p[1] += bf2f_hi(kv.x) * qs[d + 1];
      p[2] += bf2f(kv.y) * qs[d + 2];
      p[3] += bf2f_hi(kv.y) * qs[d + 3];
      p[4] += bf2f(kv.z) * qs[d + 4];
      p[5] += bf2f_hi(kv.z) * qs[d + 5];
      p[6] += bf2f(kv.w) * qs[d + 6];
      p[7] += bf2f_hi(kv.w) * qs[d + 7];
    }
    const float s = (((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]))) * 0.0625f;
    sc[t] = s;
    mx = fmaxf(mx, s);
  }
  mx = block_max(mx);
  float sum = 0.f;
  for (int t = threadIdx.x; t < n; t += blockDim.x) {
    const float e = expf(sc[t] - mx);
    sc[t] = e;
    sum += e;
  }
  sum = block_sum(sum);
  for (int t = threadIdx.x; t < n; t += blockDim.x) sc[t] = sc[t] / sum;
  __syncthreads();
  const int d = threadIdx.x;
  float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int t = 0; t < n; ++t) p[t & 7] += sc[t] * bf2f(Vc[(size_t(tok[t]) * kKvH + kvh) * kHd + d]);
  const float o = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
  out[h * kHd + d] = o * sigmoidf_(gate[h * kHd + d]);
}

// ------------------------------------------------------------------ MoE
__global__ __launch_bounds__(256) void router_topk_k(const float* __restrict__ logits, int* __restrict__ ids,
                                                     float* __restrict__ w) {
  __shared__ float pr[kExperts];
  __shared__ int taken[kExperts];
  __shared__ float topv[kTopK];
  __shared__ int topi[kTopK];
  __shared__ float bv[kWarp];
  __shared__ int bi[kWarp];
  const int e = threadIdx.x;
  const float l = logits[e];
  const float mx = block_max(l);
  const float ex = expf(l - mx);
  const float s = block_sum(ex);
  pr[e] = ex / s;
  taken[e] = 0;
  __syncthreads();
  for (int r = 0; r < kTopK; ++r) {
    float v = taken[e] ? -1.f : pr[e];
    int idx = e;
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) {  // argmax, ties -> lower index
      const float ov = __shfl_xor(v, o, kWarp);
      const int oi = __shfl_xor(idx, o, kWarp);
      if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if (e % kWarp == 0) { bv[e / kWarp] = v; bi[e / kWarp] = idx; }
    __syncthreads();
    if (e == 0) {
      float best = bv[0];
      int besti = bi[0];
      for (int w2 = 1; w2 < kExperts / kWarp; ++w2)
        if (bv[w2] > best || (bv[w2] == best && bi[w2] < besti)) { best = bv[w2]; besti = bi[w2]; }
      topv[r] = best;
      topi[r] = besti;
      taken[besti] = 1;
    }
    __syncthreads();
  }
  if (e == 0) {
    float t = 0.f;
    for (int r = 0; r < kTopK; ++r) t += topv[r];
    for (int r = 0; r < kTopK; ++r) { ids[r] = topi[r]; w[r] = topv[r] / t; }
  }
}

// one wave per output row: sum over K of ((e2m1 * e4m3) * s2) * x. Lane takes 8-weight chunks (4 bytes).
__device__ __forceinline__ float nvfp4_row(const uint8_t* __restrict__ wr, const uint8_t* __restrict__ sr, float s2,
                                           const float* __restrict__ x, int K, int lane) {
  float acc = 0.f;
  for (int c = lane; c < K / 8; c += kWarp) {
    const uint32_t v = *reinterpret_cast<const uint32_t*>(wr + size_t(c) * 4);
    const float sc = e4m3(sr[c >> 1]);
    const float* xp = x + c * 8;
    float p[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = ((kE2M1[(v >> (4 * i)) & 15u] * sc) * s2) * xp[i];  // low nibble = even
    acc += ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
  }
  return warp_sum(acc);
}
// grid (kInter/8, 8 experts): h[e][r] = silu(gate_r . x) * (up_r . x)
__global__ __launch_bounds__(256) void moe_gateup_k(MoeArgs a, const float* __restrict__ x, float* __restrict__ h) {
  const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
  const int r = blockIdx.x * 8 + warp, e = blockIdx.y;
  const uint8_t* rec = a.rec[e];
  const float* s2 = reinterpret_cast<const float*>(rec + 16);
  const size_t kWB = size_t(kInter) * kHidden / 2, kSB = size_t(kInter) * kHidden / 16;
  const uint8_t* gw = rec + 256;
  const uint8_t* uw = gw + kWB;
  const uint8_t* gs = rec + 256 + 3 * kWB;
  const uint8_t* us = gs + kSB;
  const float g = nvfp4_row(gw + size_t(r) * (kHidden / 2), gs + size_t(r) * (kHidden / 16), s2[0], x, kHidden, lane);
  const float u = nvfp4_row(uw + size_t(r) * (kHidden / 2), us + size_t(r) * (kHidden / 16), s2[1], x, kHidden, lane);
  if (lane == 0) h[e * kInter + r] = siluf_(g) * u;
}
// grid (kHidden/8, 8 experts): y[e][r] = down_r . h[e]
__global__ __launch_bounds__(256) void moe_down_k(MoeArgs a, const float* __restrict__ h, float* __restrict__ y) {
  const int warp = threadIdx.x / kWarp, lane = threadIdx.x % kWarp;
  const int r = blockIdx.x * 8 + warp, e = blockIdx.y;
  const uint8_t* rec = a.rec[e];
  const float* s2 = reinterpret_cast<const float*>(rec + 16);
  const size_t kWB = size_t(kInter) * kHidden / 2, kSB = size_t(kInter) * kHidden / 16;
  const uint8_t* dw = rec + 256 + 2 * kWB;
  const uint8_t* ds = rec + 256 + 3 * kWB + 2 * kSB;
  const float v = nvfp4_row(dw + size_t(r) * (kInter / 2), ds + size_t(r) * (kInter / 16), s2[2], h + e * kInter,
                            kInter, lane);
  if (lane == 0) y[e * kHidden + r] = v;
}
// out = sum_e (ascending expert id) w_e y_e + sigmoid(sgate) * shared
__global__ void moe_combine_k(const float* __restrict__ y, MoeArgs a, const float* __restrict__ shared,
                              const float* __restrict__ sgate, float* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kHidden) return;
  float acc = 0.f;
#pragma unroll
  for (int e = 0; e < kTopK; ++e) acc += y[e * kHidden + i] * a.w[e];
  out[i] = acc + sigmoidf_(sgate[0]) * shared[i];
}
__global__ void silu_mul_k(const float* g, const float* u, float* h, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) h[i] = siluf_(g[i]) * u[i];
}

// ------------------------------------------------------------------ PLE
__global__ void ple_decode_k(const uint8_t* __restrict__ raw, float scale, float* __restrict__ emb) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < kPleHeads * kPleRowBytes) emb[i] = e4m3(raw[i]) * scale;
}
// block per stream s: gate = sum(key*query)/sqrt(2048) -> signed sqrt -> gv[s][i] = sigmoid(gate) * value[i]
__global__ __launch_bounds__(256) void ple_gate_k(const float* __restrict__ key, const float* __restrict__ qry,
                                                  const float* __restrict__ val, float* __restrict__ gv) {
  const int s = blockIdx.x;
  float p = 0.f;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) p += key[s * kHidden + i] * qry[s * kHidden + i];
  float g = block_sum(p) / 45.254833995939045f;
  const float sg = g > 0.f ? 1.f : (g < 0.f ? -1.f : 0.f);
  g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sg;
  const float sig = sigmoidf_(g);
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) gv[s * kHidden + i] = sig * val[i];
}
// dilated (3) depthwise conv k=4 over [state(9), gvn] + silu; out = gv + conv; state [9][8192] shifts
__global__ void ple_conv_k(const float* __restrict__ gvn, float* __restrict__ st, const uint16_t* __restrict__ w,
                           const float* __restrict__ gv, float* __restrict__ out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= kWidth) return;
  float hist[kPleState];
#pragma unroll
  for (int t = 0; t < kPleState; ++t) hist[t] = st[t * kWidth + c];
  const float cur = gvn[c];
  float acc = 0.f;
  acc = acc + bf2f(w[c * 4 + 0]) * hist[0];
  acc = acc + bf2f(w[c * 4 + 1]) * hist[3];
  acc = acc + bf2f(w[c * 4 + 2]) * hist[6];
  acc = acc + bf2f(w[c * 4 + 3]) * cur;
  out[c] = gv[c] + siluf_(acc);
#pragma unroll
  for (int t = 0; t < kPleState - 1; ++t) st[t * kWidth + c] = hist[t + 1];
  st[(kPleState - 1) * kWidth + c] = cur;
}

inline int cdiv(int a, int b) { return (a + b - 1) / b; }

}  // namespace

// ================================================================== launchers
void embed_repeat(const bf16* row, float* x, hipStream_t s) {
  embed_repeat_k<<<cdiv(kHidden, 256), 256, 0, s>>>(row, x);
}
void gemv_bf16(const bf16* W, const float* x, float* y, int N, int K, hipStream_t s) {
  if (K % 256 != 0) fail("gemv_bf16: K must be a multiple of 256");
  gemv_bf16_k<<<cdiv(N, 8), 256, 0, s>>>(W, x, y, N, K);
}
void rmsnorm(const float* x, const bf16* w, float* y, int groups, int D, bool zc, hipStream_t s) {
  rmsnorm_k<<<groups, 256, 0, s>>>(x, w, y, D, zc ? 1 : 0);
}
void silu_div(float* x, int n, float div, hipStream_t s) { silu_div_k<<<cdiv(n, 256), 256, 0, s>>>(x, n, div); }
void sigmoid_inplace(float* x, int n, hipStream_t s) { sigmoid_k<<<cdiv(n, 256), 256, 0, s>>>(x, n); }
void hc_mix(const float* m, const float* nr, float* mixed, hipStream_t s) {
  hc_mix_k<<<cdiv(kHidden, 256), 256, 0, s>>>(m, nr, mixed);
}
void hc_inject_weights(float* inj, hipStream_t s) { hc_inject_k<<<1, 32, 0, s>>>(inj); }
void hc_add(float* x, const float* out, const float* inj, hipStream_t s) {
  hc_add_k<<<cdiv(kHidden, 256), 256, 0, s>>>(x, out, inj);
}
void add_inplace(float* x, const float* y, int n, hipStream_t s) { add_k<<<cdiv(n, 256), 256, 0, s>>>(x, y, n); }

void gdn_conv(const float* in, float* st, const bf16* w, float* out, hipStream_t s) {
  gdn_conv_k<<<cdiv(kGdnQkv, 256), 256, 0, s>>>(in, st, w, out);
}
void gdn_prep(float* qkv, const float* a, const float* b, const bf16* A_log, const bf16* dt_bias, float* g,
              float* beta, hipStream_t s) {
  gdn_prep_k<<<kGdnKH + 1, 128, 0, s>>>(qkv, a, b, A_log, dt_bias, g, beta);
}
void gdn_recurrent(float* S, const float* qkv, const float* g, const float* beta, float* out, hipStream_t s) {
  gdn_recurrent_k<<<kGdnVH, 128, 0, s>>>(S, qkv, g, beta, out);
}
void gdn_gated_norm(const float* core, const float* z, const bf16* w, float* out, hipStream_t s) {
  gdn_gated_norm_k<<<kGdnVH, 128, 0, s>>>(core, z, w, out);
}

void idx_prep(const float* qk, const bf16* q_ln, const bf16* k_ln, const float* cos_t, const float* sin_t, int pos,
              float* iq, bf16* rawk, bf16* bk, hipStream_t s) {
  idx_prep_k<<<kIdxH + 1, kIdxD, 0, s>>>(qk, q_ln, k_ln, cos_t, sin_t, pos, iq, rawk, bk);
}
void idx_select(const float* iq, const bf16* bk, int pos, float* scores, int* tok, int* n_tok, hipStream_t s) {
  idx_select_k<<<1, 1024, 0, s>>>(iq, bk, pos, scores, tok, n_tok);
}
void qsa_q_prep(const float* qg, const bf16* qn, const float* cos_t, const float* sin_t, int pos, float* q,
                float* gate, hipStream_t s) {
  qsa_q_prep_k<<<kQH, kHd, 0, s>>>(qg, qn, cos_t, sin_t, pos, q, gate);
}
void qsa_kv_prep(const float* kr, const float* vr, const bf16* kn, const float* cos_t, const float* sin_t, int pos,
                 bf16* Kc, bf16* Vc, hipStream_t s) {
  qsa_kv_prep_k<<<kKvH, kHd, 0, s>>>(kr, vr, kn, cos_t, sin_t, pos, Kc, Vc);
}
void qsa_attn(const float* q, const bf16* Kc, const bf16* Vc, const int* tok, int n_tok_max, const int* n_tok,
              const float* gate, float* out, hipStream_t s) {
  qsa_attn_k<<<kQH, kHd, size_t(n_tok_max) * sizeof(float), s>>>(q, Kc, Vc, tok, n_tok, gate, out);
}

void router_topk(const float* logits, int* ids, float* w, hipStream_t s) {
  router_topk_k<<<1, kExperts, 0, s>>>(logits, ids, w);
}
void moe_experts(const MoeArgs& a, const float* x, float* h, float* y, hipStream_t s) {
  moe_gateup_k<<<dim3(kInter / 8, kTopK), 256, 0, s>>>(a, x, h);
  moe_down_k<<<dim3(kHidden / 8, kTopK), 256, 0, s>>>(a, h, y);
}
void moe_combine(const float* y, MoeArgs a, const float* shared, const float* sgate, float* out, hipStream_t s) {
  moe_combine_k<<<cdiv(kHidden, 256), 256, 0, s>>>(y, a, shared, sgate, out);
}
void silu_mul(const float* g, const float* u, float* h, int n, hipStream_t s) {
  silu_mul_k<<<cdiv(n, 256), 256, 0, s>>>(g, u, h, n);
}

void ple_decode(const uint8_t* raw, float scale, float* emb, hipStream_t s) {
  ple_decode_k<<<cdiv(kPleHeads * kPleRowBytes, 256), 256, 0, s>>>(raw, scale, emb);
}
void ple_gate(const float* key, const float* query, const float* value, float* gv, hipStream_t s) {
  ple_gate_k<<<kHc, 256, 0, s>>>(key, query, value, gv);
}
void ple_conv(const float* gvn, float* st, const bf16* w, const float* gv, float* out, hipStream_t s) {
  ple_conv_k<<<cdiv(kWidth, 256), 256, 0, s>>>(gvn, st, w, gv, out);
}

}  // namespace qsr::k
