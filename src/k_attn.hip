// Sequence-mixing kernels: Gated DeltaNet (conv + recurrent + gated norm), QSA prep (q/k/v norms, RoPE,
// frontier writes), indexer (block keys, scores, exact top-512), attention over a staging buffer, gathers.
// See kernels.hpp for the multi-row contract.
#include <hip/hip_runtime.h>

#include "common.hpp"
#include "kernels.hpp"
#include "kutil.hpp"

namespace qsr::k {
namespace {
using namespace dev;

__host__ __device__ inline int cdiv(int a, int b) { return (a + b - 1) / b; }

__constant__ float c_inv_freq[kRot / 2];

// rotated value of dim d (head vector v in LDS, rotary on the first 64 dims, rotate_half convention)
__device__ __forceinline__ float rope_at(const float* v, int d, int pos) {
  if (d >= kRot) return v[d];
  const int f = d % (kRot / 2);
  float c, s;
  rope_cs(pos, c_inv_freq[f], c, s);
  return d < kRot / 2 ? v[d] * c + (-v[d + kRot / 2]) * s : v[d] * c + v[d - kRot / 2] * s;
}

// Phase 5: the same with the frontier's multimodal positions (QsaFrontier::rpos); identical to rope_at when unset
__device__ __forceinline__ float rope_at_f(const float* v, int d, int pos, const QsaFrontier& fr) {
  if (!fr.rpos) return rope_at(v, d, pos);
  if (d >= kRot) return v[d];
  const int f = d % (kRot / 2);
  const int ax = (f % 3 == 1) ? 1 : (f % 3 == 2 && f < 30) ? 2 : 0;
  const int p = pos < fr.rpos_n ? fr.rpos[3 * pos + ax] : pos + fr.rpos_delta;
  float c, s;
  rope_cs(p, c_inv_freq[f], c, s);
  return d < kRot / 2 ? v[d] * c + (-v[d + kRot / 2]) * s : v[d] * c + v[d - kRot / 2] * s;
}

// ------------------------------------------------------------------ GDN
constexpr int kLdpQkv = 0, kLdpZ = kGdnQkv, kLdpB = kGdnQkv + kGdnZ, kLdpA = kLdpB + kGdnVH;

__global__ __launch_bounds__(256) void gdn_conv_k(const float* __restrict__ P, int ldp, const float* st,
                                                  float* st_out, const uint16_t* __restrict__ w,
                                                  float* __restrict__ C, int M) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  float s0 = st[c * 3 + 0], s1 = st[c * 3 + 1], s2 = st[c * 3 + 2];
  const uint2 wv = *reinterpret_cast<const uint2*>(w + c * 4);
  const float w0 = bf2f(wv.x), w1 = bf2f_hi(wv.x), w2 = bf2f(wv.y), w3 = bf2f_hi(wv.y);
  for (int m = 0; m < M; ++m) {
    const float xc = P[size_t(m) * ldp + kLdpQkv + c];
    const float acc = ((w0 * s0 + w1 * s1) + w2 * s2) + w3 * xc;
    C[size_t(m) * kGdnQkv + c] = siluf_(acc);
    s0 = s1;
    s1 = s2;
    s2 = xc;
  }
  st_out[c * 3 + 0] = s0;
  st_out[c * 3 + 1] = s1;
  st_out[c * 3 + 2] = s2;
}

// block per value head h, thread j = value dim; S[h][i][j] (i = key dim) in registers across the M tokens.
__global__ __launch_bounds__(128) void gdn_rec_k(const float* __restrict__ C, const float* __restrict__ P, int ldp,
                                                 const float* S, float* S_out, const uint16_t* __restrict__ A_log,
                                                 const uint16_t* __restrict__ dt_bias,
                                                 const uint16_t* __restrict__ norm_w, float* __restrict__ Y, int M) {
  __shared__ float qs[kGdnDK], ks[kGdnDK], red[4];
  const int h = blockIdx.x, j = threadIdx.x, kh = h / (kGdnVH / kGdnKH);
  const float* Sh = S + size_t(h) * kGdnDK * kGdnDV;
  float* Sho = S_out + size_t(h) * kGdnDK * kGdnDV;
  float s[kGdnDK];
#pragma unroll
  for (int i = 0; i < kGdnDK; ++i) s[i] = Sh[i * kGdnDV + j];
  const float Aexp = expf(bf2f(A_log[h]));
  const float dtb = bf2f(dt_bias[h]);
  const float wn = bf2f(norm_w[j]);
  for (int m = 0; m < M; ++m) {
    const float* c = C + size_t(m) * kGdnQkv;
    const float* p = P + size_t(m) * ldp;
    const float qv = c[kh * kGdnDK + j];
    const float kv = c[kGdnKH * kGdnDK + kh * kGdnDK + j];
    const float v = c[2 * kGdnKH * kGdnDK + h * kGdnDV + j];
    const float qss = block_sum<4>(qv * qv, red);
    const float kss = block_sum<4>(kv * kv, red);
    qs[j] = (qv * (1.0f / sqrtf(qss + 1e-6f))) / 11.313708498984761f;  // l2norm, then / sqrt(128)
    ks[j] = kv * (1.0f / sqrtf(kss + 1e-6f));
    __syncthreads();
    const float beta = sigmoidf_(p[kLdpB + h]);
    const float xa = p[kLdpA + h] + dtb;
    const float sp = xa > 20.f ? xa : log1pf(expf(xa));  // F.softplus(beta=1, threshold=20)
    const float decay = expf(-Aexp * sp);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < kGdnDK; ++i) {
      s[i] = s[i] * decay;
      acc[i & 7] = acc[i & 7] + s[i] * ks[i];
    }
    const float kv_mem = sum8(acc);
    const float delta = (v - kv_mem) * beta;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
    for (int i = 0; i < kGdnDK; ++i) {
      s[i] = s[i] + ks[i] * delta;
      acc[i & 7] = acc[i & 7] + s[i] * qs[i];
    }
    const float core = sum8(acc);
    const float css = block_sum<4>(core * core, red);
    const float r = 1.0f / sqrtf(css / float(kGdnDV) + kEps);
    const float z = p[kLdpZ + h * kGdnDV + j];
    Y[size_t(m) * kGdnZ + h * kGdnDV + j] = (wn * (core * r)) * sigmoidf_(z);
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < kGdnDK; ++i) Sho[i * kGdnDV + j] = s[i];
}

// Phase 5, verify rows (M >= 2): block per value head, 1024 threads = (value dim j = t & 127, key residue
// r = t >> 7); thread (j, r) holds S[h][r + 8u][j], u = 0..15 (coalesced loads: a wave reads 32 consecutive j).
// Per element the arithmetic is gdn_rec_k's: thread (j, r) runs gdn_rec_k's acc[r] chain (i = r, r + 8, .. in
// order, mul then add), the 8 partials are combined in sum8's tree, the q/k l2-norm and the gated-norm sums use
// block_sum<4>'s tree over the same lanes. So the result is bit-identical to gdn_rec_k for every M
// (kernel_tests: test_gdn_verify); per row each thread does 32 FMA-steps instead of 256.
__global__ __launch_bounds__(1024) void gdn_rec_v_k(const float* __restrict__ C, const float* __restrict__ P, int ldp,
                                                    const float* S, float* S_out, const uint16_t* __restrict__ A_log,
                                                    const uint16_t* __restrict__ dt_bias,
                                                    const uint16_t* __restrict__ norm_w, float* __restrict__ Y, int M) {
  __shared__ float qs[kGdnDK], ks[kGdnDK], p1[8][kGdnDV], p2[8][kGdnDV], red[8], red2[4];
  const int t = threadIdx.x, j = t & (kGdnDV - 1), r = t >> 7, lane = t & 31;
  const int h = blockIdx.x, kh = h / (kGdnVH / kGdnKH);
  const float* Sh = S + size_t(h) * kGdnDK * kGdnDV;
  float* Sho = S_out + size_t(h) * kGdnDK * kGdnDV;
  float s[16];
#pragma unroll
  for (int u = 0; u < 16; ++u) s[u] = Sh[(r + 8 * u) * kGdnDV + j];
  const float Aexp = expf(bf2f(A_log[h]));
  const float dtb = bf2f(dt_bias[h]);
  const float wn = bf2f(norm_w[j]);
  for (int m = 0; m < M; ++m) {
    const float* c = C + size_t(m) * kGdnQkv;
    const float* p = P + size_t(m) * ldp;
    // q (threads 0..127) and k (threads 128..255): squared norms with block_sum<4>'s lane mapping and tree
    float x = 0.f;
    if (t < 2 * kGdnDK) {
      x = t < kGdnDK ? c[kh * kGdnDK + t] : c[kGdnKH * kGdnDK + kh * kGdnDK + (t - kGdnDK)];
      const float ws = wave_sum(x * x);
      if (lane == 0) red[t >> 5] = ws;
    }
    __syncthreads();
    if (t < kGdnDK) {
      const float qss = (red[0] + red[1]) + (red[2] + red[3]);
      qs[t] = (x * (1.0f / sqrtf(qss + 1e-6f))) / 11.313708498984761f;
    } else if (t < 2 * kGdnDK) {
      const float kss = (red[4] + red[5]) + (red[6] + red[7]);
      ks[t - kGdnDK] = x * (1.0f / sqrtf(kss + 1e-6f));
    }
    __syncthreads();
    const float beta = sigmoidf_(p[kLdpB + h]);
    const float xa = p[kLdpA + h] + dtb;
    const float sp = xa > 20.f ? xa : log1pf(expf(xa));
    const float decay = expf(-Aexp * sp);
    float acc = 0.f;
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      s[u] = s[u] * decay;
      acc = acc + s[u] * ks[r + 8 * u];
    }
    p1[r][j] = acc;
    __syncthreads();
    const float kv_mem = ((p1[0][j] + p1[1][j]) + (p1[2][j] + p1[3][j])) + ((p1[4][j] + p1[5][j]) + (p1[6][j] + p1[7][j]));
    const float v = c[2 * kGdnKH * kGdnDK + h * kGdnDV + j];
    const float delta = (v - kv_mem) * beta;
    acc = 0.f;
#pragma unroll
    for (int u = 0; u < 16; ++u) {
      s[u] = s[u] + ks[r + 8 * u] * delta;
      acc = acc + s[u] * qs[r + 8 * u];
    }
    p2[r][j] = acc;
    __syncthreads();
    float core = 0.f;
    if (t < kGdnDV) {
      core = ((p2[0][j] + p2[1][j]) + (p2[2][j] + p2[3][j])) + ((p2[4][j] + p2[5][j]) + (p2[6][j] + p2[7][j]));
      const float ws = wave_sum(core * core);
      if (lane == 0) red2[t >> 5] = ws;
    }
    __syncthreads();
    if (t < kGdnDV) {
      const float css = (red2[0] + red2[1]) + (red2[2] + red2[3]);
      const float rr = 1.0f / sqrtf(css / float(kGdnDV) + kEps);
      const float z = p[kLdpZ + h * kGdnDV + j];
      Y[size_t(m) * kGdnZ + h * kGdnDV + j] = (wn * (core * rr)) * sigmoidf_(z);
    }
    __syncthreads();  // qs / ks / p1 / p2 / red of this row are consumed before the next row overwrites them
  }
#pragma unroll
  for (int u = 0; u < 16; ++u) Sho[(r + 8 * u) * kGdnDV + j] = s[u];
}

// ------------------------------------------------------------------ QSA prep
constexpr int kLdpQ = 0, kLdpK = 2 * kQH * kHd, kLdpV = kLdpK + kKvH * kHd, kLdpIdx = kLdpV + kKvH * kHd;

__device__ __forceinline__ uint16_t* unit_k(uint8_t* unit, int tt, int g) {
  return reinterpret_cast<uint16_t*>(unit) + (tt * kKvH + g) * kHd;
}
__device__ __forceinline__ uint16_t* unit_v(uint8_t* unit, int tt, int g) {
  return reinterpret_cast<uint16_t*>(unit + kUnitBytes / 2) + (tt * kKvH + g) * kHd;
}

// grid (23, M): blocks 0..15 q heads, 16..17 kv heads, 18..21 indexer q heads, 22 indexer raw key
__global__ __launch_bounds__(256) void qsa_prep_k(const float* __restrict__ P, int ldp, const uint16_t* __restrict__ qn,
                                                  const uint16_t* __restrict__ kn, const uint16_t* __restrict__ qln,
                                                  int pos0, float* __restrict__ q, float* __restrict__ gate,
                                                  float* __restrict__ iq, QsaFrontier f) {
  __shared__ float v[kHd];
  __shared__ float red[8];
  const int b = blockIdx.x, m = blockIdx.y, t = threadIdx.x, pos = pos0 + m;
  const float* p = P + size_t(m) * ldp;
  if (b < kQH) {
    const float x = p[kLdpQ + b * 2 * kHd + t];
    gate[size_t(m) * kQH * kHd + b * kHd + t] = p[kLdpQ + b * 2 * kHd + kHd + t];
    const float ss = block_sum<8>(x * x, red);
    v[t] = (x * (1.0f / sqrtf(ss / float(kHd) + kEps))) * (1.0f + bf2f(qn[t]));
    __syncthreads();
    q[(size_t(m) * kQH + b) * kHd + t] = rope_at_f(v, t, pos, f);
  } else if (b < kQH + kKvH) {
    const int g = b - kQH;
    const float x = p[kLdpK + g * kHd + t];
    const float ss = block_sum<8>(x * x, red);
    v[t] = (x * (1.0f / sqrtf(ss / float(kHd) + kEps))) * (1.0f + bf2f(kn[t]));
    __syncthreads();
    uint8_t* unit = f.units + size_t((pos >> 2) & (f.fcap_units - 1)) * kUnitBytes;
    unit_k(unit, pos & 3, g)[t] = f2bf(rope_at_f(v, t, pos, f));
    unit_v(unit, pos & 3, g)[t] = f2bf(p[kLdpV + g * kHd + t]);
  } else if (b < kQH + kKvH + kIdxH) {
    const int hq = b - kQH - kKvH;
    const float x = t < kIdxD ? p[kLdpIdx + hq * kIdxD + t] : 0.f;
    const float ss = block_sum<8>(x * x, red);
    if (t < kIdxD) v[t] = (x * (1.0f / sqrtf(ss / float(kIdxD) + kEps))) * (1.0f + bf2f(qln[t]));
    __syncthreads();
    if (t < kIdxD) iq[(size_t(m) * kIdxH + hq) * kIdxD + t] = rope_at_f(v, t, pos, f);
  } else {
    if (t < kIdxD)
      f.rawk[size_t(pos & (f.fcap_units * 4 - 1)) * kIdxD + t] = f2bf(p[kLdpIdx + kIdxH * kIdxD + t]);
  }
}

// grid (nblk), 128 threads
__global__ __launch_bounds__(128) void idx_blockkey_k(const uint16_t* __restrict__ kln, int b0, QsaFrontier f) {
  __shared__ float v[kIdxD];
  __shared__ float red[4];
  const int b = b0 + blockIdx.x, t = threadIdx.x;
  const int tm = f.fcap_units * 4 - 1;
  const float r0 = bf2f(f.rawk[size_t((4 * b + 0) & tm) * kIdxD + t]);
  const float r1 = bf2f(f.rawk[size_t((4 * b + 1) & tm) * kIdxD + t]);
  const float r2 = bf2f(f.rawk[size_t((4 * b + 2) & tm) * kIdxD + t]);
  const float r3 = bf2f(f.rawk[size_t((4 * b + 3) & tm) * kIdxD + t]);
  const float pooled = bfround((((r0 + r1) + r2) + r3) / float(kIdxBlk));  // mean in FP32 -> BF16
  const float ss = block_sum<4>(pooled * pooled, red);
  v[t] = (pooled * (1.0f / sqrtf(ss / float(kIdxD) + kEps))) * (1.0f + bf2f(kln[t]));
  __syncthreads();
  f.bk[size_t(b & (f.fcap_units - 1)) * kIdxD + t] = f2bf(rope_at_f(v, t, 4 * b, f));
}

// grid (cdiv(nbmax, 256), cdiv(M, 8)); thread -> block b, up to 8 query rows per block sharing the key load.
constexpr int kScoreRows = 8;
__global__ __launch_bounds__(256) void idx_scores_k(const float* __restrict__ iq, const uint16_t* __restrict__ bkc,
                                                    int nb_commit, QsaFrontier f, int pos0, int M,
                                                    float* __restrict__ scores, int ld) {
  __shared__ float qs[kScoreRows][kIdxH * kIdxD];
  const int t = threadIdx.x, m0 = blockIdx.y * kScoreRows;
  const int b = blockIdx.x * 256 + t;
  for (int i = t; i < kScoreRows * kIdxH * kIdxD; i += 256) {
    const int r = i / (kIdxH * kIdxD);
    qs[r][i % (kIdxH * kIdxD)] = (m0 + r < M) ? iq[size_t(m0 + r) * kIdxH * kIdxD + i % (kIdxH * kIdxD)] : 0.f;
  }
  __syncthreads();
  int nbmax = 0;
  for (int r = 0; r < kScoreRows; ++r)
    if (m0 + r < M) nbmax = max(nbmax, (pos0 + m0 + r + 1) / kIdxBlk);
  if (b >= nbmax) return;
  const uint16_t* key = b < nb_commit ? bkc + size_t(b) * kIdxD : f.bk + size_t(b & (f.fcap_units - 1)) * kIdxD;
  float kf[kIdxD];
#pragma unroll
  for (int c = 0; c < kIdxD / 8; ++c) {
    const uint4 u = reinterpret_cast<const uint4*>(key)[c];
    kf[8 * c + 0] = bf2f(u.x); kf[8 * c + 1] = bf2f_hi(u.x); kf[8 * c + 2] = bf2f(u.y); kf[8 * c + 3] = bf2f_hi(u.y);
    kf[8 * c + 4] = bf2f(u.z); kf[8 * c + 5] = bf2f_hi(u.z); kf[8 * c + 6] = bf2f(u.w); kf[8 * c + 7] = bf2f_hi(u.w);
  }
  for (int r = 0; r < kScoreRows; ++r) {
    const int m = m0 + r;
    if (m >= M) break;
    const int nb = (pos0 + m + 1) / kIdxBlk;
    if (nb <= kIdxTopBlocks || b >= nb) continue;
    float sc = 0.f;
#pragma unroll
    for (int h = 0; h < kIdxH; ++h) {
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      const float* qh = qs[r] + h * kIdxD;
#pragma unroll
      for (int d = 0; d < kIdxD; ++d) acc[d & 7] = fmaf(qh[d], kf[d], acc[d & 7]);
      sc = sc + fmaxf(sum8(acc), 0.f);
    }
    scores[size_t(m) * ld + b] = sc / 11.313708498984761f;
  }
}

// exact top-512 per row: radix select on the order-preserving key, ties -> lower block index.
__device__ __forceinline__ uint32_t okey(float x) {
  if (x == 0.f) x = 0.f;  // -0 == +0 (ties)
  const uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ __launch_bounds__(1024) void idx_select_k(const float* __restrict__ scores, int ld, int pos0,
                                                     int* __restrict__ sel) {
  __shared__ uint32_t hist[256];
  __shared__ uint32_t sh_prefix, sh_mask, sh_rem;
  __shared__ uint32_t scan_gt[1024], scan_eq[1024];
  const int m = blockIdx.x, t = threadIdx.x;
  const int nb = (pos0 + m + 1) / kIdxBlk;
  if (nb <= kIdxTopBlocks) return;
  const float* sc = scores + size_t(m) * ld;
  if (t == 0) { sh_prefix = 0; sh_mask = 0; sh_rem = kIdxTopBlocks; }
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    if (t < 256) hist[t] = 0;
    __syncthreads();
    const uint32_t prefix = sh_prefix, mask = sh_mask;
    for (int b = t; b < nb; b += 1024) {
      const uint32_t u = okey(sc[b]);
      if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (t == 0) {
      uint32_t rem = sh_rem, cum = 0;
      int d = 255;
      for (; d > 0; --d) {
        if (cum + hist[d] >= rem) break;
        cum += hist[d];
      }
      sh_rem = rem - cum;
      sh_prefix = prefix | (uint32_t(d) << shift);
      sh_mask = mask | (255u << shift);
    }
    __syncthreads();
  }
  const uint32_t T = sh_prefix, need = sh_rem;
  const int per = (nb + 1023) / 1024;
  const int lo = min(nb, t * per), hi = min(nb, lo + per);
  uint32_t gt = 0, eq = 0;
  for (int b = lo; b < hi; ++b) {
    const uint32_t u = okey(sc[b]);
    gt += u > T;
    eq += u == T;
  }
  scan_gt[t] = gt;
  scan_eq[t] = eq;
  __syncthreads();
  for (int off = 1; off < 1024; off <<= 1) {  // inclusive Hillis-Steele scan
    const uint32_t a = t >= off ? scan_gt[t - off] : 0u, c = t >= off ? scan_eq[t - off] : 0u;
    __syncthreads();
    scan_gt[t] += a;
    scan_eq[t] += c;
    __syncthreads();
  }
  uint32_t gb = scan_gt[t] - gt, eb = scan_eq[t] - eq;
  int* out = sel + size_t(m) * kIdxTopBlocks;
  for (int b = lo; b < hi; ++b) {
    const uint32_t u = okey(sc[b]);
    if (u > T) {
      out[gb + min(eb, need)] = b;
      ++gb;
    } else if (u == T) {
      if (eb < need) out[gb + eb] = b;
      ++eb;
    }
  }
}

// ------------------------------------------------------------------ attention
constexpr int kSC = kMaxAttnChunks * kAttnChunk;  // per (row, head) score stride

__device__ __forceinline__ int key_unit(const AttnRow& r, const int* list, int i) {
  const int blk = i >> 2;
  return blk < r.nsel ? list[blk] : r.tail_unit;
}

// grid (chunks, 2 kv heads, M): thread -> key i, 8 query heads of the kv head share the key row.
__global__ __launch_bounds__(256) void attn_scores_k(const float* __restrict__ q, const uint8_t* __restrict__ stg,
                                                     const AttnRow* __restrict__ rows, const int* __restrict__ lists,
                                                     int ld_list, AttnScratch sc) {
  __shared__ float qs[8][kHd];
  __shared__ float red[8];
  const int c = blockIdx.x, g = blockIdx.y, m = blockIdx.z, t = threadIdx.x;
  const AttnRow r = rows[m];
  const int n = r.nsel * kIdxBlk + r.tail_cnt;
  if (c * kAttnChunk >= n) return;
#pragma unroll
  for (int h = 0; h < 8; ++h) qs[h][t] = q[(size_t(m) * kQH + g * 8 + h) * kHd + t];
  __syncthreads();
  const int i = c * kAttnChunk + t;
  const bool valid = i < n;
  float acc[8][8];
#pragma unroll
  for (int h = 0; h < 8; ++h)
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[h][j] = 0.f;
  if (valid) {
    const int u = key_unit(r, lists + size_t(m) * ld_list, i);
    const uint4* kr = reinterpret_cast<const uint4*>(stg + size_t(u) * kUnitBytes) + ((i & 3) * kKvH + g) * (kHd / 8);
    for (int dc = 0; dc < kHd / 8; ++dc) {
      const uint4 kv = kr[dc];
      const float kf[8] = {bf2f(kv.x), bf2f_hi(kv.x), bf2f(kv.y), bf2f_hi(kv.y),
                           bf2f(kv.z), bf2f_hi(kv.z), bf2f(kv.w), bf2f_hi(kv.w)};
#pragma unroll
      for (int h = 0; h < 8; ++h) {
        const float4 q0 = *reinterpret_cast<const float4*>(&qs[h][dc * 8]);
        const float4 q1 = *reinterpret_cast<const float4*>(&qs[h][dc * 8 + 4]);
        acc[h][0] = fmaf(kf[0], q0.x, acc[h][0]);
        acc[h][1] = fmaf(kf[1], q0.y, acc[h][1]);
        acc[h][2] = fmaf(kf[2], q0.z, acc[h][2]);
        acc[h][3] = fmaf(kf[3], q0.w, acc[h][3]);
        acc[h][4] = fmaf(kf[4], q1.x, acc[h][4]);
        acc[h][5] = fmaf(kf[5], q1.y, acc[h][5]);
        acc[h][6] = fmaf(kf[6], q1.z, acc[h][6]);
        acc[h][7] = fmaf(kf[7], q1.w, acc[h][7]);
      }
    }
  }
#pragma unroll
  for (int h = 0; h < 8; ++h) {
    const float s = sum8(acc[h]) * 0.0625f;  // 256^-0.5
    const size_t rh = size_t(m) * kQH + g * 8 + h;
    if (valid) sc.S[rh * kSC + i] = s;
    const float mx = block_max<8>(valid ? s : -FLT_MAX, red);
    if (t == 0) sc.mx[rh * kMaxAttnChunks + c] = mx;
  }
}

// grid (chunks, 2, M): thread d = value dim. Weights e = exp(s - global max) for the chunk's keys (LDS),
// per-head chunk sums, partial O[h][d] = sum_i e_i V_i[d] with 4 chains by i mod 4.
__global__ __launch_bounds__(256) void attn_pv_k(const uint8_t* __restrict__ stg, const AttnRow* __restrict__ rows,
                                                 const int* __restrict__ lists, int ld_list, AttnScratch sc) {
  __shared__ float e[8][kAttnChunk];
  __shared__ int koff[kAttnChunk];
  __shared__ float red[8];
  const int c = blockIdx.x, g = blockIdx.y, m = blockIdx.z, t = threadIdx.x;
  const AttnRow r = rows[m];
  const int n = r.nsel * kIdxBlk + r.tail_cnt;
  if (c * kAttnChunk >= n) return;
  const int nch = cdiv(n, kAttnChunk);
  const int i = c * kAttnChunk + t;
  const bool valid = i < n;
  if (valid) {
    const int u = key_unit(r, lists + size_t(m) * ld_list, i);
    koff[t] = int((size_t(u) * kUnitBytes + kUnitBytes / 2) / 2) + ((i & 3) * kKvH + g) * kHd;  // bf16 index of V row
  }
#pragma unroll
  for (int h = 0; h < 8; ++h) {
    const size_t rh = size_t(m) * kQH + g * 8 + h;
    float gm = sc.mx[rh * kMaxAttnChunks];
    for (int cc = 1; cc < nch; ++cc) gm = fmaxf(gm, sc.mx[rh * kMaxAttnChunks + cc]);
    const float ev = valid ? expf(sc.S[rh * kSC + i] - gm) : 0.f;
    e[h][t] = ev;
    const float s = block_sum<8>(ev, red);
    if (t == 0) sc.sum[rh * kMaxAttnChunks + c] = s;
  }
  __syncthreads();
  const int kc = min(kAttnChunk, n - c * kAttnChunk);
  const uint16_t* V = reinterpret_cast<const uint16_t*>(stg);
  float acc[8][4];
#pragma unroll
  for (int h = 0; h < 8; ++h)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[h][j] = 0.f;
  int kk = 0;
  for (; kk + 4 <= kc; kk += 4) {
    float vv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) vv[j] = bf2f(V[size_t(koff[kk + j]) + t]);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int h = 0; h < 8; ++h) acc[h][j] = fmaf(e[h][kk + j], vv[j], acc[h][j]);
  }
  for (; kk < kc; ++kk) {
    const float vv = bf2f(V[size_t(koff[kk]) + t]);
#pragma unroll
    for (int h = 0; h < 8; ++h) acc[h][kk & 3] = fmaf(e[h][kk], vv, acc[h][kk & 3]);
  }
#pragma unroll
  for (int h = 0; h < 8; ++h) {
    const size_t rh = size_t(m) * kQH + g * 8 + h;
    sc.O[(rh * kMaxAttnChunks + c) * kHd + t] = sum4(acc[h]);
  }
}

// grid (16 heads, M)
__global__ __launch_bounds__(256) void attn_combine_k(const AttnRow* __restrict__ rows, const float* __restrict__ gate,
                                                      AttnScratch sc, float* __restrict__ out) {
  const int h = blockIdx.x, m = blockIdx.y, d = threadIdx.x;
  const AttnRow r = rows[m];
  const int nch = cdiv(r.nsel * kIdxBlk + r.tail_cnt, kAttnChunk);
  const size_t rh = size_t(m) * kQH + h;
  float num = sc.O[(rh * kMaxAttnChunks) * kHd + d], den = sc.sum[rh * kMaxAttnChunks];
  for (int c = 1; c < nch; ++c) {
    num = num + sc.O[(rh * kMaxAttnChunks + c) * kHd + d];
    den = den + sc.sum[rh * kMaxAttnChunks + c];
  }
  out[size_t(m) * kQH * kHd + h * kHd + d] = (num / den) * sigmoidf_(gate[size_t(m) * kQH * kHd + h * kHd + d]);
}

// ------------------------------------------------------------------ staging gathers
__device__ __forceinline__ void copy_unit(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int t) {
  const uint4* s = reinterpret_cast<const uint4*>(src);
  uint4* d = reinterpret_cast<uint4*>(dst);
  const uint4 a = s[t], b = s[t + 256];
  d[t] = a;
  d[t + 256] = b;
}
__global__ __launch_bounds__(256) void gather_single_k(const int* __restrict__ sel, int pos, const uint8_t* flat,
                                                       const uint8_t* hot, const int* __restrict__ hot_slot,
                                                       int nb_commit, QsaFrontier f, uint8_t* __restrict__ stg,
                                                       AttnRow* __restrict__ row, int* __restrict__ list) {
  const int nb = (pos + 1) / kIdxBlk;
  const int nsel = nb > kIdxTopBlocks ? kIdxTopBlocks : nb;
  const int tc = (pos + 1) % kIdxBlk;
  const int u = blockIdx.x, t = threadIdx.x;
  if (u == 0 && t == 0) *row = AttnRow{nsel, nsel, tc, 0};
  if (u > nsel || (u == nsel && tc == 0)) return;
  const int b = u < nsel ? (nb > kIdxTopBlocks ? sel[u] : u) : nb;
  const uint8_t* src;
  if (b < nb_commit) src = hot ? hot + size_t(hot_slot[b]) * kUnitBytes : flat + size_t(b) * kUnitBytes;
  else src = f.units + size_t(b & (f.fcap_units - 1)) * kUnitBytes;
  copy_unit(src, stg + size_t(u) * kUnitBytes, t);
  if (t == 0 && u < nsel) list[u] = u;
}
__global__ __launch_bounds__(256) void copy_units_k(UnitCopy c) {
  copy_unit(c.src[blockIdx.x], c.dst[blockIdx.x], threadIdx.x);
}
__global__ __launch_bounds__(256) void copy_bytes_k(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n) {
  for (size_t i = blockIdx.x * size_t(256) + threadIdx.x; i < n; i += size_t(gridDim.x) * 256) dst[i] = src[i];
}
__global__ void scatter_ints_k(int* base, IntScatter sc, int n) {
  if (int(threadIdx.x) < n) base[sc.idx[threadIdx.x]] = sc.val[threadIdx.x];
}

}  // namespace

// ================================================================== launchers
bool g_gdn_verify_off = false;
int g_gdn_verify_min = 1;  // faster at M = 1 too (kernel_bench verify: 21.5 -> 16.6 us), bit-identical
void set_gdn_verify_min(int m) { g_gdn_verify_min = m; }
void set_gdn_verify(bool on) { g_gdn_verify_off = !on; }
void set_rope_inv_freq(const float* inv32) {
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_inv_freq), inv32, sizeof(float) * (kRot / 2)));
}
void gdn_conv(const float* P, int ldp, float* state, const bf16* w, float* C, int M, hipStream_t s,
              float* state_out) {
  gdn_conv_k<<<kGdnQkv / 256, 256, 0, s>>>(P, ldp, state, state_out ? state_out : state, w, C, M);
}
void gdn_recurrent(const float* C, const float* P, int ldp, float* S, const bf16* A_log, const bf16* dt_bias,
                   const bf16* norm_w, float* Y, int M, hipStream_t s, float* S_out) {
  if (M >= g_gdn_verify_min && !g_gdn_verify_off)
    gdn_rec_v_k<<<kGdnVH, 1024, 0, s>>>(C, P, ldp, S, S_out ? S_out : S, A_log, dt_bias, norm_w, Y, M);
  else
    gdn_rec_k<<<kGdnVH, kGdnDV, 0, s>>>(C, P, ldp, S, S_out ? S_out : S, A_log, dt_bias, norm_w, Y, M);
}
void qsa_prep(const float* P, int ldp, const bf16* q_norm, const bf16* k_norm, const bf16* idx_qln, int pos0, int M,
              float* q, float* gate, float* iq, QsaFrontier f, hipStream_t s) {
  qsa_prep_k<<<dim3(kQH + kKvH + kIdxH + 1, M), 256, 0, s>>>(P, ldp, q_norm, k_norm, idx_qln, pos0, q, gate, iq, f);
}
void idx_blockkey(const bf16* idx_kln, int b0, int nblk, QsaFrontier f, hipStream_t s) {
  if (nblk > 0) idx_blockkey_k<<<nblk, kIdxD, 0, s>>>(idx_kln, b0, f);
}
void idx_scores(const float* iq, const bf16* bk_commit, int nb_commit, QsaFrontier f, int pos0, int M, float* scores,
                int ld, hipStream_t s) {
  const int nbmax = (pos0 + M) / kIdxBlk;
  if (nbmax <= kIdxTopBlocks) return;
  idx_scores_k<<<dim3(cdiv(nbmax, 256), cdiv(M, kScoreRows)), 256, 0, s>>>(iq, bk_commit, nb_commit, f, pos0, M,
                                                                            scores, ld);
}
void idx_select(const float* scores, int ld, int pos0, int M, int* sel, hipStream_t s) {
  if ((pos0 + M) / kIdxBlk <= kIdxTopBlocks) return;
  idx_select_k<<<M, 1024, 0, s>>>(scores, ld, pos0, sel);
}
void qsa_attention(const float* q, const float* gate, const uint8_t* staging, const AttnRow* rows, const int* lists,
                   int ld_list, int M, int max_keys, AttnScratch sc, float* out, hipStream_t s) {
  const int nch = cdiv(max_keys, kAttnChunk);
  attn_scores_k<<<dim3(nch, kKvH, M), 256, 0, s>>>(q, staging, rows, lists, ld_list, sc);
  attn_pv_k<<<dim3(nch, kKvH, M), 256, 0, s>>>(staging, rows, lists, ld_list, sc);
  attn_combine_k<<<dim3(kQH, M), kHd, 0, s>>>(rows, gate, sc, out);
}
void gather_single(const int* sel, int pos, const uint8_t* flat, const uint8_t* hot, const int* hot_slot,
                   int nb_commit, QsaFrontier f, uint8_t* staging, AttnRow* row, int* list, hipStream_t s) {
  gather_single_k<<<kIdxTopBlocks + 1, 256, 0, s>>>(sel, pos, flat, hot, hot_slot, nb_commit, f, staging, row, list);
}
void copy_units(const UnitCopy& c, int n, hipStream_t s) {
  if (n > 0) copy_units_k<<<n, 256, 0, s>>>(c);
}
__global__ void signal_k(uint64_t* flag, uint64_t v) {
  __threadfence_system();
  *reinterpret_cast<volatile uint64_t*>(flag) = v;
  __threadfence_system();
}
void signal(uint64_t* flag_dev, uint64_t v, hipStream_t s) { signal_k<<<1, 1, 0, s>>>(flag_dev, v); }
void copy_bytes(void* dst, const void* src, size_t bytes, hipStream_t s) {
  if (bytes) copy_bytes_k<<<16, 256, 0, s>>>(static_cast<const uint4*>(src), static_cast<uint4*>(dst), bytes / 16);
}
void scatter_ints(int* base, const IntScatter& sc, int n, hipStream_t s) {
  if (n > 0) scatter_ints_k<<<1, 256, 0, s>>>(base, sc, n);
}

}  // namespace qsr::k
