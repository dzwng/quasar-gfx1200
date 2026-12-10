// Dense kernels: BF16 GEMV (M rows), hyper-connection norm/mixer, router top-8, shared-expert glue, MoE
// combine, PLE. See kernels.hpp for the multi-row contract.
#include <hip/hip_runtime.h>

#include "common.hpp"
#include "kernels.hpp"
#include "kutil.hpp"

namespace qsr::k {
namespace {
using namespace dev;

__host__ __device__ inline int cdiv(int a, int b) { return (a + b - 1) / b; }

bool g_gemm_tile_off = false;  // test/bench switch: M > 8 through the 8-row GEMV tiles (Phase-2 path)

// ------------------------------------------------------------------ GEMV
struct GemvK {
  GemvSeg seg[kMaxSegs];
  int blk0[kMaxSegs + 1];
  int nseg, K, ldx, M;
  const float* X;
};

// One wave per output row n, MT token rows per block (grid.y = row tiles). Lane l owns k = 8l + 256 i.
// U weight dwordx4 of a lane are issued before their FMAs (more loads in flight); the FMA order per
// (row, output) is i ascending into the 4 chains of fma8_bf16 for every MT and U.
template <int MT, int U>
__global__ __launch_bounds__(256) void gemv_k(GemvK a) {
  const int w = wave_id(), lane = threadIdx.x & 31;
  int si = 0;
#pragma unroll
  for (int i = 1; i < kMaxSegs; ++i)
    if (i < a.nseg && int(blockIdx.x) >= a.blk0[i]) si = i;
  const GemvSeg sg = a.seg[si];
  const int n = (int(blockIdx.x) - a.blk0[si]) * 8 + w;
  if (n >= sg.N) return;
  const int m0 = int(blockIdx.y) * MT;
  const int mc = min(MT, a.M - m0);
  const int K = a.K, nit = K >> 8;
  const uint4* wp = reinterpret_cast<const uint4*>(sg.W + size_t(n) * K) + lane;
  const float* xb[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) xb[m] = a.X + size_t(m0 + (m < mc ? m : 0)) * a.ldx + lane * 8;
  float acc[MT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[m][j] = 0.f;
  int it = 0;
  for (; it + U <= nit; it += U) {
    uint4 wv[U];
#pragma unroll
    for (int u = 0; u < U; ++u) wv[u] = wp[(it + u) * 32];
#pragma unroll
    for (int u = 0; u < U; ++u) {
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const float4* xp = reinterpret_cast<const float4*>(xb[m] + (it + u) * 256);
        fma8_bf16(wv[u], xp[0], xp[1], acc[m]);
      }
    }
  }
  for (; it < nit; ++it) {
    const uint4 wv = wp[it * 32];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const float4* xp = reinterpret_cast<const float4*>(xb[m] + it * 256);
      fma8_bf16(wv, xp[0], xp[1], acc[m]);
    }
  }
  float t[MT];
#pragma unroll
  for (int m = 0; m < MT; ++m) t[m] = sum4(acc[m]);
  wave_sum_n<MT>(t);
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < MT; ++m)
      if (m < mc) sg.Y[size_t(m0 + m) * sg.ldy + n] = t[m];
  }
}

// Prefill tile (M > 8): block = 8 waves = 8 token rows x (8 * NT) outputs; wave w owns outputs
// n0 + w*NT + c (c < NT) for all 8 rows. Per 256-wide K step the block stages X[8 rows][256] in LDS (double
// buffered, one barrier per step); lane l reads its 8 elements 8l..8l+7 of every row, so each weight dwordx4
// is used for 8 rows and each X value for NT outputs. Per (row, output) the arithmetic is exactly gemv_k's:
// lane l owns k = 8l + 256i, fma8_bf16 into 4 chains with i ascending, sum4, wave_sum butterfly ->
// bit-identical to the M = 1 kernel. grid (cdiv(M, 8), output blocks): consecutive blocks share weights (L2).
template <int NT>
__global__ __launch_bounds__(256) void gemm_tile_k(GemvK a) {
  __shared__ float4 xs[2][8][64];
  const int w = wave_id(), lane = threadIdx.x & 31;
  int si = 0;
#pragma unroll
  for (int i = 1; i < kMaxSegs; ++i)
    if (i < a.nseg && int(blockIdx.y) >= a.blk0[i]) si = i;
  const GemvSeg sg = a.seg[si];
  const int n0 = (int(blockIdx.y) - a.blk0[si]) * (8 * NT) + w * NT;
  const int m0 = int(blockIdx.x) * 8;
  const int mc = min(8, a.M - m0);
  const int K = a.K, nit = K >> 8;
  const uint4* wbase = reinterpret_cast<const uint4*>(sg.W) + lane;
  const size_t wrow = size_t(K) / 8;  // uint4 per weight row
  int nr[NT];
#pragma unroll
  for (int c = 0; c < NT; ++c) nr[c] = min(n0 + c, sg.N - 1);
  const int lr = threadIdx.x >> 5;  // row this thread stages
  const float4* xg = reinterpret_cast<const float4*>(a.X + size_t(m0 + min(lr, mc - 1)) * a.ldx) + 2 * lane;
  float acc[8][NT][4];
#pragma unroll
  for (int r = 0; r < 8; ++r)
#pragma unroll
    for (int c = 0; c < NT; ++c)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[r][c][j] = 0.f;
  float4 xa = xg[0], xb = xg[1];
  for (int it = 0; it < nit; ++it) {
    const int b = it & 1;
    xs[b][lr][2 * lane] = xa;
    xs[b][lr][2 * lane + 1] = xb;
    uint4 wv[NT];
#pragma unroll
    for (int c = 0; c < NT; ++c) wv[c] = wbase[size_t(nr[c]) * wrow + it * 32];
    __syncthreads();
    if (it + 1 < nit) {
      xa = xg[(it + 1) * 64];
      xb = xg[(it + 1) * 64 + 1];
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float4 x0 = xs[b][r][2 * lane], x1 = xs[b][r][2 * lane + 1];
#pragma unroll
      for (int c = 0; c < NT; ++c) fma8_bf16(wv[c], x0, x1, acc[r][c]);
    }
  }
  float t[8 * NT];
#pragma unroll
  for (int r = 0; r < 8; ++r)
#pragma unroll
    for (int c = 0; c < NT; ++c) t[r * NT + c] = sum4(acc[r][c]);
  wave_sum_n<8 * NT>(t);
  if (lane == 0) {
#pragma unroll
    for (int q = 0; q < 8 * NT; ++q) {
      const int r = q / NT, n = n0 + q % NT;
      if (r < mc && n < sg.N) sg.Y[size_t(m0 + r) * sg.ldy + n] = t[q];
    }
  }
}

// ------------------------------------------------------------------ add + grouped RMSNorm
// grid (groups, M), 256 threads; thread t owns [g*2048 + 4t, +4) and [g*2048 + 1024 + 4t, +4).
__global__ __launch_bounds__(256) void add_norm_k(float* __restrict__ x, int ldx, const float* __restrict__ out,
                                                  int ldo, const float* __restrict__ inj, int ldinj,
                                                  const uint16_t* __restrict__ w, float* __restrict__ n, int ldn,
                                                  int zc) {
  __shared__ float red[8];
  const int g = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
  float* xr = x + size_t(m) * ldx + g * kHidden;
  float4 a = *reinterpret_cast<const float4*>(xr + 4 * t);
  float4 b = *reinterpret_cast<const float4*>(xr + 1024 + 4 * t);
  if (out) {
    const float iv = inj[size_t(m) * ldinj + g];
    const float* o = out + size_t(m) * ldo;
    const float4 oa = *reinterpret_cast<const float4*>(o + 4 * t);
    const float4 ob = *reinterpret_cast<const float4*>(o + 1024 + 4 * t);
    a.x = a.x + oa.x * iv; a.y = a.y + oa.y * iv; a.z = a.z + oa.z * iv; a.w = a.w + oa.w * iv;
    b.x = b.x + ob.x * iv; b.y = b.y + ob.y * iv; b.z = b.z + ob.z * iv; b.w = b.w + ob.w * iv;
    *reinterpret_cast<float4*>(xr + 4 * t) = a;
    *reinterpret_cast<float4*>(xr + 1024 + 4 * t) = b;
  }
  const float p = ((a.x * a.x + a.y * a.y) + (a.z * a.z + a.w * a.w)) + ((b.x * b.x + b.y * b.y) + (b.z * b.z + b.w * b.w));
  const float ss = block_sum<8>(p, red);
  const float r = 1.0f / sqrtf(ss / float(kHidden) + kEps);
  const uint16_t* wg = w + g * kHidden;
  const uint2 wa = *reinterpret_cast<const uint2*>(wg + 4 * t);
  const uint2 wb = *reinterpret_cast<const uint2*>(wg + 1024 + 4 * t);
  float sa[4] = {bf2f(wa.x), bf2f_hi(wa.x), bf2f(wa.y), bf2f_hi(wa.y)};
  float sb[4] = {bf2f(wb.x), bf2f_hi(wb.x), bf2f(wb.y), bf2f_hi(wb.y)};
  if (zc) {
#pragma unroll
    for (int i = 0; i < 4; ++i) { sa[i] = 1.0f + sa[i]; sb[i] = 1.0f + sb[i]; }
  }
  float* nr = n + size_t(m) * ldn + g * kHidden;
  *reinterpret_cast<float4*>(nr + 4 * t) =
      make_float4((a.x * r) * sa[0], (a.y * r) * sa[1], (a.z * r) * sa[2], (a.w * r) * sa[3]);
  *reinterpret_cast<float4*>(nr + 1024 + 4 * t) =
      make_float4((b.x * r) * sb[0], (b.y * r) * sb[1], (b.z * r) * sb[2], (b.w * r) * sb[3]);
}

// ------------------------------------------------------------------ HC mixer (up + sigmoid + mix + inject)
// grid (2048/8, M); wave -> output i (4 up rows i + 2048 s); lane l owns k = 8l..8l+7 (K = 256).
// grid (256, cdiv(M, MT)); wave per output i; the 4 up rows (one per stream) are loaded once into registers
// and reused for the MT rows of the tile. Per-row arithmetic is independent of MT and of the tile.
template <int MT>
__global__ __launch_bounds__(256) void hc_up_mix_k(const float* __restrict__ dd, int lddd,
                                                   const uint16_t* __restrict__ up, const float* __restrict__ n,
                                                   int ldn, float* __restrict__ mixed, int ldmix,
                                                   float* __restrict__ inj_out, int M) {
  const int w = wave_id(), lane = threadIdx.x & 31;
  const int i = blockIdx.x * 8 + w;
  uint4 wv[kHc];
#pragma unroll
  for (int s = 0; s < kHc; ++s)
    wv[s] = *reinterpret_cast<const uint4*>(up + size_t(s * kHidden + i) * kHcLow + 8 * lane);
  const int m0 = blockIdx.y * MT;
  for (int mm = 0; mm < MT; ++mm) {
    const int m = m0 + mm;
    if (m >= M) break;
    const float* d = dd + size_t(m) * lddd;
    const float4 d0 = *reinterpret_cast<const float4*>(d + 8 * lane);
    const float4 d1 = *reinterpret_cast<const float4*>(d + 8 * lane + 4);
    const float4 a0 = make_float4(siluf_(d0.x / 4.0f), siluf_(d0.y / 4.0f), siluf_(d0.z / 4.0f), siluf_(d0.w / 4.0f));
    const float4 a1 = make_float4(siluf_(d1.x / 4.0f), siluf_(d1.y / 4.0f), siluf_(d1.z / 4.0f), siluf_(d1.w / 4.0f));
    float t[kHc];
#pragma unroll
    for (int s = 0; s < kHc; ++s) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      fma8_bf16(wv[s], a0, a1, acc);
      t[s] = sum4(acc);
    }
    wave_sum_n<kHc>(t);
    if (lane == 0) {
      const float* nr = n + size_t(m) * ldn;
      float s = sigmoidf_(t[0]) * nr[i];
      s = s + sigmoidf_(t[1]) * nr[kHidden + i];
      s = s + sigmoidf_(t[2]) * nr[2 * kHidden + i];
      s = s + sigmoidf_(t[3]) * nr[3 * kHidden + i];
      mixed[size_t(m) * ldmix + i] = s / float(kHc);
    }
    if (inj_out && blockIdx.x == 0 && threadIdx.x < kHc)
      inj_out[m * kHc + threadIdx.x] = 2.0f * sigmoidf_(d[kHcLow + threadIdx.x] / float(kHc));
  }
}

// M > 8: silu(dd[m][k] / 4) once per row (the per-output mixer above recomputes it for each of the 2048
// outputs); same expression, so the mixer below is bit-identical to hc_up_mix_k.
__global__ __launch_bounds__(256) void hc_act_k(const float* __restrict__ dd, int lddd, float* __restrict__ A) {
  const int m = blockIdx.x, k = threadIdx.x;
  A[size_t(m) * kHcLow + k] = siluf_(dd[size_t(m) * lddd + k] / 4.0f);
}
template <int MT>
__global__ __launch_bounds__(256) void hc_up_mix_pre_k(const float* __restrict__ dd, int lddd,
                                                       const float* __restrict__ A, const uint16_t* __restrict__ up,
                                                       const float* __restrict__ n, int ldn, float* __restrict__ mixed,
                                                       int ldmix, float* __restrict__ inj_out, int M) {
  const int w = wave_id(), lane = threadIdx.x & 31;
  const int i = blockIdx.x * 8 + w;
  uint4 wv[kHc];
#pragma unroll
  for (int s = 0; s < kHc; ++s)
    wv[s] = *reinterpret_cast<const uint4*>(up + size_t(s * kHidden + i) * kHcLow + 8 * lane);
  const int m0 = blockIdx.y * MT;
  for (int mm = 0; mm < MT; ++mm) {
    const int m = m0 + mm;
    if (m >= M) break;
    const float4 a0 = *reinterpret_cast<const float4*>(A + size_t(m) * kHcLow + 8 * lane);
    const float4 a1 = *reinterpret_cast<const float4*>(A + size_t(m) * kHcLow + 8 * lane + 4);
    float t[kHc];
#pragma unroll
    for (int s = 0; s < kHc; ++s) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      fma8_bf16(wv[s], a0, a1, acc);
      t[s] = sum4(acc);
    }
    wave_sum_n<kHc>(t);
    if (lane == 0) {
      const float* nr = n + size_t(m) * ldn;
      float s = sigmoidf_(t[0]) * nr[i];
      s = s + sigmoidf_(t[1]) * nr[kHidden + i];
      s = s + sigmoidf_(t[2]) * nr[2 * kHidden + i];
      s = s + sigmoidf_(t[3]) * nr[3 * kHidden + i];
      mixed[size_t(m) * ldmix + i] = s / float(kHc);
    }
    if (inj_out && blockIdx.x == 0 && threadIdx.x < kHc)
      inj_out[m * kHc + threadIdx.x] = 2.0f * sigmoidf_(dd[size_t(m) * lddd + kHcLow + threadIdx.x] / float(kHc));
  }
}

// Phase 5, verify rows (2 <= M <= 8): the same mixer with every row of the tile in flight at once. The previous
// row loop (hc_up_mix_pre_k<8>) serialised load -> FMA -> wave reduction -> lane-0 epilogue per row. Here the
// per-(row, stream) FMA chains are exactly fma8_bf16 + sum4 as before, the 4 x 8 wave reductions are wave_sum_n
// (each value reduced in wave_sum's fixed order), and lane m does row m's epilogue with the same expression:
// bit-identical to hc_up_mix_pre_k / hc_up_mix_k (kernel_tests: test_hc_verify).
__global__ __launch_bounds__(256) void hc_up_mix_v_k(const float* __restrict__ dd, int lddd,
                                                     const float* __restrict__ A, const uint16_t* __restrict__ up,
                                                     const float* __restrict__ n, int ldn, float* __restrict__ mixed,
                                                     int ldmix, float* __restrict__ inj_out, int M) {
  const int w = wave_id(), lane = threadIdx.x & 31;
  const int i = blockIdx.x * 8 + w;
  uint4 wv[kHc];
#pragma unroll
  for (int s = 0; s < kHc; ++s)
    wv[s] = *reinterpret_cast<const uint4*>(up + size_t(s * kHidden + i) * kHcLow + 8 * lane);
  float t[8 * kHc];
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    if (m < M) {
      const float4 a0 = *reinterpret_cast<const float4*>(A + size_t(m) * kHcLow + 8 * lane);
      const float4 a1 = *reinterpret_cast<const float4*>(A + size_t(m) * kHcLow + 8 * lane + 4);
#pragma unroll
      for (int s = 0; s < kHc; ++s) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        fma8_bf16(wv[s], a0, a1, acc);
        t[m * kHc + s] = sum4(acc);
      }
    } else {
#pragma unroll
      for (int s = 0; s < kHc; ++s) t[m * kHc + s] = 0.f;
    }
  }
  wave_sum_n<8 * kHc>(t);
  if (lane < M) {
    float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
#pragma unroll
    for (int m = 0; m < 8; ++m)
      if (m == lane) {
        t0 = t[m * kHc + 0];
        t1 = t[m * kHc + 1];
        t2 = t[m * kHc + 2];
        t3 = t[m * kHc + 3];
      }
    const int m = lane;
    const float* nr = n + size_t(m) * ldn;
    float s = sigmoidf_(t0) * nr[i];
    s = s + sigmoidf_(t1) * nr[kHidden + i];
    s = s + sigmoidf_(t2) * nr[2 * kHidden + i];
    s = s + sigmoidf_(t3) * nr[3 * kHidden + i];
    mixed[size_t(m) * ldmix + i] = s / float(kHc);
  }
  if (inj_out && blockIdx.x == 0 && threadIdx.x < kHc)
    for (int m = 0; m < M; ++m)
      inj_out[m * kHc + threadIdx.x] = 2.0f * sigmoidf_(dd[size_t(m) * lddd + kHcLow + threadIdx.x] / float(kHc));
}
bool g_hc_verify_off = false;

__global__ void embed_rows_k(const uint16_t* __restrict__ rows, float* __restrict__ x) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  const float v = bf2f(rows[size_t(m) * kHidden + i]);
#pragma unroll
  for (int s = 0; s < kHc; ++s) x[size_t(m) * kWidth + s * kHidden + i] = v;
}

__global__ void inject_rows_k(const int* __restrict__ map, int map_n, const float* __restrict__ rows, int p0,
                              float* __restrict__ x) {
  const int m = blockIdx.x, pos = p0 + m;
  if (pos >= map_n) return;
  const int r = map[pos];
  if (r < 0) return;
  for (int i = threadIdx.x; i < kHidden; i += blockDim.x) {
    const float v = rows[size_t(r) * kHidden + i];
#pragma unroll
    for (int s = 0; s < kHc; ++s) x[size_t(m) * kWidth + s * kHidden + i] = v;
  }
}

// ------------------------------------------------------------------ router
__global__ __launch_bounds__(256) void router_topk_k(const float* __restrict__ L, int ldl, int* __restrict__ ids,
                                                     float* __restrict__ wout, int* __restrict__ sid,
                                                     float* __restrict__ sw) {
  __shared__ float red[8];
  __shared__ float pr[kExperts];
  __shared__ int taken[kExperts];
  __shared__ float topv[kTopK];
  __shared__ int topi[kTopK];
  __shared__ float bv[8];
  __shared__ int bi[8];
  const int e = threadIdx.x, m = blockIdx.x;
  const float l = L[size_t(m) * ldl + e];
  const float mx = block_max<8>(l, red);
  const float ex = expf(l - mx);
  const float s = block_sum<8>(ex, red);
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
    for (int r = 0; r < kTopK; ++r) t = t + topv[r];
    int si[kTopK];
    float sv[kTopK];
    for (int r = 0; r < kTopK; ++r) {
      ids[m * kTopK + r] = topi[r];
      const float wv = topv[r] / t;
      wout[m * kTopK + r] = wv;
      int j = r;  // insertion by expert id
      while (j > 0 && si[j - 1] > topi[r]) { si[j] = si[j - 1]; sv[j] = sv[j - 1]; --j; }
      si[j] = topi[r];
      sv[j] = wv;
    }
    for (int r = 0; r < kTopK; ++r) { sid[m * kTopK + r] = si[r]; sw[m * kTopK + r] = sv[r]; }
  }
}

__global__ void silu_mul_k(const float* __restrict__ g, int ldg, const float* __restrict__ u, int ldu,
                           float* __restrict__ h, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (i < n) h[size_t(m) * n + i] = siluf_(g[size_t(m) * ldg + i]) * u[size_t(m) * ldu + i];
}

__global__ __launch_bounds__(256) void moe_combine_k(const float* __restrict__ Y, const float* __restrict__ sw,
                                                     const float* __restrict__ shared, const float* __restrict__ sg,
                                                     int ldsg, float* __restrict__ out) {
  const int j = blockIdx.x * 256 + threadIdx.x, m = blockIdx.y;
  float acc = 0.f;
#pragma unroll
  for (int e = 0; e < kTopK; ++e) acc = acc + Y[(size_t(m) * kTopK + e) * kHidden + j] * sw[m * kTopK + e];
  out[size_t(m) * kHidden + j] = acc + sigmoidf_(sg[size_t(m) * ldsg]) * shared[size_t(m) * kHidden + j];
}

// ------------------------------------------------------------------ PLE
__global__ void ple_decode_k(const uint8_t* __restrict__ raw, float scale, float* __restrict__ emb) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  emb[size_t(m) * kHidden + i] = e4m3(raw[size_t(m) * kHidden + i]) * scale;
}
// grid (4 streams, M)
__global__ __launch_bounds__(256) void ple_gate_k(const float* __restrict__ key, const float* __restrict__ qry,
                                                  const float* __restrict__ val, float* __restrict__ gv) {
  __shared__ float red[8];
  const int s = blockIdx.x, m = blockIdx.y, t = threadIdx.x;
  const float* k = key + size_t(m) * kWidth + s * kHidden;
  const float* q = qry + size_t(m) * kWidth + s * kHidden;
  const float4 ka = *reinterpret_cast<const float4*>(k + 4 * t), kb = *reinterpret_cast<const float4*>(k + 1024 + 4 * t);
  const float4 qa = *reinterpret_cast<const float4*>(q + 4 * t), qb = *reinterpret_cast<const float4*>(q + 1024 + 4 * t);
  const float p = ((ka.x * qa.x + ka.y * qa.y) + (ka.z * qa.z + ka.w * qa.w)) +
                  ((kb.x * qb.x + kb.y * qb.y) + (kb.z * qb.z + kb.w * qb.w));
  float g = block_sum<8>(p, red) / 45.254833995939045f;  // sqrt(2048)
  const float sgn = g > 0.f ? 1.f : (g < 0.f ? -1.f : 0.f);
  g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
  const float sig = sigmoidf_(g);
  const float* v = val + size_t(m) * kHidden;
  float* o = gv + size_t(m) * kWidth + s * kHidden;
  for (int i = t; i < kHidden; i += 256) o[i] = sig * v[i];
}
// thread per channel; tokens in order; state [9][8192]
__global__ void ple_conv_add_k(const float* __restrict__ gvn, const float* st, float* st_out,
                               const uint16_t* __restrict__ w, const float* __restrict__ gv, float* __restrict__ x,
                               int M) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  float hist[kPleState];
#pragma unroll
  for (int t = 0; t < kPleState; ++t) hist[t] = st[t * kWidth + c];
  const float w0 = bf2f(w[c * 4 + 0]), w1 = bf2f(w[c * 4 + 1]), w2 = bf2f(w[c * 4 + 2]), w3 = bf2f(w[c * 4 + 3]);
  for (int m = 0; m < M; ++m) {
    const float cur = gvn[size_t(m) * kWidth + c];
    float acc = 0.f;
    acc = acc + w0 * hist[0];
    acc = acc + w1 * hist[3];
    acc = acc + w2 * hist[6];
    acc = acc + w3 * cur;
    const float o = gv[size_t(m) * kWidth + c] + siluf_(acc);
    x[size_t(m) * kWidth + c] = x[size_t(m) * kWidth + c] + o;
#pragma unroll
    for (int t = 0; t < kPleState - 1; ++t) hist[t] = hist[t + 1];
    hist[kPleState - 1] = cur;
  }
#pragma unroll
  for (int t = 0; t < kPleState; ++t) st_out[t * kWidth + c] = hist[t];
}
// The PLE conv state after the first a of the rows of a ple_conv_add call: the last 9 of [st(9), gvn rows 0..a-1]
// (pure copies; the state holds input values only).
__global__ void ple_state_roll_k(const float* __restrict__ st, const float* __restrict__ gvn, float* __restrict__ st_out,
                                 int a) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  float hist[kPleState];
#pragma unroll
  for (int t = 0; t < kPleState; ++t) hist[t] = st[t * kWidth + c];
  for (int m = 0; m < a; ++m) {
    const float cur = gvn[size_t(m) * kWidth + c];
#pragma unroll
    for (int t = 0; t < kPleState - 1; ++t) hist[t] = hist[t + 1];
    hist[kPleState - 1] = cur;
  }
#pragma unroll
  for (int t = 0; t < kPleState; ++t) st_out[t * kWidth + c] = hist[t];
}
// mean of the 4 residual streams: out[m][i] = (((x0 + x1) + x2) + x3) / 4
__global__ void tap_mean_k(const float* __restrict__ x, int ldx, float* __restrict__ out, int ldo) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  const float* r = x + size_t(m) * ldx;
  out[size_t(m) * ldo + i] = (((r[i] + r[kHidden + i]) + r[2 * kHidden + i]) + r[3 * kHidden + i]) * 0.25f;
}

}  // namespace

// ================================================================== launchers
void gemv(const Gemv& g, int M, hipStream_t s) {
  if (M <= 0) return;
  if (g.K % 256 != 0) fail("gemv: K must be a multiple of 256");
  GemvK a{};
  int blk = 0;
  for (int i = 0; i < g.nseg; ++i) {
    a.seg[i] = g.seg[i];
    a.blk0[i] = blk;
    blk += cdiv(g.seg[i].N, 8);
  }
  for (int i = g.nseg; i <= kMaxSegs; ++i) a.blk0[i] = blk;
  a.nseg = g.nseg;
  a.K = g.K;
  a.ldx = g.ldx;
  a.M = M;
  a.X = g.X;
  if (M == 1) gemv_k<1, 4><<<dim3(blk, 1), 256, 0, s>>>(a);
  else if (M == 2) gemv_k<2, 4><<<dim3(blk, 1), 256, 0, s>>>(a);
  else if (M <= 4) gemv_k<4, 2><<<dim3(blk, 1), 256, 0, s>>>(a);
  else if (M <= 8 || g_gemm_tile_off) gemv_k<8, 2><<<dim3(blk, cdiv(M, 8)), 256, 0, s>>>(a);  // verify rows
  else {  // prefill: LDS-staged 8-row x 32-output tiles (same per-row arithmetic)
    constexpr int NT = 4;
    int tb = 0;
    for (int i = 0; i < g.nseg; ++i) {
      a.blk0[i] = tb;
      tb += cdiv(g.seg[i].N, 8 * NT);
    }
    for (int i = g.nseg; i <= kMaxSegs; ++i) a.blk0[i] = tb;
    gemm_tile_k<NT><<<dim3(cdiv(M, 8), tb), 256, 0, s>>>(a);
  }
}
void set_gemm_tile(bool on) { g_gemm_tile_off = !on; }
void set_hc_verify(bool on) { g_hc_verify_off = !on; }

void add_norm(float* x, int ldx, const float* out, int ldo, const float* inj, int ldinj, const bf16* w, float* n,
              int ldn, int groups, bool zc, int M, hipStream_t s) {
  if (M <= 0) return;
  add_norm_k<<<dim3(groups, M), 256, 0, s>>>(x, ldx, out, ldo, inj, ldinj, w, n, ldn, zc ? 1 : 0);
}
void hc_up_mix(const float* dd, int lddd, const bf16* up, const float* n, int ldn, float* mixed, int ldmix,
               float* inj_out, int M, hipStream_t s, float* act) {
  if (M <= 0) return;
  if (M > 1 && act) {  // Phase 4: also for verify rows (2..8); identical expression, bit-identical (kernel_tests)
    hc_act_k<<<M, kHcLow, 0, s>>>(dd, lddd, act);
    if (M > 8)
      hc_up_mix_pre_k<16><<<dim3(kHidden / 8, cdiv(M, 16)), 256, 0, s>>>(dd, lddd, act, up, n, ldn, mixed, ldmix,
                                                                           inj_out, M);
    else if (!g_hc_verify_off)
      hc_up_mix_v_k<<<dim3(kHidden / 8, 1), 256, 0, s>>>(dd, lddd, act, up, n, ldn, mixed, ldmix, inj_out, M);
    else
      hc_up_mix_pre_k<8><<<dim3(kHidden / 8, 1), 256, 0, s>>>(dd, lddd, act, up, n, ldn, mixed, ldmix, inj_out, M);
    return;
  }
  if (M == 1) hc_up_mix_k<1><<<dim3(kHidden / 8, 1), 256, 0, s>>>(dd, lddd, up, n, ldn, mixed, ldmix, inj_out, M);
  else hc_up_mix_k<8><<<dim3(kHidden / 8, cdiv(M, 8)), 256, 0, s>>>(dd, lddd, up, n, ldn, mixed, ldmix, inj_out, M);
}
void embed_rows(const bf16* rows, float* x, int M, hipStream_t s) {
  embed_rows_k<<<dim3(kHidden / 256, M), 256, 0, s>>>(rows, x);
}
void inject_rows(const int* map, int map_n, const float* rows, int p0, float* x, int M, hipStream_t s) {
  if (map && p0 < map_n) inject_rows_k<<<M, 256, 0, s>>>(map, map_n, rows, p0, x);
}
void router_topk(const float* L, int ldl, int M, int* ids, float* w, int* sid, float* sw, hipStream_t s) {
  router_topk_k<<<M, kExperts, 0, s>>>(L, ldl, ids, w, sid, sw);
}
void silu_mul(const float* g, int ldg, const float* u, int ldu, float* h, int n, int M, hipStream_t s) {
  silu_mul_k<<<dim3(cdiv(n, 256), M), 256, 0, s>>>(g, ldg, u, ldu, h, n);
}
void moe_combine(const float* Y, const float* sw, const float* shared, const float* sg, int ldsg, float* out, int M,
                 hipStream_t s) {
  moe_combine_k<<<dim3(kHidden / 256, M), 256, 0, s>>>(Y, sw, shared, sg, ldsg, out);
}
void ple_decode(const uint8_t* raw, float scale, float* emb, int M, hipStream_t s) {
  ple_decode_k<<<dim3(kHidden / 256, M), 256, 0, s>>>(raw, scale, emb);
}
void ple_gate(const float* key, const float* query, const float* value, float* gv, int M, hipStream_t s) {
  ple_gate_k<<<dim3(kHc, M), 256, 0, s>>>(key, query, value, gv);
}
void ple_conv_add(const float* gvn, float* state, const bf16* w, const float* gv, float* x, int M, hipStream_t s,
                  float* state_out) {
  ple_conv_add_k<<<kWidth / 256, 256, 0, s>>>(gvn, state, state_out ? state_out : state, w, gv, x, M);
}
void ple_state_roll(const float* state, const float* gvn, float* state_out, int a, hipStream_t s) {
  ple_state_roll_k<<<kWidth / 256, 256, 0, s>>>(state, gvn, state_out, a);
}
void tap_mean(const float* x, int ldx, float* out, int ldo, int M, hipStream_t s) {
  if (M > 0) tap_mean_k<<<dim3(kHidden / 256, M), 256, 0, s>>>(x, ldx, out, ldo);
}

}  // namespace qsr::k
