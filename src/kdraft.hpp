// Phase-4 draft-model kernels (DFlash2 block drafter, native MTP layer helpers). All weights are the exact
// BF16 checkpoint values widened to FP32 in registers; activations FP32; DFlash2 context K/V stored BF16.
// These kernels only ever produce DRAFT tokens: the verify forward of the target decides every emitted token,
// so their numerics affect acceptance (speed), never output. They are still deterministic.
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

#include "kernels.hpp"

namespace qsr::k {

// y[r][i] = (x[r][i] * rsqrt(mean(x[r]^2) + eps)) * (zc ? 1 + w[i] : w[i]),  i < n (one block per row)
void rms_rows(const float* x, int ldx, const bf16* w, float* y, int ldy, int n, int rows, bool zc, float eps,
              hipStream_t s);

// DFlash2 grouped dynamic convolution over the block rows (kernel 2, groups of 16 channels), torch reference
// tools/dflash2/dflash2_ref.py Drafter.conv:
//   c[r][i] = sum_{o=0,1} base[o][i] * v_o + dyn[r][off + o*128 + i/16] * v_o,  v_o = x[r-o][i] (0 above row 0)
//   out[r][i] = (resid ? resid[r][i] : 0) + c[r][i]   (out must not alias x)
void df2_conv(const float* x, const float* dyn, int lddyn, int dyn_off, const bf16* base /*[2][2048]*/,
              const float* resid, float* out, int rows, hipStream_t s);
// per-head RMSNorm (direct weight, 128 dims) + full-dim NeoX RoPE (theta 1e7) at position pos0 + row:
// in[r][h][d] (row stride ld_in), out[r][h][d] (row stride ld_out). grid (heads, rows)
void df2_norm_rope(const float* in, int ld_in, const bf16* w, int heads, int pos0, float* out, int ld_out, int rows,
                   hipStream_t s);
// context K/V rows -> BF16 ring: kv[r] = [k 2x128 | v 2x128] (ld 512); k: norm (k_norm) + RoPE at pos0 + r
void df2_ctx_kv(const float* kv, const bf16* knorm, int pos0, int n, bf16* ring_k, bf16* ring_v, int ring,
                hipStream_t s);
// block attention: 8 rows at positions s..s+7, 16 query heads over 2 KV heads (128 dims). Row r attends to
// context positions [max(0, s + r - win + 1), s - 1] (BF16 ring, slot = pos % ring) and to all 8 block rows
// (kb / vb FP32 [8][2][128], row strides ldk / ldv). Scale 128^-0.5.
void df2_attention(const float* q /*[8][16][128]*/, const float* kb, int ldk, const float* vb, int ldv,
                   const bf16* ring_k, const bf16* ring_v, int ring, int s, int win, float* out /*[8][2048]*/,
                   hipStream_t s_, bool causal = false);  // causal: block row r sees block rows <= r only
// rows of BF16 values (host-visible or device) -> FP32
void bf16_rows_to_f32(const bf16* src, float* dst, int n, hipStream_t s);

// top-K (K <= 16) per row of logits [rows][n] (ld): values descending, ties -> lower index.
// scratch: >= rows * cdiv(n, 4096) * 16 * 8 bytes
constexpr int kTopKMax = 16;
size_t topk_scratch_bytes(int rows, int n);
void topk_rows(const float* logits, int ld, int n, int rows, int K, void* scratch, float* vals, int* idx,
               hipStream_t s);
// DFlash2 candidate-selector walk (DFlash2DraftModel candidate_selector; torch reference dflash2_ref.py):
//   pred = anchor; for i < k: sc[c] = vals[i][c] + B[idx[i][c]] . (A[pred] * hp[i]); j = argmax (first);
//   out[i] = pred = idx[i][j]
void df2_select(const float* hp /*[k][256]*/, const float* vals, const int* idx /*[k][16]*/, const bf16* A,
                const bf16* B, int anchor, int k, int* out, hipStream_t s);

// MTP helpers
// R[m][s*2048 + i] = h[m][s*2048 + i] + e[m][i]
void add_bcast_streams(const float* h, const float* e, float* R, int M, hipStream_t s);
// BF16 routed experts of the MTP layer, expert e = sid[m*8 + slot] (device):
//   H[m*8+slot][r] = silu(gate_r . x_m) * (up_r . x_m), gate rows 0..511 / up rows 512..1023 of Wgu[e] (1024x2048)
//   Y[m*8+slot][j] = down_j . H[m*8+slot], Wd[e] (2048x512)
void bf16_moe_gateup(const int* sid, const bf16* Wgu, const float* X, float* H, int M, hipStream_t s);
void bf16_moe_down(const int* sid, const bf16* Wd, const float* H, float* Y, int M, hipStream_t s);

}  // namespace qsr::k
