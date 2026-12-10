// Phase-2 kernels for gfx1200 (wave32). All activations FP32; weights decoded exactly in registers
// (BF16 -> FP32; NVFP4 w = (e2m1 * e4m3(scale)) * weight_scale_2; FP8-E4M3 PLE rows).
//
// Multi-row contract (ARCHITECTURE_LOCK §2 corollaries): every kernel takes M rows (tokens) and computes
// each row with arithmetic that depends only on that row's inputs and on a reduction order fixed by the
// reduced index. Processing rows together (verify M <= 8, prefill chunks) is therefore bit-identical to
// processing them one at a time. tests/kernel_tests.cpp proves this per kernel class (memcmp).
//
// Activations are row-major [M][ld]. All launches go to the given stream.
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace qsr::k {

using bf16 = uint16_t;

// ------------------------------------------------------------------ dense BF16 GEMV / small-M GEMM
// Y_seg[m][n] = sum_k W_seg[n][k] X[m][k] for every segment (segments share X and K).
// Order per (row m, output n): lane l owns k = 8l + 256i; 4 FMA chains (fma8_bf16) over i ascending,
// sum4, wave butterfly. K % 256 == 0.
constexpr int kMaxSegs = 5;
struct GemvSeg {
  const bf16* W;  // [N][K]
  float* Y;       // output column 0 of this segment (row stride ldy)
  int N;
  int ldy;
};
struct Gemv {
  GemvSeg seg[kMaxSegs];
  int nseg = 0;
  int K = 0;
  const float* X = nullptr;
  int ldx = 0;
  void add(const bf16* W, float* Y, int N, int ldy) {
    if (nseg >= kMaxSegs) throw std::runtime_error("Gemv: too many segments");
    seg[nseg++] = GemvSeg{W, Y, N, ldy};
  }
};
void gemv(const Gemv& g, int M, hipStream_t s);
// M > 8 uses an LDS-staged 8-row x 32-output tile with the identical per-(row, output) arithmetic. Test/bench
// switch: set_gemm_tile(false) routes M > 8 through the Phase-2 8-row GEMV tiles instead.
void set_gemm_tile(bool on);
// Phase 5 verify-row kernels (bit-identical to the Phase-4 ones; switches for tests / benchmarks only)
void set_hc_verify(bool on);        // hc_up_mix_v_k for 2 <= M <= 8
void set_gdn_verify(bool on);       // gdn_rec_v_k for M >= min (Phase-4 gdn_rec_k otherwise)
void set_gdn_verify_min(int m);     // default 1

// ------------------------------------------------------------------ hyper-connections
// x[m][8192] (optionally) += out[m][i] * inj[m][s] (stream s = i / 2048), written back to x;
// then n[m] = grouped RMSNorm(x[m]) with scale (1 + w) (zero_centred) or w.
// out == nullptr: no add. Also used for the PLE norms (x = any [M][groups*2048] tensor, n may alias x
// only when out == nullptr).
void add_norm(float* x, int ldx, const float* out, int ldo, const float* inj, int ldinj, const bf16* w, float* n,
              int ldn, int groups, bool zero_centred, int M, hipStream_t s);
// HC low-rank mixer: d = dd[m][0..255] (= down(n)), dd[m][256..259] = inject(n) (if inj_out != nullptr).
// m_s = sigmoid(up_s . silu(d / 4)); mixed[m][i] = (((m0 n0 + m1 n1) + m2 n2) + m3 n3) / 4;
// inj_out[m][s] = 2 sigmoid(dd[m][256+s] / 4).
// act (optional, [M][256] scratch): for M > 8, silu(d / 4) is computed once per row into act and the mixer reads
// it (bit-identical to the per-output recomputation).
void hc_up_mix(const float* dd, int lddd, const bf16* up, const float* n, int ldn, float* mixed, int ldmix,
               float* inj_out, int M, hipStream_t s, float* act = nullptr);
void embed_rows(const bf16* rows /*[M][2048]*/, float* x /*[M][8192]*/, int M, hipStream_t s);
// Phase 5 embedding injection (vision sidecar): rows m whose position p0 + m < map_n has map[p0 + m] = r >= 0 get
// x[m][s][i] = rows[r][i] (FP32) in all 4 streams, replacing the token embedding (the reference's masked_scatter).
void inject_rows(const int* map, int map_n, const float* rows /*[n][2048]*/, int p0, float* x, int M, hipStream_t s);

// ------------------------------------------------------------------ Gated DeltaNet
// P[m] = [qkv 8192 | z 4096 | b 32 | a 32] (ld = ldp). Conv over the M tokens in order (state[8192][3]).
// state_out (optional): the final state is written there instead of in place (the input state is only read;
// Phase-4 verify ping-pong). Arithmetic is identical either way.
void gdn_conv(const float* P, int ldp, float* state, const bf16* w, float* C /*[M][8192]*/, int M, hipStream_t s,
              float* state_out = nullptr);
// Recurrent gated delta rule over the M tokens in order (S [32][128][128] FP32 in/out) + gated RMSNorm.
void gdn_recurrent(const float* C, const float* P, int ldp, float* S, const bf16* A_log, const bf16* dt_bias,
                   const bf16* norm_w, float* Y /*[M][4096]*/, int M, hipStream_t s, float* S_out = nullptr);

// ------------------------------------------------------------------ QSA + indexer
// Unit = one layer's 4-token block: K [4 tok][2 kvh][256] BF16 (4096 B) then V (4096 B) = 8 KiB.
constexpr int kUnitBytes = 8192;
void set_rope_inv_freq(const float* inv32);  // host -> device constant (once)
struct QsaFrontier {  // one QSA layer's frontier ring (VRAM)
  uint8_t* units;  // [fcap_units][8 KiB]
  bf16* rawk;      // [fcap_units * 4][128] raw indexer keys (BF16)
  bf16* bk;        // [fcap_units][128] block keys of blocks completed inside the frontier
  int fcap_units;  // power of two
  // Phase 5 multimodal RoPE (vision prompts only; nullptr = text positions, the Phase-4 path): rotary position of
  // token pos is (t, h, w) = rpos[3 pos ..] for pos < rpos_n, else pos + rpos_delta on all three axes. The 32
  // rotary frequencies are interleaved T/H/W as the reference (mrope_section [11, 11, 10]: f % 3 == 1 -> H,
  // f % 3 == 2 && f < 30 -> W, else T). For text tokens t = h = w, so the rotation equals the 1-D one.
  const int* rpos = nullptr;
  int rpos_n = 0;
  int rpos_delta = 0;
};
// P[m] = [q+gate 8192 | k 512 | v 512 | idx_qk 640] (ld = ldp); row m is at position pos0 + m.
// q[m][16][256] (q_norm + RoPE), gate[m][4096], iq[m][4][128] (q_layernorm + RoPE), and K/V/raw key of the
// new tokens into the frontier ring.
void qsa_prep(const float* P, int ldp, const bf16* q_norm, const bf16* k_norm, const bf16* idx_qln, int pos0, int M,
              float* q, float* gate, float* iq, QsaFrontier f, hipStream_t s);
// block keys of blocks b0 .. b0+nblk-1 (all inside the frontier): BF16(mean of 4 raw keys) -> k_layernorm ->
// RoPE at 4b -> BF16 into f.bk.
void idx_blockkey(const bf16* idx_kln, int b0, int nblk, QsaFrontier f, hipStream_t s);
// scores[m][b] = sum_h relu(iq[m][h] . key_b) / sqrt(128) for b < nb(m) = (pos0+m+1)/4, only for rows with
// nb(m) > 512. key_b = bk_commit[b] (b < nb_commit) else f.bk[b % fcap].
void idx_scores(const float* iq, const bf16* bk_commit, int nb_commit, QsaFrontier f, int pos0, int M, float* scores,
                int ld_scores, hipStream_t s);
// exact top-512 (higher score first, ties -> lower block index); sel[m][0..511] ascending. Rows with
// nb <= 512 are skipped (dense).
void idx_select(const float* scores, int ld_scores, int pos0, int M, int* sel /*[M][512]*/, hipStream_t s);

// Attention over a staging buffer. Row m: nsel blocks at staging units list[m][0..nsel-1] (ascending block
// order) then tail_cnt tokens of staging unit tail_unit. Key index i (0..n-1) fixes all arithmetic.
struct AttnRow {
  int nsel, tail_unit, tail_cnt, pad;
};
constexpr int kAttnChunk = 256;
constexpr int kMaxAttnKeys = 512 * 4 + 3;
constexpr int kMaxAttnChunks = (kMaxAttnKeys + kAttnChunk - 1) / kAttnChunk;  // 9
struct AttnScratch {  // sized for `rows` rows
  float* S;    // [rows][16][kMaxAttnChunks * 256]
  float* mx;   // [rows][16][kMaxAttnChunks]
  float* sum;  // [rows][16][kMaxAttnChunks]
  float* O;    // [rows][16][kMaxAttnChunks][256]
};
void qsa_attention(const float* q, const float* gate, const uint8_t* staging, const AttnRow* rows, const int* lists,
                   int ld_list, int M, int max_keys, AttnScratch sc, float* out /*[M][4096]*/, hipStream_t s);
// Device-side staging for single rows (decode M = 1 path): staging unit i <- block (sel ? sel[i] : i) for
// i < nsel, unit nsel <- tail block; writes AttnRow + identity list. Source of block b: b < nb_commit ->
// hot ? hot + hot_slot[b] * 8K : flat + b * 8K; else frontier unit b % fcap.
void gather_single(const int* sel, int pos, const uint8_t* flat, const uint8_t* hot, const int* hot_slot,
                   int nb_commit, QsaFrontier f, uint8_t* staging, AttnRow* row, int* list, hipStream_t s);
// Copy n units (8 KiB each) src[i] -> dst[i] (n <= 256 per call).
constexpr int kMaxCopyUnits = 256;
struct UnitCopy {
  const uint8_t* src[kMaxCopyUnits];
  uint8_t* dst[kMaxCopyUnits];
};
void copy_units(const UnitCopy& c, int n, hipStream_t s);
// Byte copy by a kernel (16 blocks x 256 threads, 16-B vectors; dst/src 16-B aligned, bytes % 16 == 0). Used for
// expert-slot fills from pinned host memory: as fast as hipMemcpyAsync (48.4 vs 46.3 GB/s measured; 16 blocks keep
// prefill within 2 % of the DMA path, 32 blocks cost 5 %) and, unlike
// hipMemcpyAsync on ROCm 7.1, it does not leak ~0.3-2.6 KB of host heap per call (docs/phase3_report.md).
void copy_bytes(void* dst, const void* src, size_t bytes, hipStream_t s);
// base[idx[i]] = val[i] for i < n (n <= 256 per call); used for the device copy of the hot-slot table.
struct IntScatter {
  int idx[256];
  int val[256];
};
void scatter_ints(int* base, const IntScatter& sc, int n, hipStream_t s);

// ------------------------------------------------------------------ MoE
// Router softmax (FP32) -> top-8 (ties -> lower id) -> renormalised. ids/w in rank order; sid/sw sorted by
// expert id (the combination order). logits row m at L + m*ldl.
void router_topk(const float* L, int ldl, int M, int* ids, float* w, int* sid, float* sw, hipStream_t s);
void silu_mul(const float* g, int ldg, const float* u, int ldu, float* h /*[M][n]*/, int n, int M, hipStream_t s);
// Unique-expert work items. members[first .. first+count) = row * 8 + slot (slot = position in the row's
// id-sorted list). Expert record layout: expert_pack.hpp.
struct MoeItem {
  const uint8_t* rec;
  int first, count;
};
// H[row*8+slot][r] = silu(gate_r . x_row) * (up_r . x_row), x_row = X[row] (ld ldx).
void moe_gateup(const MoeItem* items, int nitems, const int* members, int max_count, const float* X, int ldx,
                float* H, hipStream_t s);
// Y[row*8+slot][j] = down_j . H[row*8+slot]
void moe_down(const MoeItem* items, int nitems, const int* members, int max_count, const float* H, float* Y,
              hipStream_t s);
// out[m][j] = sum over slots (ascending expert id) sw*Y + sigmoid(sg[m]) * shared[m][j]
void moe_combine(const float* Y, const float* sw, const float* shared, const float* sg, int ldsg, float* out, int M,
                 hipStream_t s);

// ------------------------------------------------------------------ PLE (layer index 1)
void ple_decode(const uint8_t* raw /*[M][16*128]*/, float scale, float* emb /*[M][2048]*/, int M, hipStream_t s);
// gv[m][s][i] = sigmoid(signed_sqrt(key[m][s] . query[m][s] / sqrt(2048))) * value[m][i]
void ple_gate(const float* key, const float* query, const float* value, float* gv, int M, hipStream_t s);
// dilated (3) depthwise conv k=4 over [state(9), gvn] + silu, tokens in order; x[m] += gv + conv
void ple_conv_add(const float* gvn, float* state, const bf16* w, const float* gv, float* x, int M, hipStream_t s,
                  float* state_out = nullptr);
// state after the first a rows of a ple_conv_add over gvn (pure copies): last 9 of [state, gvn[0..a-1]]
void ple_state_roll(const float* state, const float* gvn, float* state_out, int a, hipStream_t s);
// Phase-4 DFlash2 taps: out[m][0..2047] = mean of the 4 streams of x[m] (ld ldx), out row stride ldo
void tap_mean(const float* x, int ldx, float* out, int ldo, int M, hipStream_t s);

}  // namespace qsr::k
