// Phase-1 baseline kernels (gfx1200, wave32): FP32 activations, weights decoded exactly in registers
// (BF16 -> FP32, NVFP4 = e2m1 * e4m3 * scale_2, FP8-E4M3 PLE rows), FP32 accumulation with
// hierarchical (pairwise-in-chunk + per-lane + wave-tree) summation. Simple and obviously correct;
// Phase 2 replaces them behind this API. All launches go to the stream given.
#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

namespace qsr::k {

using bf16 = uint16_t;

// ---- generic
void embed_repeat(const bf16* row, float* x, hipStream_t s);                              // x[8192] = 4 x row
void gemv_bf16(const bf16* W, const float* x, float* y, int N, int K, hipStream_t s);     // y = W[N,K] x
// y = rmsnorm(x) per group of D (groups blocks); scale = (1 + w) if zero_centred else w
void rmsnorm(const float* x, const bf16* w, float* y, int groups, int D, bool zero_centred, hipStream_t s);

// ---- hyper-connections (Qwen4ExpTextGatedResidual)
void silu_div(float* x, int n, float div, hipStream_t s);  // x = silu(x / div)
void sigmoid_inplace(float* x, int n, hipStream_t s);
void hc_mix(const float* m, const float* nrm, float* mixed, hipStream_t s);  // mean_s m*n  (2048)
void hc_inject_weights(float* inj4, hipStream_t s);                          // inj = 2 sigmoid(inj / 4)
void hc_add(float* x, const float* out, const float* inj4, hipStream_t s);   // x[s][i] += out[i] * inj[s]
void add_inplace(float* x, const float* y, int n, hipStream_t s);           // x += y

// ---- Gated DeltaNet
void gdn_conv(const float* in, float* state3, const bf16* w, float* out, hipStream_t s);  // causal k=4 + silu
void gdn_prep(float* qkv, const float* a, const float* b, const bf16* A_log, const bf16* dt_bias, float* g,
              float* beta, hipStream_t s);  // l2norm(q,k), q /= sqrt(128); beta, g
void gdn_recurrent(float* S, const float* qkv, const float* g, const float* beta, float* out, hipStream_t s);
void gdn_gated_norm(const float* core, const float* z, const bf16* w, float* out, hipStream_t s);

// ---- QSA (+ indexer). cos/sin tables: [max_ctx][32] FP32.
void idx_prep(const float* qk, const bf16* q_ln, const bf16* k_ln, const float* cos_t, const float* sin_t, int pos,
              float* iq, bf16* rawk, bf16* bk, hipStream_t s);
void idx_select(const float* iq, const bf16* bk, int pos, float* scores, int* tok_list, int* n_tok, hipStream_t s);
void qsa_q_prep(const float* qg, const bf16* q_norm, const float* cos_t, const float* sin_t, int pos, float* q,
                float* gate, hipStream_t s);
void qsa_kv_prep(const float* kraw, const float* vraw, const bf16* k_norm, const float* cos_t, const float* sin_t,
                 int pos, bf16* Kc, bf16* Vc, hipStream_t s);
void qsa_attn(const float* q, const bf16* Kc, const bf16* Vc, const int* tok_list, int n_tok_max, const int* n_tok,
              const float* gate, float* out, hipStream_t s);

// ---- MoE
void router_topk(const float* logits, int* ids, float* w, hipStream_t s);  // softmax -> top-8 -> renorm
struct MoeArgs {
  const uint8_t* rec[8];  // expert records (device), already sorted by expert id
  float w[8];
};
void moe_experts(const MoeArgs& a, const float* x, float* h /*[8][512]*/, float* y /*[8][2048]*/, hipStream_t s);
void moe_combine(const float* y, MoeArgs a, const float* shared, const float* sgate, float* out, hipStream_t s);
void silu_mul(const float* g, const float* u, float* h, int n, hipStream_t s);  // h = silu(g) * u

// ---- PLE
void ple_decode(const uint8_t* raw /*16x128 FP8*/, float scale, float* emb, hipStream_t s);
void ple_gate(const float* key, const float* query, const float* value, float* gv, hipStream_t s);
void ple_conv(const float* gvn, float* state9, const bf16* w, const float* gv, float* out, hipStream_t s);

}  // namespace qsr::k
