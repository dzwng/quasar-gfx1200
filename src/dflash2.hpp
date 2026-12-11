// DFlash2 block drafter ($MODEL/dflash2: 5 GQA layers, block 8, sliding window 2048), exact BF16 weights in
// VRAM, context K/V BF16 (ring of 2048 positions = the window). Semantics: z-lab DFlash2DraftModel as ported in
// qwen-3.8-flash-next/upstream/tools/dflash2/dflash2_ref.py (dims from OUR checkpoint).
//   context row j (target position j): f = taps_j (mean of the 4 residual streams after layers 19/23/27/31/35)
//     h = RMSNorm_hidden_norm(fc(f)); per layer: K_j = RoPE_j(k_norm(k_proj(h))), V_j = v_proj(h)  -> ring
//   block at s (anchor = last emitted token, not yet in the target): rows s..s+7 = embed(anchor), embed(mask)x7;
//     5 layers of [RMSNorm, dynamic grouped conv, GQA attention over ctx [s+r-2047, s) + the 8 block rows,
//     o_proj, conv, residual; RMSNorm, conv, SwiGLU MLP, conv, residual]; final RMSNorm; rows 1..k -> target
//     lm_head -> top-16 -> candidate-selector walk (codebooks) -> k drafts.
#pragma once
#include <vector>

#include "drafter.hpp"

namespace qsr {

class Dflash2 : public Drafter {
 public:
  explicit Dflash2(Engine& e);  // call from EngineConfig::before_cache
  ~Dflash2() override;
  const char* name() const override { return "dflash2"; }
  void prefill_chunk(Engine& e, const int* prompt, int n_prompt, int p0, int M) override;
  void step(Engine& e, int p0, int a, const int* toks, int anchor, int k, int* out) override;
  int max_drafts() const override { return kBlock - 1; }
  size_t state_bytes() const override { return size_t(2) * kLayers * kRing * 256 * 2; }
  void save_state(uint8_t* host) override;
  void load_state(const uint8_t* host) override;
  void state_out(uint8_t* dev, uint8_t* host) override;
  void state_in(const uint8_t* dev, const uint8_t* host) override;
  size_t vram_bytes() const override { return vram_; }
  std::string describe() const override;

  static constexpr int kBlock = 8, kLayers = 5, kWin = 2048, kRing = 2048, kInter = 6144, kRank = 256;
  static constexpr int kMask = 248077;

 private:
  struct LW {
    const bf16 *in_ln, *post_ln, *a_base, *a_kp, *m_base, *m_kp, *q, *k, *v, *o, *qn, *kn, *gate, *up, *down;
  };
  std::unique_ptr<ShardSet> st_;
  std::vector<LW> L_;
  const bf16 *fc_ = nullptr, *hnorm_ = nullptr, *norm_ = nullptr, *hp_w_ = nullptr, *cbA_ = nullptr, *cbB_ = nullptr;
  const bf16* lm_head_ = nullptr;
  const uint16_t* embed_host_ = nullptr;
  bf16 *ring_k_[kLayers] = {}, *ring_v_[kLayers] = {};
  float *ctx_fc_ = nullptr, *ctx_h_ = nullptr, *ctx_kv_ = nullptr;
  float *h_, *h2_, *xn_, *xc_, *dyn_, *qkv_, *qn_, *kn_, *att_, *o_, *gu_, *act_, *mlp_, *fn_, *logits_, *topv_, *hp_;
  int* topi_ = nullptr;
  void* topk_scr_ = nullptr;
  float* mask_rows_ = nullptr;  // [7][2048] FP32 embedding of the mask token
  HostMapped<uint16_t> anchor_;
  HostMapped<int> out_;
  size_t vram_ = 0;
  int ctx_rows_ = 0;
  bool causal_ = false;  // measured: causal block attention 2.12 / 3.63 vs bidirectional 2.05 / 3.63 (prose / code)
  hipStream_t s_ = nullptr;
  void context(const float* taps, int n, int pos0);
  void block(int anchor, int s, int k, int* out);
};

}  // namespace qsr
