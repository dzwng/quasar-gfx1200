// Native MTP drafter (mtp.* tensors, 31 BF16, all exact BF16 in VRAM incl. the 256 BF16 routed experts).
// Semantics (vLLM qwen4_exp MTP, as transcribed in qwen-3.8-flash-next/upstream/src/core/mtp.cpp; dims from
// OUR checkpoint): cell c pairs the target's final multi-stream residual R_c (8192, before the HC mixer) with
// the token at c+1, at RoPE position c; its output predicts the token at c+2, and its own output residual is
// the R of the next chained cell.
//   e = fc_embedding(RMSNorm_(1+w)(embed(tok)))      h = fc_hidden per stream (RMSNorm_(1+w)(R) over 8192)
//   R' = h + e (into each stream) -> attention HC -> QSA layer (own K/V; dense attention over the last 512
//   blocks + tail, i.e. the model's selection budget, as a sliding window) -> MLP HC -> MoE (router top-8 of
//   256 BF16 experts + shared expert) -> R' += y * inj -> final HC mixer -> target lm_head -> argmax.
#pragma once
#include <vector>

#include "drafter.hpp"

namespace qsr {

class Mtp : public Drafter {
 public:
  Mtp(Engine& e, bool hnorm_per_stream);  // call from EngineConfig::before_cache
  ~Mtp() override;
  const char* name() const override { return "mtp"; }
  void prefill_chunk(Engine& e, const int* prompt, int n_prompt, int p0, int M) override;
  void step(Engine& e, int p0, int a, const int* toks, int anchor, int k, int* out) override;
  int max_drafts() const override { return 7; }
  size_t state_bytes() const override;
  void save_state(uint8_t* host) override;
  void load_state(const uint8_t* host) override;
  void state_out(uint8_t* dev, uint8_t* host) override;
  void state_in(const uint8_t* dev, const uint8_t* host) override;
  size_t vram_bytes() const override { return vram_; }
  std::string describe() const override;

  static constexpr int kRows = 64;      // largest K/V batch
  static constexpr int kFcap = 1024;    // ring units (4096 cells)
  static constexpr int kWinBlocks = 512;

 private:
  bool hnorm_stream_ = false;
  const bf16 *pre_emb_, *fc_emb_, *pre_hid_, *fc_hid_;
  HcW ahc_, mhc_, mixer_;
  const bf16 *q_, *kp_, *vp_, *o_, *qn_, *kn_, *idx_qk_, *idx_qln_;
  const bf16 *router_, *sh_gate_, *sh_up_, *sh_down_, *sh_gw_, *Wgu_, *Wd_;
  const bf16* lm_head_ = nullptr;
  const uint16_t* embed_host_ = nullptr;
  hipStream_t s_ = nullptr;
  size_t vram_ = 0;
  // buffers
  float *emb_, *en_, *e2_, *hn_, *h2_, *R_, *n_, *dd_, *mixed_, *inj_a_, *inj_m_, *P_, *q_buf_, *gate_, *iq_;
  float *attn_, *out_, *Rt_, *wd_, *swd_, *shh_, *shared_, *H_, *Ye_, *logits_, *Rsave_;
  int *ids_, *sid_;
  void* topk_scr_ = nullptr;
  k::QsaFrontier fr_{};
  k::AttnScratch asc_{};
  HostMapped<uint16_t> emb_host_;
  HostMapped<k::AttnRow> arow_;
  HostMapped<int> alist_;
  HostMapped<float> topv_;
  HostMapped<int> topi_;
  bool pending_first_ = false;  // Rsave_ holds the last prompt cell's residual
  int pending_c_ = -1;          // its cell index (= the boundary - 1)
  void hc(const HcW& w, int M, float* inj);
  void front(const float* Rin, const int* next_tok, int T, int c0);
  int rest(int row, int c);
};

}  // namespace qsr
