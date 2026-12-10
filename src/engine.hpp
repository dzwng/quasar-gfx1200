// Phase-2 engine: row-batched forward on gfx1200.
//   * forward(tokens, M) runs M consecutive tokens (decode M = 1, verify M <= 8, prefill chunks <= max_rows)
//     through all 40 layers with multi-row kernels whose rows are bit-identical to single-row processing;
//   * dense BF16 backbone + lm_head resident in VRAM, embed_tokens read from the host mmap;
//   * routed experts: per-expert records uploaded on demand into a VRAM slot cache (Phase-1 scheme; Phase 3
//     replaces it by the pinned host arena + async DMA). One host sync per MoE layer (router ids);
//   * QSA KV + indexer keys: KvStore (frontier ring, commit/rollback, three tiers or contiguous);
//   * GDN states FP32, conv states, PLE conv state: snapshot()/restore() for exact rollback.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "arena.hpp"
#include "common.hpp"
#include "expert_pack.hpp"
#include "kernels.hpp"
#include "kv_store.hpp"
#include "ple.hpp"
#include "safetensors.hpp"

namespace qsr {

using k::bf16;

struct HcW {
  const bf16 *norm = nullptr, *down = nullptr, *up = nullptr, *inj = nullptr;
};
struct LayerW {
  HcW ahc, mhc;
  const bf16 *qkv = nullptr, *z = nullptr, *a = nullptr, *b = nullptr, *A_log = nullptr, *dt_bias = nullptr,
             *conv = nullptr, *gnorm = nullptr, *out = nullptr;
  const bf16 *q = nullptr, *kp = nullptr, *vp = nullptr, *o = nullptr, *q_norm = nullptr, *k_norm = nullptr,
             *idx_qk = nullptr, *idx_qln = nullptr, *idx_kln = nullptr;
  const bf16 *router = nullptr, *sh_gate = nullptr, *sh_up = nullptr, *sh_down = nullptr, *sh_gw = nullptr;
};
struct PleW {
  const bf16 *key = nullptr, *value = nullptr, *norm_key = nullptr, *norm_query = nullptr, *norm_conv = nullptr,
             *conv = nullptr;
};

struct EngineConfig {
  std::string model_dir;
  int max_ctx = 4096;
  int expert_slots = 2048;
  bool ple_uring = true;
  bool verbose = true;
  int max_rows = 512;           // largest forward (prefill chunk)
  int attn_rows_cap = 64;       // rows per attention sub-batch (host-built staging)
  int64_t score_floats = 8 << 20;  // indexer score scratch (floats)
  bool host_staging_only = false;  // test switch: never use the device single-row gather
  KvConfig kv;
};

struct EngineStats {
  double load_s = 0, upload_s = 0;
  size_t dense_bytes = 0;
  uint64_t expert_hits = 0, expert_misses = 0;
  double expert_upload_s = 0;  // host time spent packing + issuing expert uploads (incl. staging waits)
  double moe_wait_s = 0;       // host wait for the router result of each MoE layer
  double qsa_wait_s = 0;       // host wait for block selections (host-built staging only)
  double ple_read_s = 0;
  uint64_t forwards = 0, rows = 0;
};

// Discrete decisions of one position (for replayed-decision parity, ARCHITECTURE_LOCK §7.1)
struct PosDecisions {
  int pos = 0, token = 0;
  int experts[kLayers][kTopK];                 // router rank order (descending probability, ties -> lower id)
  std::vector<int> sel[kNumQsa];               // selected blocks ascending; empty = dense (nb <= 512)
};

class Engine {
 public:
  explicit Engine(const EngineConfig& cfg);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Run M tokens appended at n_total() (uncommitted). Logits of the last `nlogits` rows -> returned host
  // buffer [nlogits][kVocab]. resid (optional, host) receives [M][kLayers][kWidth] (M <= 8).
  const float* forward(const int* toks, int M, int nlogits, float* resid = nullptr);
  void commit(int n) { kv_->commit(n); }
  void rollback_to(int len);
  int n_total() const { return kv_->n_total(); }
  int n_commit() const { return kv_->n_commit(); }

  // forward(1) + commit
  const float* step(int token, float* resid = nullptr);
  // chunked prefill (committed); logits of the last token
  const float* prefill(const std::vector<int>& toks, int chunk);

  // FP32 GDN states + conv states + PLE conv state + token count. KV/indexer: rollback (uncommitted only).
  struct Snapshot {
    int n = 0;
    float *S = nullptr, *conv = nullptr, *ple = nullptr;
  };
  void snapshot(Snapshot& s);
  void restore(const Snapshot& s);

  void dump_state(const std::string& path);  // all state, binary (for bitwise comparisons)
  void record_decisions(bool on) { rec_ = on; }
  const std::vector<PosDecisions>& decisions() const { return dec_; }
  void write_decisions(const std::string& path) const;

  const EngineStats& stats() const { return st_; }
  const DeviceArena& arena() const { return arena_; }
  const KvStore& kv() const { return *kv_; }
  const char* ple_backend() const { return ple_->backend_name(); }
  const std::string& ple_note() const { return ple_->note(); }

 private:
  EngineConfig cfg_;
  std::unique_ptr<ShardSet> st_files_;
  std::unique_ptr<PleHash> hash_;
  std::unique_ptr<PleReader> ple_;
  DeviceArena arena_;
  hipStream_t s_ = nullptr;
  EngineStats st_;
  std::unique_ptr<KvStore> kv_;

  std::vector<LayerW> L_;
  HcW mixer_;
  PleW plew_;
  const bf16* lm_head_ = nullptr;
  const uint16_t* embed_host_ = nullptr;
  float ple_scale_ = 0.f;

  std::vector<int> hist_;
  float *S_ = nullptr, *conv_ = nullptr, *ple_state_ = nullptr;

  // activations [max_rows][...]
  int R_ = 0;
  float *x_, *n_, *dd_, *mixed_, *inj_a_, *inj_m_, *out_, *P_, *C_, *Y_, *q_, *gate_, *iq_, *attn_, *Rt_, *shh_,
      *shared_, *H_, *Ye_, *emb_, *pkey_, *pval_, *pq_, *gv_, *gvn_, *logits_, *scores_, *swd_, *wd_;
  int *ids_, *sid_, *sel_, *lists_, *members_;
  k::AttnRow* arows_;
  k::MoeItem* items_;
  k::AttnScratch asc_{};
  int attn_rows_ = 0, score_rows_ = 0, ld_scores_ = 0;
  uint8_t* ple_raw_dev_ = nullptr;
  bf16* embed_rows_dev_ = nullptr;

  // host pinned
  float* logits_host_ = nullptr;
  float* resid_host_ = nullptr;
  int *sid_host_ = nullptr, *ids_host_ = nullptr, *sel_host_ = nullptr, *dec_sel_host_ = nullptr;
  uint8_t* ple_raw_host_ = nullptr;
  uint16_t* embed_rows_host_ = nullptr;
  // double-buffered upload areas (rows/lists for attention, items/members for MoE), fenced by events
  struct Upload {
    uint8_t* host = nullptr;
    hipEvent_t ev = nullptr;
    bool used = false;
  };
  Upload up_[2];
  int up_i_ = 0;
  size_t up_bytes_ = 0;
  uint8_t* upload_begin();
  void upload_end(const void* host_src, void* dev_dst, size_t bytes);
  hipEvent_t ev_router_ = nullptr;

  // expert slot cache (LRU + per-layer pinning) and pinned upload staging ring
  uint8_t* slots_ = nullptr;
  std::vector<int> slot_of_;    // (L*256+e) -> slot or -1
  std::vector<int> slot_key_;   // slot -> key or -1
  std::vector<uint32_t> slot_pin_;
  std::vector<int> lru_prev_, lru_next_;
  int lru_head_ = -1, lru_tail_ = -1;
  uint32_t moe_epoch_ = 1;
  std::vector<int> free_slots_;
  static constexpr int kStaging = 16;
  uint8_t* staging_ = nullptr;
  hipEvent_t staging_ev_[kStaging] = {};
  bool staging_used_[kStaging] = {};
  int staging_i_ = 0;

  bool rec_ = false;
  std::vector<PosDecisions> dec_;
  int R_cur_ = 0;                        // rows of the forward in progress
  bool dev_sel_pending_[kNumQsa] = {};   // device-path selections to copy into dec_ after the final sync

  void load();
  const bf16* up(const std::string& name, std::initializer_list<int64_t> shape);
  void hc(const HcW& w, int M, float* inj);
  void gdn(int L, int M);
  void qsa(int L, int p0, int M);
  void qsa_attend_host(int qi, int p0, int r0, int rn, bool need_sel);
  void moe(int L, int p0, int M);
  void ple(int p0, int M);
  const uint8_t* expert_record(int L, int e);
  void lru_unlink(int s);
  void lru_front(int s);
};

}  // namespace qsr
