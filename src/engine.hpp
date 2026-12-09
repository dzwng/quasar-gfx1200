// Phase-1 baseline engine: token-by-token forward with cache on gfx1200.
//   * dense BF16 backbone + lm_head resident in VRAM (one arena), embed_tokens read from the host mmap;
//   * routed experts: per-expert records (expert_pack.hpp) uploaded on demand into an LRU slot cache;
//   * QSA KV (BF16) contiguous in VRAM for --max-ctx, indexer raw/block keys BF16, GDN states FP32;
//   * PLE rows read per token by PleReader (io_uring / pread).
#pragma once
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "common.hpp"
#include "expert_pack.hpp"
#include "kernels.hpp"
#include "ple.hpp"
#include "safetensors.hpp"

namespace qsr {

using k::bf16;

// Device memory: bump allocation from big hipMalloc blocks, accounted per category.
class DeviceArena {
 public:
  ~DeviceArena();
  void* alloc(size_t bytes, const std::string& cat);
  size_t total() const { return total_; }
  const std::vector<std::pair<std::string, size_t>>& by_category() const { return cats_; }

 private:
  std::vector<void*> blocks_;
  uint8_t* cur_ = nullptr;
  size_t left_ = 0, total_ = 0;
  std::vector<std::pair<std::string, size_t>> cats_;
};

struct HcW {
  const bf16 *norm = nullptr, *down = nullptr, *up = nullptr, *inj = nullptr;
};
struct LayerW {
  HcW ahc, mhc;
  // GDN
  const bf16 *qkv = nullptr, *z = nullptr, *a = nullptr, *b = nullptr, *A_log = nullptr, *dt_bias = nullptr,
             *conv = nullptr, *gnorm = nullptr, *out = nullptr;
  // QSA
  const bf16 *q = nullptr, *kp = nullptr, *vp = nullptr, *o = nullptr, *q_norm = nullptr, *k_norm = nullptr,
             *idx_qk = nullptr, *idx_qln = nullptr, *idx_kln = nullptr;
  // MoE dense parts
  const bf16 *router = nullptr, *sh_gate = nullptr, *sh_up = nullptr, *sh_down = nullptr, *sh_gw = nullptr;
};
struct PleW {
  const bf16 *key = nullptr, *value = nullptr, *norm_key = nullptr, *norm_query = nullptr, *norm_conv = nullptr,
             *conv = nullptr;
};

struct EngineConfig {
  std::string model_dir;
  int max_ctx = 4096;
  int expert_slots = 1024;
  bool ple_uring = true;
  bool verbose = true;
};

struct EngineStats {
  double load_s = 0, upload_s = 0;
  size_t dense_bytes = 0;
  uint64_t expert_hits = 0, expert_misses = 0;
  double expert_upload_s = 0;
  double ple_read_s = 0;
};

class Engine {
 public:
  explicit Engine(const EngineConfig& cfg);
  ~Engine();
  // Process one token at position n_past(); returns logits (host, kVocab floats) predicting the next token.
  // If resid != nullptr, the residual stream after every layer is copied to resid[kLayers][kWidth].
  const float* step(int token, float* resid = nullptr);
  int n_past() const { return int(hist_.size()); }
  const EngineStats& stats() const { return st_; }
  const DeviceArena& arena() const { return arena_; }
  const char* ple_backend() const { return ple_->backend_name(); }
  const std::string& ple_note() const { return ple_->note(); }
  size_t expert_slot_bytes() const { return size_t(cfg_.expert_slots) * ExpertRecord::kBytes; }

 private:
  EngineConfig cfg_;
  std::unique_ptr<ShardSet> st_files_;
  std::unique_ptr<PleHash> hash_;
  std::unique_ptr<PleReader> ple_;
  DeviceArena arena_;
  hipStream_t s_ = nullptr;
  EngineStats st_;

  // weights
  std::vector<LayerW> L_;
  HcW mixer_;
  PleW plew_;
  const bf16* lm_head_ = nullptr;
  const uint16_t* embed_host_ = nullptr;  // mmap
  float ple_scale_ = 0.f;

  // state
  std::vector<int> hist_;
  float *S_ = nullptr, *conv_ = nullptr, *ple_state_ = nullptr;
  bf16 *Kc_ = nullptr, *Vc_ = nullptr, *rawk_ = nullptr, *bk_ = nullptr;
  float *cos_ = nullptr, *sin_ = nullptr;

  // scratch (device)
  float *x_, *n_, *d_, *m_, *mixed_, *inj_, *out_, *big_, *big2_, *zbuf_, *ab_, *g_, *beta_, *core_, *tmp_;
  float *iq_, *qk_, *qh_, *gate_, *scores_, *router_, *rw_, *hbuf_, *ybuf_, *sh_g_, *sh_u_, *sh_h_, *shared_, *sgate_;
  float *emb_, *pkey_, *pval_, *pq_, *gv_, *gvn_, *pout_, *logits_;
  int *tok_, *ntok_, *rids_;
  uint8_t* ple_raw_dev_ = nullptr;
  bf16* embed_row_dev_ = nullptr;

  // host pinned
  float* logits_host_ = nullptr;
  int* rids_host_ = nullptr;
  float* rw_host_ = nullptr;
  uint8_t* ple_raw_host_ = nullptr;
  uint16_t* embed_row_host_ = nullptr;
  float* resid_host_ = nullptr;
  uint8_t* staging_ = nullptr;  // 8 expert records

  // expert slot cache (LRU)
  uint8_t* slots_ = nullptr;
  std::vector<int> slot_key_;
  std::unordered_map<int, std::pair<int, std::list<int>::iterator>> map_;  // key -> (slot, lru pos)
  std::list<int> lru_;                                                     // front = most recent key
  std::vector<int> free_slots_;

  void load();
  const bf16* up(const std::string& name, std::initializer_list<int64_t> shape);
  void hc(const HcW& w, bool inject);
  void gdn(int L);
  void qsa(int L, int pos);
  void moe(int L);
  void ple(int pos);
  const uint8_t* expert_record(int L, int e, int staging_idx);
};

}  // namespace qsr
