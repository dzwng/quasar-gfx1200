// Engine: row-batched forward on gfx1200 (Phase 3: pinned expert arena + VRAM slot cache + async DMA).
//   * forward(tokens, M) runs M consecutive tokens (decode M = 1, verify M <= 8, prefill chunks <= max_rows)
//     through all 40 layers with multi-row kernels whose rows are bit-identical to single-row processing;
//   * dense BF16 backbone + lm_head resident in VRAM, embed_tokens read from the host mmap;
//   * routed experts: all 10,240 records in a pinned host arena (HostArena); a VRAM slot cache
//     (ExpertCache, LRU or LFU, auto-sized last from the free VRAM) holds the hot ones. Misses are copied
//     on ONE dedicated copy stream while the compute stream runs the shared expert and the resident
//     experts; then the missing experts run. Every routed expert is always computed with the checkpoint
//     bits: the cache is placement only, output is bit-identical for any slot count / policy / timing;
//   * optional next-layer prefetch: layer L+1's router applied to layer L's MoE input predicts L+1's
//     experts; their copies overlap layer L's experts and L+1's attention (never affects numerics);
//   * PLE rows of a forward are read (io_uring) before layer 0 and reaped before layer 1;
//   * QSA KV + indexer keys: KvStore (frontier ring, commit/rollback, three tiers or contiguous);
//   * GDN states FP32, conv states, PLE conv state: snapshot()/restore() for exact rollback;
//   * Phase-4 hooks: verify rows M <= 8, residual taps after layers 19/23/27/31/35, VRAM reserve.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "arena.hpp"
#include "common.hpp"
#include "expert_cache.hpp"
#include "expert_pack.hpp"
#include "host_arena.hpp"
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
  int expert_slots = -1;          // -1 = auto (sized last from the free VRAM)
  CachePolicy cache_policy = CachePolicy::LRU;
  int prefetch = 2;               // next-layer router prediction: 0 off, 1 every forward, 2 prefill only (M > 8;
                                  // measured: helps prefill ~4 %, costs decode 3-11 %, docs/phase3_report.md)
  int miss_group = 4;             // missing experts per compute launch (wait granularity)
  std::string expert_profile;     // load at start (if it exists), preload hottest, save on clean exit
  bool preload = true;
  double vram_ceiling_mib = 15.6 * 1024.0;  // engine + everything else on the device
  double vram_margin_mib = 150.0;           // below the device total
  double vram_reserve_mib = 800.0;          // left free for Phase 4 (DFlash2 + draft KV)
  double host_reserve_mib = 2048.0;         // MemAvailable left after arena + warm KV + buffers
  HostArenaConfig arena;
  bool ple_uring = true;
  bool ple_prefetch = true;
  bool timing = false;            // per-phase GPU event timing (adds overhead; for breakdowns only)
  int timing_sample = 1;          // time every prefill forward and every N-th decode/verify forward
  bool verbose = true;
  int max_rows = 512;             // largest forward (prefill chunk)
  int attn_rows_cap = 64;         // rows per attention sub-batch (host-built staging)
  int64_t score_floats = 8 << 20; // indexer score scratch (floats)
  bool host_staging_only = false; // test switch: never use the device single-row gather
  KvConfig kv;
};

// GPU time categories of the timing breakdown (--timing)
enum TimeCat {
  T_EMBED, T_HC, T_GDN, T_QSA, T_ROUTER, T_SHARED, T_MOE_SYNC, T_EXP_HIT, T_DMA_WAIT, T_EXP_MISS, T_COMBINE,
  T_PLE, T_LMHEAD, T_NCAT
};
const char* time_cat_name(int c);

struct EngineStats {
  double load_s = 0, upload_s = 0, arena_s = 0, cache_init_s = 0;
  size_t dense_bytes = 0;
  uint64_t expert_hits = 0, expert_misses = 0;
  double expert_upload_s = 0;  // host time spent in cache bookkeeping + issuing copies
  double moe_wait_s = 0;       // host wait for the router result of each MoE layer
  double qsa_wait_s = 0;       // host wait for block selections (host-built staging only)
  double ple_read_s = 0;       // host time computing PLE ids + submitting reads
  double ple_wait_s = 0;       // host wait for PLE reads at layer 1 (the prefetch stall)
  double ple_wait_phase_s[2] = {0, 0};  // the same, decode/verify (M <= 8) vs prefill
  uint64_t forwards = 0, rows = 0;
  uint64_t rows_phase[2] = {0, 0}, forwards_phase[2] = {0, 0};
  double gpu_ms[2][T_NCAT] = {};  // --timing: accumulated GPU ms per category (0 decode/verify, 1 prefill)
  uint64_t timed_rows[2] = {0, 0}, timed_forwards[2] = {0, 0};
  int slots = 0;
  double slots_gib = 0;
  double copy_stream_mib = 0;      // device memory taken by creating + first use of the copy stream
  double vram_used_before_slots_gib = 0;
};

// Discrete decisions of one position (for replayed-decision parity, ARCHITECTURE_LOCK §7.1)
struct PosDecisions {
  int pos = 0, token = 0;
  int experts[kLayers][kTopK];                 // router rank order (descending probability, ties -> lower id)
  std::vector<int> sel[kNumQsa];               // selected blocks ascending; empty = dense (nb <= 512)
};

constexpr int kNumTaps = 5;
constexpr int kTapLayers[kNumTaps] = {19, 23, 27, 31, 35};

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

  // Phase-4 residual taps: when enabled, every forward with M <= 8 stores the residual stream (8192 FP32)
  // after layers 19/23/27/31/35 of each row: device buffer [M][5][8192] (valid until the next forward).
  void set_taps(bool on) { taps_on_ = on; }
  const float* taps_device() const { return taps_dev_; }
  void copy_taps(float* host, int M) const;  // [M][5][8192]

  void dump_state(const std::string& path);  // all state, binary (for bitwise comparisons)
  void record_decisions(bool on) { rec_ = on; }
  const std::vector<PosDecisions>& decisions() const { return dec_; }
  void write_decisions(const std::string& path) const;
  // Save the expert-use profile (if --expert-profile was given). Called on clean exit.
  void save_profile() const;

  const EngineStats& stats() const { return st_; }
  const DeviceArena& arena() const { return arena_; }
  const KvStore& kv() const { return *kv_; }
  const ExpertCache& cache() const { return *cache_; }
  const HostArena& host_arena() const { return *harena_; }
  const char* ple_backend() const { return ple_->backend_name(); }
  const std::string& ple_note() const { return ple_->note(); }
  const EngineConfig& config() const { return cfg_; }

 private:
  EngineConfig cfg_;
  std::unique_ptr<ShardSet> st_files_;
  std::unique_ptr<PleHash> hash_;
  std::unique_ptr<PleReader> ple_;
  std::unique_ptr<HostArena> harena_;
  DeviceArena arena_;
  hipStream_t s_ = nullptr;   // compute
  hipStream_t cp_ = nullptr;  // expert copies (the one extra stream)
  EngineStats st_;
  std::unique_ptr<KvStore> kv_;
  std::unique_ptr<ExpertCache> cache_;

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
  float *Rp_ = nullptr, *pw_ = nullptr, *pswd_ = nullptr;  // predicted next-layer router (prefetch)
  float* hcact_ = nullptr;  // [R][256] silu(d/4) of the HC mixer (M > 8)
  int *ids_, *sid_, *sel_, *lists_, *members_;
  int *pids_ = nullptr, *psid_ = nullptr;
  k::AttnRow* arows_;
  k::MoeItem* items_;
  k::AttnScratch asc_{};
  int attn_rows_ = 0, score_rows_ = 0, ld_scores_ = 0;
  uint8_t* ple_raw_dev_ = nullptr;
  bf16* embed_rows_dev_ = nullptr;
  float* taps_dev_ = nullptr;
  bool taps_on_ = false;

  // host pinned
  float* logits_host_ = nullptr;
  float* resid_host_ = nullptr;
  int *sid_host_ = nullptr, *ids_host_ = nullptr, *sel_host_ = nullptr, *dec_sel_host_ = nullptr,
      *psid_host_ = nullptr;
  uint8_t* ple_raw_host_ = nullptr;
  uint16_t* embed_rows_host_ = nullptr;
  std::vector<int64_t> ple_ids_;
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

  // timing (--timing)
  std::vector<hipEvent_t> tev_;
  std::vector<int> tcat_;
  int tphase_ = 0;
  bool tnow_ = false;
  void mark(int cat);

  bool rec_ = false;
  std::vector<PosDecisions> dec_;
  int R_cur_ = 0;                        // rows of the forward in progress
  bool dev_sel_pending_[kNumQsa] = {};   // device-path selections to copy into dec_ after the final sync

  void load();
  void init_cache();
  const bf16* up(const std::string& name, std::initializer_list<int64_t> shape);
  void hc(const HcW& w, int M, float* inj);
  void gdn(int L, int M);
  void qsa(int L, int p0, int M);
  void qsa_attend_host(int qi, int p0, int r0, int rn, bool need_sel);
  void moe(int L, int p0, int M);
  void moe_launch(const k::MoeItem* items_dev, const k::MoeItem* items_host, int n, int M);
  void ple(int p0, int M);
};

// VRAM used on device 0 (hipMemGetInfo: every compute process; not a display compositor)
double device_used_gib();

}  // namespace qsr
