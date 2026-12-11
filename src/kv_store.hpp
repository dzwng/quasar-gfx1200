// QSA KV cache + indexer block keys, ARCHITECTURE_LOCK §4.4 (three tiers, exact by construction).
//
//  * Unit = one QSA layer's 4-token block = 8 KiB (K [4][2][256] BF16 + V [4][2][256] BF16). Complete
//    blocks are immutable. Data is never evicted, only copied between locations.
//  * Frontier (VRAM, per layer ring): K/V/raw indexer keys of every token not yet committed plus the
//    committed partial block, and block keys of blocks completed inside the frontier. append(M) makes room
//    for M new (uncommitted) tokens; commit(n) moves complete blocks < n/4 to the tiers and their block
//    keys to the indexer key array (VRAM, sized for --max-ctx); rollback_to(len) truncates uncommitted
//    tokens. Nothing uncommitted reaches tiers 1-3 or the indexer key array.
//  * Paged mode: tier 1 = VRAM hot block cache (pure cache, LRU), tier 2 = pinned host warm pool (grows on
//    demand up to a cap; every committed block is written there), tier 3 = cold NVMe sparse file at a fixed
//    offset per (layer, block), engaged when tier 2 is full (tier 2 then is an LRU cache over tier 3; a
//    block is persisted to tier 3 before its tier-2 copy may be dropped). Misses: tier 2 -> hipMemcpyAsync
//    -> tier 1; tier 3 -> io_uring -> tier 2 -> tier 1.
//  * Contiguous mode (--kv-mode contiguous, test path): committed blocks in one flat VRAM array.
//  * Attention always reads a staging buffer [selected blocks ascending][tail block]; both modes build it
//    from the same bytes, so paged and contiguous results are bit-identical.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "arena.hpp"
#include "kernels.hpp"
#include "uring.hpp"

namespace qsr {

struct KvConfig {
  bool paged = true;
  int max_ctx = 4096;
  int64_t hot_units = 98304;  // 0.75 GiB of 8 KiB blocks, shared by the 10 QSA layers
  int64_t warm_units = -1;    // -1: min(6 GiB, MemAvailable - 2 GiB) at start
  int64_t host_budget_bytes = -1;  // >= 0: additional cap on the warm pool (engine: MemAvailable before the
                                   // pinned expert arena - arena - reserve - engine buffers)
  int64_t auto_budget_bytes = -1;  // >= 0: cap of the AUTOMATIC size only (Phase 6, B5.6: the hard budget minus the
                                   // page-cache / drafter / caller headroom; EngineConfig::page_cache_mib ..)
  std::string cold_dir = "./kv_cold";
  int frontier_tokens = 1024;  // per-layer ring (power of two, >= chunk + 3 + speculative rows)
  int stage_units = 4096;      // staging capacity in units (>= 513)
  bool warm_direct = true;     // host gathers read tier-2 blocks directly (copy kernel over PCIe), no tier-1 fill
  bool verbose = true;
};

struct KvCounters {
  uint64_t hot_hits = 0, hot_misses = 0, warm_fetches = 0, cold_fetches = 0, cold_writes = 0, warm_writes = 0;
  uint64_t warm_evictions = 0, hot_evictions = 0, host_gathers = 0, device_gathers = 0, gathered_units = 0;
  uint64_t bytes_h2d = 0, bytes_d2h = 0, bytes_d2d = 0, bytes_cold_read = 0, bytes_cold_write = 0;
  uint64_t stream_syncs = 0;
  uint64_t warm_direct = 0;  // units copied to staging straight from tier 2
};

class KvStore {
 public:
  KvStore(const KvConfig& c, DeviceArena& arena, hipStream_t s);
  ~KvStore();
  KvStore(const KvStore&) = delete;
  KvStore& operator=(const KvStore&) = delete;

  const KvConfig& config() const { return c_; }
  int n_commit() const { return n_commit_; }
  int n_total() const { return n_total_; }
  int nb_commit() const { return n_commit_ / 4; }
  int max_blocks() const { return max_blocks_; }

  k::QsaFrontier frontier(int qi) const;
  const k::bf16* bk(int qi) const { return bk_ + size_t(qi) * max_blocks_ * kIdxD; }

  void append(int M);
  void commit(int n);
  void rollback_to(int len);

  // ---- staging
  uint8_t* staging() const { return stage_; }
  int stage_units() const { return c_.stage_units; }
  // host-built staging: unit i <- block blocks[i] of layer qi (ascending; committed or frontier blocks)
  void gather(int qi, const int* blocks, int n);
  // device-built staging for one row (no host sync): valid if contiguous or all committed blocks are hot
  bool device_gather_ok(int qi) const;
  void gather_single_dev(int qi, const int* sel_dev, int pos, k::AttnRow* row_dev, int* list_dev);

  // ---- Phase 5 prefix bank (synchronise; never on the per-token path)
  // committed blocks [b0, b0 + n) of layer qi -> units (n x 8 KiB) and indexer block keys (n x 256 B)
  void export_committed(int qi, int b0, int n, uint8_t* units, uint8_t* bkeys);
  // the partial block of the committed length (n_commit % 4 tokens): its frontier unit (8 KiB) and raw keys
  void export_tail(int qi, uint8_t* unit, uint8_t* rawk);
  // Restore into an EMPTY store (n_total == 0): import_committed places blocks [b0, b0 + n) of layer qi exactly as
  // commit() would (tier 2, tier 3 when tier 2 is full, recent blocks in tier 1; contiguous: the flat array) and
  // their block keys into the indexer key array; import_tail writes the partial block and the raw keys of its
  // tokens into the frontier ring; import_finish(len) sets the committed and total length. Bytes are only copied.
  void import_committed(int qi, int b0, int n, const uint8_t* units, const uint8_t* bkeys, int len_final);
  void import_tail(int qi, int len, const uint8_t* unit, const uint8_t* rawk);
  void import_finish(int len);

  // ---- Phase 6 serve mode: exact in-memory prefix reuse (synchronises; once per request, never per token)
  // truncate(len): the committed store keeps blocks [0, len / 4) and becomes n_commit = n_total = 4 * (len / 4).
  // Dropped blocks leave every tier (their slots are freed, their tier-3 copies are marked stale) and are written
  // again by commit() when the positions are refilled, so the bytes of the kept blocks never change.
  // tail_out / tail_in: the partial block of a committed length (len % 4 tokens) as device copies into / out of a
  // mapped host buffer (frontier unit 8 KiB + raw keys 3 x 256 B per layer = tail_bytes()). restore_tail + set_length
  // after truncate() yield the exact store a run that stopped at len would have.
  void truncate(int len);
  static size_t tail_bytes() { return size_t(kNumQsa) * (k::kUnitBytes + 3 * kIdxD * 2); }
  void tail_out(uint8_t* mapped_dev, int len);        // len = n_commit = n_total; copies queued on the stream
  void tail_in(const uint8_t* mapped_dev, int len);   // after truncate(len); queued on the stream
  void set_length(int len);                           // n_commit = n_total = len (after tail_in)

  // ---- inspection (synchronises)
  void read_committed_unit(int qi, int b, uint8_t* dst);
  void read_frontier_unit(int qi, int b, uint8_t* dst);
  void read_frontier_rawk(int qi, int pos, uint8_t* dst /*256 B*/);
  const KvCounters& counters() const { return cnt_; }
  std::string describe() const;
  int64_t warm_capacity_units() const { return warm_cap_; }
  int64_t warm_allocated_units() const { return warm_alloc_; }
  const char* cold_backend() const { return cold_ ? cold_->backend() : "(not engaged)"; }
  bool cold_engaged() const { return cold_ != nullptr; }

 private:
  KvConfig c_;
  hipStream_t s_;
  int max_blocks_ = 0, fcap_units_ = 0;
  int n_commit_ = 0, n_total_ = 0;
  // device
  uint8_t* fr_units_ = nullptr;
  k::bf16* fr_rawk_ = nullptr;
  k::bf16* fr_bk_ = nullptr;
  k::bf16* bk_ = nullptr;
  uint8_t* flat_ = nullptr;
  uint8_t* hot_ = nullptr;
  int* hot_slot_dev_ = nullptr;
  uint8_t* stage_ = nullptr;
  KvCounters cnt_;

  // paged bookkeeping (key = qi * max_blocks + b)
  struct Lru {  // intrusive LRU over slots; head = most recent
    std::vector<int> prev, next;
    int head = -1, tail = -1;
    void init(int64_t n) { prev.assign(n, -1); next.assign(n, -1); head = tail = -1; }
    void unlink(int s);
    void push_front(int s);
    void touch(int s) { unlink(s); push_front(s); }
  };
  int64_t hot_units_ = 0;
  std::vector<int32_t> hot_of_;   // key -> hot slot or -1
  std::vector<int64_t> hot_key_;  // slot -> key or -1
  std::vector<uint32_t> hot_pin_;  // slot -> pin epoch
  uint32_t epoch_ = 1;
  int64_t hot_pinned_ = 0;
  std::vector<int> hot_free_;
  std::vector<int> hot_count_;  // per layer: number of committed blocks in tier 1
  Lru hot_lru_;
  std::vector<std::pair<int, int>> table_updates_;  // (index, slot) for hot_slot_dev_

  int64_t warm_cap_ = 0, warm_alloc_ = 0, warm_chunk_units_ = 0;
  std::vector<uint8_t*> warm_chunks_;
  std::vector<int32_t> warm_of_;   // key -> warm slot or -1
  std::vector<int64_t> warm_key_;  // slot -> key or -1
  std::vector<int> warm_free_;
  std::vector<uint8_t> persisted_;  // key -> stored in tier 3
  Lru warm_lru_;
  std::unique_ptr<BlockFile> cold_;
  bool async_pending_ = false;  // async transfers touching warm memory enqueued since the last sync

  int64_t key(int qi, int b) const { return int64_t(qi) * max_blocks_ + b; }
  uint8_t* fr_unit(int qi, int b) const {
    return fr_units_ + (size_t(qi) * fcap_units_ + size_t(b & (fcap_units_ - 1))) * k::kUnitBytes;
  }
  uint8_t* warm_ptr(int slot) const {
    return warm_chunks_[size_t(slot / warm_chunk_units_)] + size_t(slot % warm_chunk_units_) * k::kUnitBytes;
  }
  uint8_t* hot_ptr(int slot) const { return hot_ + size_t(slot) * k::kUnitBytes; }
  void sync_if_pending();
  int warm_place(int64_t kk);  // slot for a new tier-2 copy (persist-before-drop eviction)
  int hot_alloc();             // free or LRU-evicted (unpinned) tier-1 slot
  void ensure_cold();
  void flush_table();
};

}  // namespace qsr
