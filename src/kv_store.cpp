#include "kv_store.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <unordered_map>

namespace qsr {

using k::kUnitBytes;

void KvStore::Lru::unlink(int s) {
  const int p = prev[s], n = next[s];
  if (p >= 0) next[p] = n;
  else if (head == s) head = n;
  if (n >= 0) prev[n] = p;
  else if (tail == s) tail = p;
  prev[s] = next[s] = -1;
}
void KvStore::Lru::push_front(int s) {
  prev[s] = -1;
  next[s] = head;
  if (head >= 0) prev[head] = s;
  head = s;
  if (tail < 0) tail = s;
}

KvStore::KvStore(const KvConfig& c, DeviceArena& arena, hipStream_t s) : c_(c), s_(s) {
  if (c_.max_ctx < 4 || c_.max_ctx % 4) fail("--max-ctx must be a positive multiple of 4");
  if (c_.frontier_tokens < 64 || (c_.frontier_tokens & (c_.frontier_tokens - 1)))
    fail("frontier ring must be a power of two >= 64 tokens");
  if (c_.stage_units < kIdxTopBlocks + 1) fail("--kv-stage-units must be >= 513");
  max_blocks_ = c_.max_ctx / 4;
  fcap_units_ = c_.frontier_tokens / 4;
  fr_units_ = arena.alloc_n<uint8_t>(size_t(kNumQsa) * fcap_units_ * kUnitBytes, "kv_frontier");
  fr_rawk_ = arena.alloc_n<k::bf16>(size_t(kNumQsa) * c_.frontier_tokens * kIdxD, "kv_frontier");
  fr_bk_ = arena.alloc_n<k::bf16>(size_t(kNumQsa) * fcap_units_ * kIdxD, "kv_frontier");
  bk_ = arena.alloc_n<k::bf16>(size_t(kNumQsa) * max_blocks_ * kIdxD, "indexer_keys");
  stage_ = arena.alloc_n<uint8_t>(size_t(c_.stage_units) * kUnitBytes, "kv_staging");
  HIP_CHECK(hipMemset(fr_units_, 0, size_t(kNumQsa) * fcap_units_ * kUnitBytes));
  HIP_CHECK(hipMemset(fr_rawk_, 0, size_t(kNumQsa) * c_.frontier_tokens * kIdxD * 2));
  HIP_CHECK(hipMemset(fr_bk_, 0, size_t(kNumQsa) * fcap_units_ * kIdxD * 2));
  HIP_CHECK(hipMemset(bk_, 0, size_t(kNumQsa) * max_blocks_ * kIdxD * 2));
  HIP_CHECK(hipMemset(stage_, 0, size_t(c_.stage_units) * kUnitBytes));
  const int64_t nkeys = int64_t(kNumQsa) * max_blocks_;
  if (!c_.paged) {
    flat_ = arena.alloc_n<uint8_t>(size_t(nkeys) * kUnitBytes, "kv_contiguous");
    HIP_CHECK(hipMemset(flat_, 0, size_t(nkeys) * kUnitBytes));
    return;
  }
  // ---- tier 1
  // Phase 5: never more hot units than the context can hold (--max-ctx 4096 needs 80 MiB, not the default 768 MiB;
  // the VRAM goes to expert slots). Placement only: paged results are bit-identical for any tier sizes.
  hot_units_ = std::max<int64_t>(1, std::min<int64_t>(c_.hot_units, nkeys));
  hot_ = arena.alloc_n<uint8_t>(size_t(hot_units_) * kUnitBytes, "kv_hot");
  hot_slot_dev_ = arena.alloc_n<int>(size_t(nkeys), "kv_hot_table");
  HIP_CHECK(hipMemset(hot_slot_dev_, 0, size_t(nkeys) * 4));
  hot_of_.assign(size_t(nkeys), -1);
  hot_key_.assign(size_t(hot_units_), -1);
  hot_pin_.assign(size_t(hot_units_), 0);
  hot_free_.reserve(size_t(hot_units_));
  for (int64_t i = hot_units_ - 1; i >= 0; --i) hot_free_.push_back(int(i));
  hot_count_.assign(kNumQsa, 0);
  hot_lru_.init(hot_units_);
  // ---- tier 2
  // Host budget (ARCHITECTURE_LOCK §8 item 4): the warm pool cap plus the engine's other pinned buffers
  // (<= 256 MiB reserve) must fit in MemAvailable at start minus 2 GiB; refuse to start rather than overcommit.
  const long long avail = mem_available_bytes();
  long long budget = avail > 0 ? avail - (2ll << 30) - (256ll << 20) : (1ll << 30);
  if (c_.host_budget_bytes >= 0) budget = std::min<long long>(budget, c_.host_budget_bytes);
  if (c_.warm_units > 0) {
    warm_cap_ = c_.warm_units;
    if (warm_cap_ * kUnitBytes > budget)
      fail("--kv-warm-* " + std::to_string(warm_cap_ * kUnitBytes >> 20) + " MiB exceeds the host budget (MemAvailable " +
           std::to_string(avail >> 20) + " MiB - 2 GiB reserve - 256 MiB engine pinned buffers); refusing to start");
  } else {
    long long cap = std::min<long long>(6ll << 30, budget);
    // B5.6: never below 256 MiB (or the hard budget) because of the headroom terms alone
    if (c_.auto_budget_bytes >= 0) cap = std::min<long long>(cap, std::max<long long>(c_.auto_budget_bytes, 256ll << 20));
    if (cap < (64ll << 20))
      fail("host memory too low for the warm KV pool after the pinned expert arena (budget " +
           std::to_string(budget >> 20) + " MiB, need >= 64 MiB); refusing to start");
    warm_cap_ = cap / kUnitBytes;
  }
  warm_chunk_units_ = std::min<int64_t>(warm_cap_, 8192);  // 64 MiB pinned chunks
  warm_of_.assign(size_t(nkeys), -1);
  persisted_.assign(size_t(nkeys), 0);
  warm_key_.assign(size_t(warm_cap_), -1);
  warm_lru_.init(warm_cap_);
}

KvStore::~KvStore() {
  for (uint8_t* p : warm_chunks_) (void)hipHostFree(p);
}

k::QsaFrontier KvStore::frontier(int qi) const {
  k::QsaFrontier f;
  f.units = fr_units_ + size_t(qi) * fcap_units_ * kUnitBytes;
  f.rawk = fr_rawk_ + size_t(qi) * c_.frontier_tokens * kIdxD;
  f.bk = fr_bk_ + size_t(qi) * fcap_units_ * kIdxD;
  f.fcap_units = fcap_units_;
  return f;
}

void KvStore::append(int M) {
  if (n_total_ + M > c_.max_ctx) fail("context full (--max-ctx " + std::to_string(c_.max_ctx) + ")");
  if (n_total_ + M - nb_commit() * 4 > c_.frontier_tokens)
    fail("KV frontier ring overflow (uncommitted tokens + partial block > frontier capacity)");
  n_total_ += M;
}

void KvStore::rollback_to(int len) {
  if (len < n_commit_ || len > n_total_) fail("rollback_to: length outside [committed, total]");
  n_total_ = len;
}

void KvStore::sync_if_pending() {
  if (!async_pending_) return;
  HIP_CHECK(hipStreamSynchronize(s_));
  ++cnt_.stream_syncs;
  async_pending_ = false;
}

void KvStore::ensure_cold() {
  if (cold_) return;
  std::filesystem::create_directories(c_.cold_dir);
  const std::string path = c_.cold_dir + "/kv_cold_" + std::to_string(::getpid()) + ".bin";
  cold_ = std::make_unique<BlockFile>(path, uint64_t(kNumQsa) * max_blocks_ * kUnitBytes);
  if (c_.verbose)
    std::printf("[kv] cold tier engaged: %s (%s, sparse %.2f GiB)\n", path.c_str(), cold_->backend(),
                gib(size_t(kNumQsa) * max_blocks_ * kUnitBytes));
}

int KvStore::warm_place(int64_t kk) {
  int slot;
  if (!warm_free_.empty()) {
    slot = warm_free_.back();
    warm_free_.pop_back();
  } else if (warm_alloc_ < warm_cap_) {
    const int64_t n = std::min<int64_t>(warm_chunk_units_, warm_cap_ - warm_alloc_);
    uint8_t* p = nullptr;
    // warm_direct: GPU kernels read these blocks over PCIe -> fine-grained (coherent, never stale in GPU caches)
    HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&p), size_t(warm_chunk_units_) * kUnitBytes,
                            c_.warm_direct ? hipHostMallocCoherent : hipHostMallocDefault));
    warm_chunks_.push_back(p);
    for (int64_t i = warm_alloc_ + n - 1; i > warm_alloc_; --i) warm_free_.push_back(int(i));
    slot = int(warm_alloc_);
    warm_alloc_ += n;
  } else {  // tier 2 full: drop the LRU block, persisting it to tier 3 first
    slot = warm_lru_.tail;
    if (slot < 0) fail("warm pool has no evictable block");
    const int64_t victim = warm_key_[size_t(slot)];
    if (!persisted_[size_t(victim)]) {
      ensure_cold();
      sync_if_pending();  // the victim's D2H copy must have landed
      BlockFile::Op op{uint64_t(victim) * kUnitBytes, warm_ptr(slot), uint32_t(kUnitBytes), true};
      cold_->run(&op, 1);
      persisted_[size_t(victim)] = 1;
      ++cnt_.cold_writes;
      cnt_.bytes_cold_write += kUnitBytes;
    }
    warm_lru_.unlink(slot);
    warm_of_[size_t(victim)] = -1;
    ++cnt_.warm_evictions;
  }
  warm_key_[size_t(slot)] = kk;
  warm_of_[size_t(kk)] = slot;
  warm_lru_.push_front(slot);
  return slot;
}

int KvStore::hot_alloc() {
  if (!hot_free_.empty()) {
    const int s = hot_free_.back();
    hot_free_.pop_back();
    return s;
  }
  int s = hot_lru_.tail;
  while (s >= 0 && hot_pin_[size_t(s)] == epoch_) s = hot_lru_.prev[size_t(s)];
  if (s < 0) fail("hot KV cache: every slot pinned");
  const int64_t victim = hot_key_[size_t(s)];
  hot_lru_.unlink(s);
  hot_of_[size_t(victim)] = -1;
  hot_count_[size_t(victim / max_blocks_)]--;
  hot_key_[size_t(s)] = -1;
  ++cnt_.hot_evictions;
  return s;
}

void KvStore::flush_table() {
  if (table_updates_.empty()) return;
  {  // keep only the last update per index (one launch must not write an index twice)
    std::vector<std::pair<int, int>> u;
    u.reserve(table_updates_.size());
    std::unordered_map<int, int> last;
    for (auto& p : table_updates_) last[p.first] = p.second;
    for (auto& p : last) u.push_back(p);
    table_updates_.swap(u);
  }
  size_t i = 0;
  while (i < table_updates_.size()) {
    k::IntScatter sc;
    int n = 0;
    for (; i < table_updates_.size() && n < 256; ++i, ++n) {
      sc.idx[n] = table_updates_[i].first;
      sc.val[n] = table_updates_[i].second;
    }
    k::scatter_ints(hot_slot_dev_, sc, n, s_);
  }
  table_updates_.clear();
}

void KvStore::commit(int n) {
  if (n < n_commit_ || n > n_total_) fail("commit: length outside [committed, total]");
  const int b0 = nb_commit(), b1 = n / 4;
  n_commit_ = n;
  if (b1 <= b0) return;
  for (int qi = 0; qi < kNumQsa; ++qi) {
    // indexer block keys: frontier ring -> indexer key array (runs without ring wrap)
    for (int b = b0; b < b1;) {
      const int fb = b & (fcap_units_ - 1);
      const int run = std::min(b1 - b, fcap_units_ - fb);
      HIP_CHECK(hipMemcpyAsync(bk_ + (size_t(qi) * max_blocks_ + b) * kIdxD,
                               fr_bk_ + (size_t(qi) * fcap_units_ + fb) * kIdxD, size_t(run) * kIdxD * 2,
                               hipMemcpyDeviceToDevice, s_));
      if (!c_.paged) {
        HIP_CHECK(hipMemcpyAsync(flat_ + (size_t(qi) * max_blocks_ + b) * kUnitBytes, fr_unit(qi, b),
                                 size_t(run) * kUnitBytes, hipMemcpyDeviceToDevice, s_));
        cnt_.bytes_d2d += size_t(run) * kUnitBytes;
      }
      b += run;
    }
    if (!c_.paged) continue;
    ++epoch_;  // slots written by the pending copy batch are pinned until the batch is launched
    hot_pinned_ = 0;
    k::UnitCopy uc;
    int nc = 0;
    k::UnitCopy uw;  // warm writes (warm_direct)
    int nw = 0;
    auto flush_w = [&]() {
      k::copy_units(uw, nw, s_);
      nw = 0;
      async_pending_ = true;
    };
    for (int b = b0; b < b1; ++b) {
      if (hot_pinned_ >= hot_units_) {
        k::copy_units(uc, nc, s_);
        cnt_.bytes_d2d += size_t(nc) * kUnitBytes;
        nc = 0;
        ++epoch_;
        hot_pinned_ = 0;
      }
      const int64_t kk = key(qi, b);
      // tier 2: every completed block
      if (c_.warm_direct && nw && warm_free_.empty() && warm_alloc_ >= warm_cap_) flush_w();  // eviction syncs
      const int ws = warm_place(kk);
      if (c_.warm_direct) {  // batched copy kernel into the coherent warm pool (no per-block hipMemcpyAsync)
        uw.src[nw] = fr_unit(qi, b);
        uw.dst[nw] = warm_ptr(ws);
        if (++nw == k::kMaxCopyUnits) flush_w();
      } else {
        HIP_CHECK(hipMemcpyAsync(warm_ptr(ws), fr_unit(qi, b), kUnitBytes, hipMemcpyDeviceToHost, s_));
      }
      async_pending_ = true;
      persisted_[size_t(kk)] = 0;
      ++cnt_.warm_writes;
      cnt_.bytes_d2h += kUnitBytes;
      // tier 1: recently created blocks are likely to be selected
      const int hs = hot_alloc();
      hot_key_[size_t(hs)] = kk;
      hot_of_[size_t(kk)] = hs;
      hot_count_[size_t(qi)]++;
      hot_lru_.push_front(hs);
      hot_pin_[size_t(hs)] = epoch_;
      ++hot_pinned_;
      table_updates_.push_back({int(kk), hs});
      uc.src[nc] = fr_unit(qi, b);
      uc.dst[nc] = hot_ptr(hs);
      if (++nc == k::kMaxCopyUnits) {
        k::copy_units(uc, nc, s_);
        cnt_.bytes_d2d += size_t(nc) * kUnitBytes;
        nc = 0;
        ++epoch_;
        hot_pinned_ = 0;
      }
    }
    k::copy_units(uc, nc, s_);
    cnt_.bytes_d2d += size_t(nc) * kUnitBytes;
    if (nw) flush_w();
  }
}

bool KvStore::device_gather_ok(int qi) const { return !c_.paged || hot_count_[size_t(qi)] == nb_commit(); }

void KvStore::gather_single_dev(int qi, const int* sel_dev, int pos, k::AttnRow* row_dev, int* list_dev) {
  if (c_.paged) flush_table();
  k::gather_single(sel_dev, pos, c_.paged ? nullptr : flat_ + size_t(qi) * max_blocks_ * kUnitBytes,
                   c_.paged ? hot_ : nullptr, c_.paged ? hot_slot_dev_ + size_t(qi) * max_blocks_ : nullptr,
                   nb_commit(), frontier(qi), stage_, row_dev, list_dev, s_);
  ++cnt_.device_gathers;
}

void KvStore::gather(int qi, const int* blocks, int n) {
  if (n > c_.stage_units) fail("gather: more units than the staging buffer");
  ++cnt_.host_gathers;
  cnt_.gathered_units += uint64_t(n);
  const int nbc = nb_commit();
  ++epoch_;
  hot_pinned_ = 0;
  k::UnitCopy uc;
  int nc = 0;
  auto flush = [&]() {
    k::copy_units(uc, nc, s_);
    cnt_.bytes_d2d += size_t(nc) * kUnitBytes;
    nc = 0;
    ++epoch_;  // copies are stream-ordered before any later overwrite of these slots
    hot_pinned_ = 0;
  };
  for (int i = 0; i < n; ++i) {
    const int b = blocks[i];
    const uint8_t* src;
    if (b >= nbc) {
      src = fr_unit(qi, b);
    } else if (!c_.paged) {
      src = flat_ + (size_t(qi) * max_blocks_ + b) * kUnitBytes;
    } else {
      const int64_t kk = key(qi, b);
      int hs = hot_of_[size_t(kk)];
      if (hs >= 0) {
        ++cnt_.hot_hits;
        hot_lru_.touch(hs);
      } else {
        ++cnt_.hot_misses;
        int ws = warm_of_[size_t(kk)];
        if (ws < 0) {
          // tier 3 -> tier 2, batched: this block and the next cold-only blocks of this gather (up to a quarter
          // of the warm pool, so none of them can be evicted before it is consumed below) in one io_uring
          // submission after one stream sync. Copies already batched may read warm slots that warm_place can
          // recycle: launch them first; the sync below orders them before the io_uring writes.
          if (nc) flush();
          if (!persisted_[size_t(kk)] || !cold_) fail("KV block missing from every tier (bug)");
          const int lim = int(std::max<int64_t>(1, std::min<int64_t>(64, warm_cap_ / 4)));
          std::vector<int64_t> keys;
          for (int j = i; j < n && int(keys.size()) < lim; ++j) {
            if (blocks[j] >= nbc) break;
            const int64_t kj = key(qi, blocks[j]);
            if (hot_of_[size_t(kj)] < 0 && warm_of_[size_t(kj)] < 0) keys.push_back(kj);
          }
          std::vector<int> slots;
          for (int64_t kj : keys) slots.push_back(warm_place(kj));
          sync_if_pending();  // no pending transfer may still read/write these warm slots
          std::vector<BlockFile::Op> ops;
          for (size_t j = 0; j < keys.size(); ++j) {
            if (!persisted_[size_t(keys[j])]) fail("KV block missing from every tier (bug)");
            ops.push_back(BlockFile::Op{uint64_t(keys[j]) * kUnitBytes, warm_ptr(slots[j]), uint32_t(kUnitBytes), false});
          }
          cold_->run(ops.data(), int(ops.size()));
          cnt_.cold_fetches += ops.size();
          cnt_.bytes_cold_read += ops.size() * kUnitBytes;
          ws = warm_of_[size_t(kk)];
        } else {
          warm_lru_.touch(ws);
        }
        if (c_.warm_direct) {
          // Phase 3: the copy kernel reads the tier-2 block straight from pinned (fine-grained) host memory into
          // the staging buffer — batched with the other units instead of one 8 KiB hipMemcpyAsync per miss.
          // Tier 1 is a pure cache; it keeps the blocks placed there at commit.
          ++cnt_.warm_direct;
          cnt_.bytes_h2d += kUnitBytes;
          async_pending_ = true;  // a launched copy reads warm memory (ordered before any io_uring overwrite)
          uc.src[nc] = warm_ptr(ws);
          uc.dst[nc] = stage_ + size_t(i) * kUnitBytes;
          if (++nc == k::kMaxCopyUnits) flush();
          continue;
        }
        if (hot_pinned_ >= hot_units_) flush();
        hs = hot_alloc();
        ++cnt_.warm_fetches;
        HIP_CHECK(hipMemcpyAsync(hot_ptr(hs), warm_ptr(ws), kUnitBytes, hipMemcpyHostToDevice, s_));
        async_pending_ = true;
        cnt_.bytes_h2d += kUnitBytes;
        hot_key_[size_t(hs)] = kk;
        hot_of_[size_t(kk)] = hs;
        hot_count_[size_t(qi)]++;
        hot_lru_.push_front(hs);
        table_updates_.push_back({int(kk), hs});
      }
      if (hot_pin_[size_t(hs)] != epoch_) {
        hot_pin_[size_t(hs)] = epoch_;
        ++hot_pinned_;
      }
      src = hot_ptr(hs);
    }
    uc.src[nc] = src;
    uc.dst[nc] = stage_ + size_t(i) * kUnitBytes;
    if (++nc == k::kMaxCopyUnits) flush();
  }
  if (nc) flush();
}

void KvStore::read_committed_unit(int qi, int b, uint8_t* dst) {
  if (b >= nb_commit()) fail("read_committed_unit: block not committed");
  HIP_CHECK(hipStreamSynchronize(s_));
  async_pending_ = false;
  if (!c_.paged) {
    HIP_CHECK(hipMemcpy(dst, flat_ + (size_t(qi) * max_blocks_ + b) * kUnitBytes, kUnitBytes, hipMemcpyDeviceToHost));
    return;
  }
  const int64_t kk = key(qi, b);
  if (warm_of_[size_t(kk)] >= 0) {
    std::memcpy(dst, warm_ptr(warm_of_[size_t(kk)]), kUnitBytes);
  } else {
    if (!persisted_[size_t(kk)] || !cold_) fail("KV block missing from every tier (bug)");
    BlockFile::Op op{uint64_t(kk) * kUnitBytes, dst, uint32_t(kUnitBytes), false};
    cold_->run(&op, 1);
  }
}

void KvStore::read_frontier_unit(int qi, int b, uint8_t* dst) {
  HIP_CHECK(hipStreamSynchronize(s_));
  HIP_CHECK(hipMemcpy(dst, fr_unit(qi, b), kUnitBytes, hipMemcpyDeviceToHost));
}

void KvStore::read_frontier_rawk(int qi, int pos, uint8_t* dst) {
  HIP_CHECK(hipStreamSynchronize(s_));
  HIP_CHECK(hipMemcpy(dst, fr_rawk_ + (size_t(qi) * c_.frontier_tokens + (pos & (c_.frontier_tokens - 1))) * kIdxD,
                      kIdxD * 2, hipMemcpyDeviceToHost));
}

// ============================================================ Phase 5: prefix bank export / import
void KvStore::export_committed(int qi, int b0, int n, uint8_t* units, uint8_t* bkeys) {
  if (b0 < 0 || n < 0 || b0 + n > nb_commit()) fail("export_committed: blocks not committed");
  HIP_CHECK(hipStreamSynchronize(s_));
  async_pending_ = false;
  if (n == 0) return;
  HIP_CHECK(hipMemcpy(bkeys, bk_ + (size_t(qi) * max_blocks_ + b0) * kIdxD, size_t(n) * kIdxD * 2,
                      hipMemcpyDeviceToHost));
  if (!c_.paged) {
    HIP_CHECK(hipMemcpy(units, flat_ + (size_t(qi) * max_blocks_ + b0) * kUnitBytes, size_t(n) * kUnitBytes,
                        hipMemcpyDeviceToHost));
    return;
  }
  std::vector<BlockFile::Op> ops;
  for (int i = 0; i < n; ++i) {
    const int64_t kk = key(qi, b0 + i);
    uint8_t* dst = units + size_t(i) * kUnitBytes;
    const int ws = warm_of_[size_t(kk)];
    if (ws >= 0) {
      std::memcpy(dst, warm_ptr(ws), kUnitBytes);
    } else {
      if (!persisted_[size_t(kk)] || !cold_) fail("KV block missing from every tier (bug)");
      ops.push_back(BlockFile::Op{uint64_t(kk) * kUnitBytes, dst, uint32_t(kUnitBytes), false});
      if (ops.size() == 256) {
        cold_->run(ops.data(), int(ops.size()));
        ops.clear();
      }
    }
  }
  if (!ops.empty()) cold_->run(ops.data(), int(ops.size()));
}

void KvStore::export_tail(int qi, uint8_t* unit, uint8_t* rawk) {
  HIP_CHECK(hipStreamSynchronize(s_));
  async_pending_ = false;
  const int nbc = nb_commit(), t = n_commit_ % 4;
  if (n_total_ != n_commit_) fail("export_tail: uncommitted tokens present");
  if (t == 0) return;
  HIP_CHECK(hipMemcpy(unit, fr_unit(qi, nbc), kUnitBytes, hipMemcpyDeviceToHost));
  for (int j = 0; j < t; ++j) {
    const int pos = nbc * 4 + j;
    HIP_CHECK(hipMemcpy(rawk + size_t(j) * kIdxD * 2,
                        fr_rawk_ + (size_t(qi) * c_.frontier_tokens + (pos & (c_.frontier_tokens - 1))) * kIdxD,
                        kIdxD * 2, hipMemcpyDeviceToHost));
  }
}

void KvStore::import_committed(int qi, int b0, int n, const uint8_t* units, const uint8_t* bkeys, int len_final) {
  if (n_total_ != 0 || n_commit_ != 0) fail("import_committed: the store is not empty");
  if (b0 < 0 || n < 0 || b0 + n > len_final / 4 || len_final > c_.max_ctx) fail("import_committed: bad block range");
  if (n == 0) return;
  HIP_CHECK(hipStreamSynchronize(s_));
  async_pending_ = false;
  HIP_CHECK(hipMemcpy(bk_ + (size_t(qi) * max_blocks_ + b0) * kIdxD, bkeys, size_t(n) * kIdxD * 2,
                      hipMemcpyHostToDevice));
  if (!c_.paged) {
    HIP_CHECK(hipMemcpy(flat_ + (size_t(qi) * max_blocks_ + b0) * kUnitBytes, units, size_t(n) * kUnitBytes,
                        hipMemcpyHostToDevice));
    return;
  }
  // tier 2 (tier 3 once tier 2 is full: warm_place persists its LRU victim first), then tier 1 for the blocks that
  // are among the most recent hot_units / 10 of their layer (placement only: tier 1 is a pure cache)
  const int nb_final = len_final / 4;
  const int64_t hot_from = int64_t(nb_final) - std::max<int64_t>(1, hot_units_ / kNumQsa);
  k::UnitCopy uc;
  int nc = 0;
  auto flush = [&]() {
    if (!nc) return;
    k::copy_units(uc, nc, s_);
    cnt_.bytes_d2d += size_t(nc) * kUnitBytes;
    nc = 0;
    HIP_CHECK(hipStreamSynchronize(s_));  // the copies read warm slots that a later warm_place may recycle
    ++epoch_;
    hot_pinned_ = 0;
  };
  for (int i = 0; i < n; ++i) {
    const int b = b0 + i;
    const int64_t kk = key(qi, b);
    if (warm_free_.empty() && warm_alloc_ >= warm_cap_) flush();  // an eviction may follow: no copy in flight
    const int ws = warm_place(kk);
    std::memcpy(warm_ptr(ws), units + size_t(i) * kUnitBytes, kUnitBytes);
    persisted_[size_t(kk)] = 0;
    ++cnt_.warm_writes;
    if (b >= hot_from) {
      if (hot_pinned_ >= hot_units_) flush();
      const int hs = hot_alloc();
      hot_key_[size_t(hs)] = kk;
      hot_of_[size_t(kk)] = hs;
      hot_count_[size_t(qi)]++;
      hot_lru_.push_front(hs);
      hot_pin_[size_t(hs)] = epoch_;
      ++hot_pinned_;
      table_updates_.push_back({int(kk), hs});
      uc.src[nc] = warm_ptr(ws);
      uc.dst[nc] = hot_ptr(hs);
      if (++nc == k::kMaxCopyUnits) flush();
    }
  }
  flush();
  flush_table();
  HIP_CHECK(hipStreamSynchronize(s_));
}

void KvStore::import_tail(int qi, int len, const uint8_t* unit, const uint8_t* rawk) {
  if (n_total_ != 0) fail("import_tail: the store is not empty");
  const int nb = len / 4, t = len % 4;
  if (t == 0) return;
  HIP_CHECK(hipMemcpy(fr_unit(qi, nb), unit, kUnitBytes, hipMemcpyHostToDevice));
  for (int j = 0; j < t; ++j) {
    const int pos = nb * 4 + j;
    HIP_CHECK(hipMemcpy(fr_rawk_ + (size_t(qi) * c_.frontier_tokens + (pos & (c_.frontier_tokens - 1))) * kIdxD,
                        rawk + size_t(j) * kIdxD * 2, kIdxD * 2, hipMemcpyHostToDevice));
  }
}

void KvStore::import_finish(int len) {
  if (n_total_ != 0) fail("import_finish: the store is not empty");
  if (len < 0 || len > c_.max_ctx) fail("import_finish: length outside [0, max_ctx]");
  HIP_CHECK(hipStreamSynchronize(s_));
  n_total_ = n_commit_ = len;
}

// ============================================================ Phase 6: serve-mode truncation (exact prefix reuse)
void KvStore::truncate(int len) {
  if (n_total_ != n_commit_) fail("truncate: uncommitted tokens present");
  if (len < 0 || len > n_commit_) fail("truncate: length outside [0, committed]");
  HIP_CHECK(hipStreamSynchronize(s_));
  async_pending_ = false;
  const int nb_new = len / 4, nb_old = nb_commit();
  if (c_.paged && nb_new < nb_old) {
    flush_table();  // pending table writes reach the device before the slots are reused
    for (int qi = 0; qi < kNumQsa; ++qi) {
      for (int b = nb_new; b < nb_old; ++b) {
        const int64_t kk = key(qi, b);
        const int hs = hot_of_[size_t(kk)];
        if (hs >= 0) {
          hot_lru_.unlink(hs);
          hot_of_[size_t(kk)] = -1;
          hot_key_[size_t(hs)] = -1;
          hot_pin_[size_t(hs)] = 0;
          hot_count_[size_t(qi)]--;
          hot_free_.push_back(hs);
        }
        const int ws = warm_of_[size_t(kk)];
        if (ws >= 0) {
          warm_lru_.unlink(ws);
          warm_of_[size_t(kk)] = -1;
          warm_key_[size_t(ws)] = -1;
          warm_free_.push_back(ws);
        }
        persisted_[size_t(kk)] = 0;  // the tier-3 bytes are stale; a later eviction persists the new block first
      }
    }
    HIP_CHECK(hipStreamSynchronize(s_));
  }
  n_commit_ = n_total_ = nb_new * 4;
}

void KvStore::tail_out(uint8_t* dst, int len) {
  if (len != n_commit_ || n_total_ != n_commit_) fail("tail_out: length is not the committed length");
  const int nb = len / 4, t = len % 4;
  for (int qi = 0; qi < kNumQsa; ++qi) {
    uint8_t* o = dst + size_t(qi) * (k::kUnitBytes + 3 * kIdxD * 2);
    if (t == 0) continue;
    k::copy_bytes(o, fr_unit(qi, nb), kUnitBytes, s_);
    for (int j = 0; j < t; ++j) {
      const int pos = nb * 4 + j;
      k::copy_bytes(o + kUnitBytes + size_t(j) * kIdxD * 2,
                    fr_rawk_ + (size_t(qi) * c_.frontier_tokens + (pos & (c_.frontier_tokens - 1))) * kIdxD, kIdxD * 2,
                    s_);
    }
  }
}

void KvStore::tail_in(const uint8_t* src, int len) {
  const int nb = len / 4, t = len % 4;
  if (n_total_ != nb * 4 || n_commit_ != nb * 4) fail("tail_in: call truncate(len) first");
  for (int qi = 0; qi < kNumQsa; ++qi) {
    const uint8_t* o = src + size_t(qi) * (k::kUnitBytes + 3 * kIdxD * 2);
    if (t == 0) continue;
    k::copy_bytes(fr_unit(qi, nb), o, kUnitBytes, s_);
    for (int j = 0; j < t; ++j) {
      const int pos = nb * 4 + j;
      k::copy_bytes(fr_rawk_ + (size_t(qi) * c_.frontier_tokens + (pos & (c_.frontier_tokens - 1))) * kIdxD,
                    o + kUnitBytes + size_t(j) * kIdxD * 2, kIdxD * 2, s_);
    }
  }
}

void KvStore::set_length(int len) {
  if (n_total_ != (len / 4) * 4 || n_commit_ != n_total_) fail("set_length: call truncate(len) + tail_in first");
  HIP_CHECK(hipStreamSynchronize(s_));
  n_total_ = n_commit_ = len;
}

std::string KvStore::describe() const {
  std::ostringstream o;
  if (!c_.paged) {
    o << "contiguous (flat VRAM " << mib(size_t(kNumQsa) * max_blocks_ * kUnitBytes) << " MiB)";
  } else {
    o << "paged: hot " << hot_units_ << " blocks (" << mib(size_t(hot_units_) * kUnitBytes) << " MiB VRAM), warm cap "
      << warm_cap_ << " blocks (" << mib(size_t(warm_cap_) * kUnitBytes) << " MiB pinned, grows on demand), cold dir "
      << c_.cold_dir;
  }
  o << ", frontier " << c_.frontier_tokens << " tok/layer, staging " << c_.stage_units << " units";
  return o.str();
}

}  // namespace qsr
