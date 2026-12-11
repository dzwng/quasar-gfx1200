// Per-expert VRAM slot cache over the pinned host arena (Phase 3 deliverables B, C, D).
//
// PLACEMENT ONLY. acquire() always returns a device copy of the full checkpoint record of the requested
// expert (a hit, or a miss copied from the host arena); the engine computes all 8 routed experts of every
// row. Which slot an expert lives in, when it was copied and which policy chose the victim never change a
// single bit of the result.
//
// Streams: misses (and prefetches) are copied by ONE dedicated copy stream, straight from the pinned arena
// into the destination slot (one hipMemcpyAsync of 1,769,728 B per expert, one event per copy). Two
// ordering rules make this race-free:
//   * use after copy : a compute launch that reads a slot first waits (hipStreamWaitEvent) for the copy
//                      event of that slot, unless the copy is already known complete;
//   * copy after use : a copy into a slot first makes the copy stream wait for the compute event of the
//                      last batch that read the slot, unless that batch is known complete.
// Slots acquired in the current batch are pinned (never victims), so a batch may use up to slots() experts;
// the engine sub-batches a layer whose distinct experts exceed that (never drops one).
//
// Policies: LRU (intrusive list) or LFU (ordered set of (use count, last use tick)); use counts persist
// across evictions and are the hot-expert profile (save/load, preload in profile order).
#pragma once
#include <hip/hip_runtime.h>

#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "arena.hpp"
#include "gpu_signal.hpp"
#include "host_arena.hpp"

namespace qsr {

enum class CachePolicy { LRU, LFU };

struct ExpertCacheStats {
  // index 0 = decode / verify forwards (M <= 8), 1 = prefill chunks (M > 8)
  uint64_t hits[2] = {0, 0}, misses[2] = {0, 0};
  uint64_t prefetch_issued = 0, prefetch_used = 0, prefetch_wasted = 0, prefetch_resident = 0;
  uint64_t copies = 0, bytes_h2d = 0, preload = 0;
  uint64_t copy_waits_on_compute = 0;  // copies that had to wait for an in-flight compute batch
  uint64_t staged_pageable = 0;        // records staged through the pinned double buffer (pageable arena)
  double host_issue_s = 0;             // host time spent in acquire/prefetch (bookkeeping + issuing copies)
};

class ExpertCache {
 public:
  ExpertCache(const HostArena& arena, DeviceArena& dev, int slots, CachePolicy policy, hipStream_t compute,
              hipStream_t copy);
  ~ExpertCache();
  ExpertCache(const ExpertCache&) = delete;
  ExpertCache& operator=(const ExpertCache&) = delete;

  struct Ref {
    const uint8_t* rec;
    uint64_t seq;  // copy sequence number the record depends on (0 = resident and complete)
    bool miss;
  };
  void set_phase(int p) { phase_ = p; }
  // All compute batches with epoch <= e are complete (the engine knows this after a host sync).
  void set_compute_done(uint64_t e) { if (e > compute_done_) compute_done_ = e; }
  uint64_t last_ended_epoch() const { return epoch_ - 1; }
  // Pin + return the record of (L, e) for the current batch; `uses` = rows using it (profile counts).
  Ref acquire(int L, int e, int uses);
  int pinned_in_batch() const { return pinned_; }
  // The current batch's kernels are enqueued on the compute stream: record its event (or emit a GpuSignal),
  // unpin its slots. Returns the signal value (0 in event mode).
  uint64_t batch_end();
  // Phase 6: compute-stream completion through GpuSignal instead of per-batch hipEventRecord (ROCm 7.1 heap leak).
  // `copy` signals copy completion on the copy stream (one emit per fill, so its value equals the copy sequence
  // number); waits on copies then happen on the host instead of hipStreamWaitEvent.
  void set_signal(GpuSignal* compute, GpuSignal* copy) { sig_ = compute; csig_ = copy; }
  // Copy (L, e) into an unpinned slot if absent (no pin, no use count). Returns true if a copy was issued.
  bool prefetch(int L, int e);
  bool resident(int L, int e) const { return slot_of_[size_t(key(L, e))] >= 0; }
  // Has copy `seq` completed? (event query, advances the known-complete mark)
  bool copy_done(uint64_t seq);
  // Make stream s wait for copy `seq` (no-op if known complete).
  void wait_copy(uint64_t seq, hipStream_t s);

  // ---- profile (use counts of every (layer, expert), QXPROF01 binary)
  bool load_profile(const std::string& path);  // false if the file does not exist
  void save_profile(const std::string& path) const;
  // Copy the hottest experts (descending count) into empty slots, at most n (all free slots if n < 0).
  int preload_hottest(int n = -1);
  const std::vector<uint64_t>& counts() const { return count_; }

  int slots() const { return nslots_; }
  CachePolicy policy() const { return policy_; }
  const ExpertCacheStats& stats() const { return st_; }
  int resident_count() const { return nslots_ - int(free_.size()); }

 private:
  static int key(int L, int e) { return L * kExperts + e; }
  const HostArena& arena_;
  hipStream_t cs_, cp_;
  int nslots_;
  CachePolicy policy_;
  uint8_t* base_ = nullptr;
  std::vector<int> slot_of_;        // key -> slot or -1
  std::vector<int> key_of_;         // slot -> key or -1
  std::vector<uint64_t> pin_epoch_; // slot -> epoch of last acquire (pinned while == epoch_)
  std::vector<uint64_t> use_epoch_; // slot -> epoch of the last batch that read it (0 = never)
  std::vector<uint64_t> ready_seq_; // slot -> copy seq that fills it
  std::vector<uint8_t> prefetched_; // slot filled by prefetch and not used yet
  std::vector<uint64_t> tick_;      // slot -> last use tick
  std::vector<uint64_t> count_;     // key -> use count (profile)
  std::vector<int> free_;
  // LRU list (head = most recent)
  std::vector<int> prev_, next_;
  int head_ = -1, tail_ = -1;
  // LFU order
  std::set<std::tuple<uint64_t, uint64_t, int>> lfu_;
  uint64_t tick_now_ = 0;
  uint64_t epoch_ = 1, compute_done_ = 0;
  int pinned_ = 0;
  int phase_ = 0;
  // event rings
  static constexpr int kRing = 1024;
  hipEvent_t copy_ev_[kRing] = {};
  hipEvent_t use_ev_[kRing] = {};
  uint64_t use_sig_[kRing] = {};  // signal mode: GpuSignal value emitted at the end of epoch e (index e % kRing)
  GpuSignal* sig_ = nullptr;
  GpuSignal* csig_ = nullptr;
  uint64_t copy_seq_ = 0, copy_done_ = 0;
  // pinned staging for pageable arena layers (double buffer)
  uint8_t* stage_[2] = {nullptr, nullptr};
  hipEvent_t stage_ev_[2] = {};
  bool stage_used_[2] = {false, false};
  int stage_i_ = 0;
  ExpertCacheStats st_;

  void lru_unlink(int s);
  void lru_front(int s);
  void order_remove(int s);
  void order_insert(int s);
  int victim();  // free or evictable (unpinned) slot, -1 if none
  void fill(int s, int L, int e, bool prefetch);
};

}  // namespace qsr
