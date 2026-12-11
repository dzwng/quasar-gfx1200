#include "expert_cache.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>

namespace qsr {

ExpertCache::ExpertCache(const HostArena& arena, DeviceArena& dev, int slots, CachePolicy policy, hipStream_t compute,
                         hipStream_t copy)
    : arena_(arena), cs_(compute), cp_(copy), nslots_(slots), policy_(policy) {
  if (nslots_ < 16) fail("expert cache: at least 16 slots are required");
  if (nslots_ > kLayers * kExperts) nslots_ = kLayers * kExperts;
  base_ = static_cast<uint8_t*>(dev.alloc(size_t(nslots_) * ExpertRecord::kBytes, "expert_slots"));
  slot_of_.assign(size_t(kLayers) * kExperts, -1);
  count_.assign(size_t(kLayers) * kExperts, 0);
  key_of_.assign(size_t(nslots_), -1);
  pin_epoch_.assign(size_t(nslots_), 0);
  use_epoch_.assign(size_t(nslots_), 0);
  ready_seq_.assign(size_t(nslots_), 0);
  prefetched_.assign(size_t(nslots_), 0);
  tick_.assign(size_t(nslots_), 0);
  prev_.assign(size_t(nslots_), -1);
  next_.assign(size_t(nslots_), -1);
  for (int i = nslots_ - 1; i >= 0; --i) free_.push_back(i);
  for (auto& e : copy_ev_) HIP_CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
  for (auto& e : use_ev_) HIP_CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
  bool any_pageable = false;
  for (int L = 0; L < kLayers; ++L) any_pageable |= !arena_.pinned(L);
  if (any_pageable) {
    for (int i = 0; i < 2; ++i) {
      // coherent: the copy kernel reads it after host writes (never stale in GPU caches)
      HIP_CHECK(hipHostMalloc(reinterpret_cast<void**>(&stage_[i]), ExpertRecord::kBytes, hipHostMallocCoherent));
      HIP_CHECK(hipEventCreateWithFlags(&stage_ev_[i], hipEventDisableTiming));
    }
  }
}

ExpertCache::~ExpertCache() {
  if (cp_) (void)hipStreamSynchronize(cp_);
  for (auto& e : copy_ev_)
    if (e) (void)hipEventDestroy(e);
  for (auto& e : use_ev_)
    if (e) (void)hipEventDestroy(e);
  for (int i = 0; i < 2; ++i) {
    if (stage_[i]) (void)hipHostFree(stage_[i]);
    if (stage_ev_[i]) (void)hipEventDestroy(stage_ev_[i]);
  }
}

// ------------------------------------------------------------------ ordering structures
void ExpertCache::lru_unlink(int s) {
  const int p = prev_[size_t(s)], n = next_[size_t(s)];
  if (p >= 0) next_[size_t(p)] = n;
  else if (head_ == s) head_ = n;
  if (n >= 0) prev_[size_t(n)] = p;
  else if (tail_ == s) tail_ = p;
  prev_[size_t(s)] = next_[size_t(s)] = -1;
}
void ExpertCache::lru_front(int s) {
  prev_[size_t(s)] = -1;
  next_[size_t(s)] = head_;
  if (head_ >= 0) prev_[size_t(head_)] = s;
  head_ = s;
  if (tail_ < 0) tail_ = s;
}
void ExpertCache::order_remove(int s) {
  if (policy_ == CachePolicy::LRU) lru_unlink(s);
  else lfu_.erase({count_[size_t(key_of_[size_t(s)])], tick_[size_t(s)], s});
}
void ExpertCache::order_insert(int s) {
  if (policy_ == CachePolicy::LRU) lru_front(s);
  else lfu_.insert({count_[size_t(key_of_[size_t(s)])], tick_[size_t(s)], s});
}

int ExpertCache::victim() {
  if (!free_.empty()) {
    const int s = free_.back();
    free_.pop_back();
    return s;
  }
  int s = -1;
  if (policy_ == CachePolicy::LRU) {
    for (s = tail_; s >= 0 && pin_epoch_[size_t(s)] == epoch_; s = prev_[size_t(s)]) {}
  } else {
    for (auto it = lfu_.begin(); it != lfu_.end(); ++it)
      if (pin_epoch_[size_t(std::get<2>(*it))] != epoch_) { s = std::get<2>(*it); break; }
  }
  if (s < 0) return -1;
  order_remove(s);
  const int old = key_of_[size_t(s)];
  slot_of_[size_t(old)] = -1;
  key_of_[size_t(s)] = -1;
  if (prefetched_[size_t(s)]) {
    ++st_.prefetch_wasted;
    prefetched_[size_t(s)] = 0;
  }
  return s;
}

// copy record (L, e) into slot s on the copy stream (copy-after-use ordering, one event per copy)
void ExpertCache::fill(int s, int L, int e, bool prefetch) {
  const uint64_t ue = use_epoch_[size_t(s)];
  if (ue > compute_done_) {
    if (sig_) {  // signal mode: the host waits until the compute batch that last read slot s has completed
      sig_->wait(use_sig_[ue % kRing]);
      compute_done_ = ue;
    } else {
      HIP_CHECK(hipStreamWaitEvent(cp_, use_ev_[ue % kRing], 0));
    }
    ++st_.copy_waits_on_compute;
  }
  uint8_t* dst = base_ + size_t(s) * ExpertRecord::kBytes;
  const uint8_t* src = arena_.record(L, e);
  if (!arena_.pinned(L)) {  // pageable remainder: stage through the pinned double buffer
    const int b = stage_i_;
    stage_i_ ^= 1;
    if (stage_used_[b]) HIP_CHECK(hipEventSynchronize(stage_ev_[b]));
    std::memcpy(stage_[b], src, ExpertRecord::kBytes);
    k::copy_bytes(dst, stage_[b], ExpertRecord::kBytes, cp_);
    HIP_CHECK(hipEventRecord(stage_ev_[b], cp_));
    stage_used_[b] = true;
    ++st_.staged_pageable;
  } else {
    k::copy_bytes(dst, src, ExpertRecord::kBytes, cp_);  // kernel copy over PCIe (no runtime heap leak)
  }
  const uint64_t seq = ++copy_seq_;
  if (csig_) {  // signal mode: no event ring, the signal value is the sequence number
    if (csig_->emit(cp_) != seq) fail("expert cache: copy signal out of step");
  } else {
    if (seq > uint64_t(kRing) && seq - kRing > copy_done_) {  // ring slot still pending: wait for it
      HIP_CHECK(hipEventSynchronize(copy_ev_[seq % kRing]));
      copy_done_ = seq - kRing;
    }
    HIP_CHECK(hipEventRecord(copy_ev_[seq % kRing], cp_));
  }
  ready_seq_[size_t(s)] = seq;
  use_epoch_[size_t(s)] = 0;
  const int k = key(L, e);
  slot_of_[size_t(k)] = s;
  key_of_[size_t(s)] = k;
  prefetched_[size_t(s)] = prefetch ? 1 : 0;
  ++st_.copies;
  st_.bytes_h2d += ExpertRecord::kBytes;
}

ExpertCache::Ref ExpertCache::acquire(int L, int e, int uses) {
  const double t0 = now_s();
  const int k = key(L, e);
  int s = slot_of_[size_t(k)];
  bool miss = false;
  if (s >= 0) {
    ++st_.hits[phase_];
    order_remove(s);
    if (prefetched_[size_t(s)]) {
      ++st_.prefetch_used;
      prefetched_[size_t(s)] = 0;
    }
  } else {
    ++st_.misses[phase_];
    miss = true;
    s = victim();
    if (s < 0) fail("expert cache: every slot is pinned by the current batch (engine must sub-batch)");
    fill(s, L, e, false);
  }
  count_[size_t(k)] += uint64_t(std::max(1, uses));
  tick_[size_t(s)] = ++tick_now_;
  order_insert(s);
  if (pin_epoch_[size_t(s)] != epoch_) {
    pin_epoch_[size_t(s)] = epoch_;
    ++pinned_;
  }
  use_epoch_[size_t(s)] = epoch_;
  const uint64_t seq = ready_seq_[size_t(s)];
  st_.host_issue_s += now_s() - t0;
  return Ref{base_ + size_t(s) * ExpertRecord::kBytes, seq > copy_done_ ? seq : 0, miss};
}

uint64_t ExpertCache::batch_end() {
  const uint64_t ep = epoch_;
  if (ep > uint64_t(kRing) && ep - kRing > compute_done_) {
    if (sig_) sig_->wait(use_sig_[ep % kRing]);
    else HIP_CHECK(hipEventSynchronize(use_ev_[ep % kRing]));
    compute_done_ = ep - kRing;
  }
  uint64_t v = 0;
  if (sig_) use_sig_[ep % kRing] = v = sig_->emit(cs_);
  else HIP_CHECK(hipEventRecord(use_ev_[ep % kRing], cs_));
  ++epoch_;
  pinned_ = 0;
  return v;
}

bool ExpertCache::prefetch(int L, int e) {
  const int k = key(L, e);
  if (slot_of_[size_t(k)] >= 0) {
    ++st_.prefetch_resident;
    return false;
  }
  const double t0 = now_s();
  const int s = victim();
  if (s < 0) return false;
  fill(s, L, e, true);
  tick_[size_t(s)] = ++tick_now_;
  order_insert(s);
  ++st_.prefetch_issued;
  st_.host_issue_s += now_s() - t0;
  return true;
}

bool ExpertCache::copy_done(uint64_t seq) {
  if (csig_) {
    const uint64_t v = *csig_->host;
    if (v > copy_done_) copy_done_ = v;
    return seq <= copy_done_;
  }
  while (copy_done_ < copy_seq_ && copy_done_ < seq) {
    const hipError_t r = hipEventQuery(copy_ev_[(copy_done_ + 1) % kRing]);
    if (r == hipSuccess) ++copy_done_;
    else if (r == hipErrorNotReady) break;
    else HIP_CHECK(r);
  }
  return seq <= copy_done_;
}

void ExpertCache::wait_copy(uint64_t seq, hipStream_t s) {
  if (seq == 0 || seq <= copy_done_) return;
  if (csig_) {  // host-side wait: the compute kernels are enqueued only after the copy has completed
    csig_->wait(seq);
    copy_done_ = seq;
    return;
  }
  HIP_CHECK(hipStreamWaitEvent(s, copy_ev_[seq % kRing], 0));
}

// ------------------------------------------------------------------ profile
namespace {
constexpr char kProfMagic[8] = {'Q', 'X', 'P', 'R', 'O', 'F', '0', '1'};
}

bool ExpertCache::load_profile(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  char m[8];
  int32_t h[2];
  bool ok = std::fread(m, 1, 8, f) == 8 && std::memcmp(m, kProfMagic, 8) == 0 && std::fread(h, 4, 2, f) == 2 &&
            h[0] == kLayers && h[1] == kExperts;
  std::vector<uint64_t> c(size_t(kLayers) * kExperts);
  ok = ok && std::fread(c.data(), 8, c.size(), f) == c.size();
  std::fclose(f);
  if (!ok) fail("expert profile " + path + " is not a QXPROF01 file for 40 x 256 experts");
  if (resident_count() > 0) fail("load_profile must run before any expert is resident");
  count_ = c;
  return true;
}

void ExpertCache::save_profile(const std::string& path) const {
  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) fail("cannot write expert profile " + tmp);
  const int32_t h[2] = {kLayers, kExperts};
  std::fwrite(kProfMagic, 1, 8, f);
  std::fwrite(h, 4, 2, f);
  std::fwrite(count_.data(), 8, count_.size(), f);
  if (std::fclose(f) != 0) fail("write error on " + tmp);
  if (std::rename(tmp.c_str(), path.c_str()) != 0) fail("cannot rename " + tmp + " -> " + path);
}

int ExpertCache::preload_hottest(int n) {
  std::vector<int> keys(size_t(kLayers) * kExperts);
  std::iota(keys.begin(), keys.end(), 0);
  // hottest first; ties -> lower key. Only experts with a non-zero count are preloaded.
  std::stable_sort(keys.begin(), keys.end(), [&](int a, int b) { return count_[size_t(a)] > count_[size_t(b)]; });
  int lim = int(free_.size());
  if (n >= 0) lim = std::min(lim, n);
  std::vector<int> chosen;
  for (int k : keys) {
    if (int(chosen.size()) >= lim || count_[size_t(k)] == 0) break;
    if (slot_of_[size_t(k)] < 0) chosen.push_back(k);
  }
  // insert coldest first so that the hottest are the most recent under LRU
  for (auto it = chosen.rbegin(); it != chosen.rend(); ++it) {
    const int s = victim();
    if (s < 0) break;
    fill(s, *it / kExperts, *it % kExperts, false);
    tick_[size_t(s)] = ++tick_now_;
    order_insert(s);
    ++st_.preload;
  }
  HIP_CHECK(hipStreamSynchronize(cp_));
  copy_done(copy_seq_);
  return int(chosen.size());
}

}  // namespace qsr
