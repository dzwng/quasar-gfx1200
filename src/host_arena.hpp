// Pinned host expert arena (ARCHITECTURE_LOCK §4.2, Phase 3 deliverable A).
//
// All 10,240 routed experts live in host memory as ONE contiguous ExpertRecord (expert_pack.hpp) each, i.e.
// byte copies of the checkpoint's NVFP4 data in exactly the VRAM slot layout, so a cache miss is a single
// hipMemcpyAsync from here into the slot. Memory is pinned through hipHostMalloc (ulimit -l is 8 MiB, mlock
// is not an option) in per-layer chunks of 256 records (432 MiB): record(L, e) = chunk[L] + e * kBytes.
//
// Build: the expert byte ranges of the shards are read sequentially in large windows by a few threads with
// O_DIRECT (no page-cache pollution, so filling 16.9 GiB never pushes the host into swap), and every
// tensor piece is scattered to its record. Fallback when O_DIRECT is refused: buffered pread +
// posix_fadvise(DONTNEED) on each window after it is consumed.
//
// If a chunk cannot be pinned, it is kept pageable (plain aligned allocation) and marked so; the expert
// cache then stages such records through a small pinned double buffer (cost documented in BLOCKERS.md
// if it ever happens). --arena-pageable-layers N forces this for the first N layers (test switch).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "expert_pack.hpp"
#include "safetensors.hpp"

namespace qsr {

struct HostArenaConfig {
  int threads = 4;
  size_t window_bytes = 32ull << 20;
  bool direct_io = true;
  int force_pageable_layers = 0;  // test switch
  bool verbose = true;
};

struct HostArenaStats {
  double alloc_s = 0, fill_s = 0;
  size_t bytes_read = 0, pieces = 0;
  int pinned_layers = 0, pageable_layers = 0;
  bool direct_io = false;
  long long mem_available_before = 0, mem_available_after = 0;
};

class HostArena {
 public:
  // Checks MemAvailable >= arena + min_free_after bytes before allocating (refuses otherwise).
  HostArena(const ShardSet& st, const HostArenaConfig& cfg, long long min_free_after);
  ~HostArena();
  HostArena(const HostArena&) = delete;
  HostArena& operator=(const HostArena&) = delete;

  const uint8_t* record(int L, int e) const { return chunks_[size_t(L)] + size_t(e) * ExpertRecord::kBytes; }
  bool pinned(int L) const { return pinned_[size_t(L)] != 0; }
  static constexpr size_t bytes() { return size_t(kLayers) * kExperts * ExpertRecord::kBytes; }
  const HostArenaStats& stats() const { return st_; }

  // Byte-compare n records (all if n <= 0 or n >= 10240; otherwise a deterministic spread) against
  // pack_expert() from the mmap (uses page cache for the compared ranges, dropped afterwards).
  // Returns the number of mismatching records.
  int verify(const ShardSet& st, int n, int* checked = nullptr) const;
  // FNV-1a 64 over every record in (layer, expert) order (for reports / optional persistent copies).
  uint64_t checksum() const;

 private:
  std::vector<uint8_t*> chunks_;
  std::vector<uint8_t> pinned_;
  HostArenaStats st_;
  void fill(const ShardSet& st, const HostArenaConfig& cfg);
};

}  // namespace qsr
