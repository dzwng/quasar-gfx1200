#include "arena.hpp"

#include <algorithm>
#include <fstream>

namespace qsr {

namespace {
constexpr size_t kArenaBlock = 256ull << 20;
constexpr size_t kAlign = 256;
}  // namespace

DeviceArena::~DeviceArena() {
  for (void* p : blocks_) (void)hipFree(p);
}

void* DeviceArena::alloc(size_t bytes, const std::string& cat) {
  bytes = (bytes + kAlign - 1) / kAlign * kAlign;
  if (bytes == 0) bytes = kAlign;
  void* p = nullptr;
  if (bytes > kArenaBlock / 4) {  // dedicated allocation
    HIP_CHECK(hipMalloc(&p, bytes));
    blocks_.push_back(p);
  } else {
    if (bytes > left_) {
      HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&cur_), kArenaBlock));
      blocks_.push_back(cur_);
      left_ = kArenaBlock;
    }
    p = cur_;
    cur_ += bytes;
    left_ -= bytes;
  }
  total_ += bytes;
  auto it = std::find_if(cats_.begin(), cats_.end(), [&](auto& c) { return c.first == cat; });
  if (it == cats_.end()) cats_.push_back({cat, bytes});
  else it->second += bytes;
  return p;
}

long long mem_available_bytes() {
  std::ifstream in("/proc/meminfo");
  std::string k;
  long long v;
  std::string unit;
  while (in >> k >> v >> unit)
    if (k == "MemAvailable:") return v * 1024;
  return -1;
}

}  // namespace qsr
