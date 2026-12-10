// Device memory: bump allocation from big hipMalloc blocks, accounted per category.
#pragma once
#include <chrono>
#include <string>
#include <utility>
#include <vector>

#include "common.hpp"

namespace qsr {

class DeviceArena {
 public:
  DeviceArena() = default;
  ~DeviceArena();
  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;
  void* alloc(size_t bytes, const std::string& cat);
  template <class T>
  T* alloc_n(size_t n, const std::string& cat) { return static_cast<T*>(alloc(n * sizeof(T), cat)); }
  size_t total() const { return total_; }
  const std::vector<std::pair<std::string, size_t>>& by_category() const { return cats_; }

 private:
  std::vector<void*> blocks_;
  uint8_t* cur_ = nullptr;
  size_t left_ = 0, total_ = 0;
  std::vector<std::pair<std::string, size_t>> cats_;
};

inline double now_s() {
  return double(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count()) * 1e-9;
}

// MemAvailable from /proc/meminfo (bytes), -1 if unreadable
long long mem_available_bytes();

}  // namespace qsr
