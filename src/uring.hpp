// Fixed-offset block file for the cold KV tier (NVMe), driven by raw io_uring syscalls
// (<linux/io_uring.h>, no liburing) with a pread/pwrite fallback behind the same interface.
// The file is created sparse (ftruncate) and deleted on destruction.
#pragma once
#include <cstdint>
#include <string>

namespace qsr {

class BlockFile {
 public:
  struct Op {
    uint64_t off;
    void* buf;
    uint32_t len;
    bool write;
  };
  BlockFile(const std::string& path, uint64_t size_bytes, bool want_uring = true);
  ~BlockFile();
  BlockFile(const BlockFile&) = delete;
  BlockFile& operator=(const BlockFile&) = delete;
  // submit all ops, wait for all; aborts on a short / failed transfer
  void run(const Op* ops, int n);
  const char* backend() const { return ring_fd_ >= 0 ? "io_uring" : "pread/pwrite"; }
  const std::string& path() const { return path_; }

 private:
  std::string path_;
  int fd_ = -1;
  int ring_fd_ = -1;
  void *sq_ring_ = nullptr, *cq_ring_ = nullptr, *sqes_ = nullptr;
  size_t sq_ring_sz_ = 0, cq_ring_sz_ = 0, sqes_sz_ = 0;
  unsigned *sq_head_ = nullptr, *sq_tail_ = nullptr, *sq_mask_ = nullptr, *sq_array_ = nullptr;
  unsigned *cq_head_ = nullptr, *cq_tail_ = nullptr, *cq_mask_ = nullptr;
  void* cqes_ = nullptr;
  unsigned entries_ = 0;
  bool setup(std::string& why);
  void run_uring(const Op* ops, int n);
  void run_sync(const Op* ops, int n);
};

}  // namespace qsr
