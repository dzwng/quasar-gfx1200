#include "uring.hpp"

#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>

#include "common.hpp"

namespace qsr {

namespace {
int sys_setup(unsigned entries, io_uring_params* p) { return int(::syscall(__NR_io_uring_setup, entries, p)); }
int sys_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
  return int(::syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0));
}
template <class T>
T load_acquire(const T* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
template <class T>
void store_release(T* p, T v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
}  // namespace

BlockFile::BlockFile(const std::string& path, uint64_t size_bytes, bool want_uring) : path_(path) {
  fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
  if (fd_ < 0) fail("cannot create cold KV file " + path + ": " + std::strerror(errno));
  if (::ftruncate(fd_, off_t(size_bytes)) != 0) fail("ftruncate cold KV file: " + std::string(std::strerror(errno)));
  if (want_uring) {
    std::string why;
    if (!setup(why)) {
      if (ring_fd_ >= 0) ::close(ring_fd_);
      ring_fd_ = -1;
    }
  }
}

BlockFile::~BlockFile() {
  if (sqes_) ::munmap(sqes_, sqes_sz_);
  if (cq_ring_ && cq_ring_ != sq_ring_) ::munmap(cq_ring_, cq_ring_sz_);
  if (sq_ring_) ::munmap(sq_ring_, sq_ring_sz_);
  if (ring_fd_ >= 0) ::close(ring_fd_);
  if (fd_ >= 0) {
    ::close(fd_);
    ::unlink(path_.c_str());
  }
}

bool BlockFile::setup(std::string& why) {
  io_uring_params p{};
  ring_fd_ = sys_setup(64, &p);
  if (ring_fd_ < 0) { why = std::strerror(errno); return false; }
  entries_ = p.sq_entries;
  sq_ring_sz_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
  cq_ring_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
  const bool single = p.features & IORING_FEAT_SINGLE_MMAP;
  if (single) sq_ring_sz_ = cq_ring_sz_ = std::max(sq_ring_sz_, cq_ring_sz_);
  sq_ring_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
  if (sq_ring_ == MAP_FAILED) { sq_ring_ = nullptr; why = "mmap sq"; return false; }
  if (single) cq_ring_ = sq_ring_;
  else {
    cq_ring_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
    if (cq_ring_ == MAP_FAILED) { cq_ring_ = nullptr; why = "mmap cq"; return false; }
  }
  sqes_sz_ = p.sq_entries * sizeof(io_uring_sqe);
  sqes_ = ::mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES);
  if (sqes_ == MAP_FAILED) { sqes_ = nullptr; why = "mmap sqes"; return false; }
  auto* sq = static_cast<uint8_t*>(sq_ring_);
  auto* cq = static_cast<uint8_t*>(cq_ring_);
  sq_head_ = reinterpret_cast<unsigned*>(sq + p.sq_off.head);
  sq_tail_ = reinterpret_cast<unsigned*>(sq + p.sq_off.tail);
  sq_mask_ = reinterpret_cast<unsigned*>(sq + p.sq_off.ring_mask);
  sq_array_ = reinterpret_cast<unsigned*>(sq + p.sq_off.array);
  cq_head_ = reinterpret_cast<unsigned*>(cq + p.cq_off.head);
  cq_tail_ = reinterpret_cast<unsigned*>(cq + p.cq_off.tail);
  cq_mask_ = reinterpret_cast<unsigned*>(cq + p.cq_off.ring_mask);
  cqes_ = cq + p.cq_off.cqes;
  // probe: write + read back 16 bytes at offset 0
  try {
    alignas(16) uint8_t a[16], b[16];
    for (int i = 0; i < 16; ++i) a[i] = uint8_t(i * 7 + 1);
    Op w{0, a, 16, true};
    run_uring(&w, 1);
    Op r{0, b, 16, false};
    run_uring(&r, 1);
    if (std::memcmp(a, b, 16) != 0) { why = "probe mismatch"; return false; }
  } catch (const std::exception& ex) {
    why = ex.what();
    return false;
  }
  return true;
}

void BlockFile::run_uring(const Op* ops, int n) {
  int done = 0;
  auto* sqes = static_cast<io_uring_sqe*>(sqes_);
  auto* cqes = static_cast<io_uring_cqe*>(cqes_);
  while (done < n) {
    const int batch = std::min<int>(n - done, int(entries_));
    unsigned tail = load_acquire(sq_tail_);
    const unsigned mask = *sq_mask_;
    for (int i = 0; i < batch; ++i) {
      const Op& o = ops[done + i];
      const unsigned idx = tail & mask;
      io_uring_sqe* sqe = &sqes[idx];
      std::memset(sqe, 0, sizeof(*sqe));
      sqe->opcode = o.write ? IORING_OP_WRITE : IORING_OP_READ;
      sqe->fd = fd_;
      sqe->off = o.off;
      sqe->addr = reinterpret_cast<uint64_t>(o.buf);
      sqe->len = o.len;
      sqe->user_data = uint64_t(done + i);
      sq_array_[idx] = idx;
      ++tail;
    }
    store_release(sq_tail_, tail);
    int got = 0;
    unsigned to_submit = unsigned(batch);
    while (got < batch) {
      const int rc = sys_enter(ring_fd_, to_submit, unsigned(batch - got), IORING_ENTER_GETEVENTS);
      if (rc < 0) {
        if (errno == EINTR) continue;
        fail(std::string("io_uring_enter: ") + std::strerror(errno));
      }
      to_submit = 0;
      unsigned head = load_acquire(cq_head_);
      const unsigned ctail = load_acquire(cq_tail_);
      while (head != ctail) {
        const io_uring_cqe& c = cqes[head & *cq_mask_];
        if (c.res != int(ops[c.user_data].len))
          fail("cold KV io_uring transfer returned " + std::to_string(c.res));
        ++head;
        ++got;
      }
      store_release(cq_head_, head);
    }
    done += batch;
  }
}

void BlockFile::run_sync(const Op* ops, int n) {
  for (int i = 0; i < n; ++i) {
    const Op& o = ops[i];
    const ssize_t r = o.write ? ::pwrite(fd_, o.buf, o.len, off_t(o.off)) : ::pread(fd_, o.buf, o.len, off_t(o.off));
    if (r != ssize_t(o.len)) fail("cold KV pread/pwrite failed");
  }
}

void BlockFile::run(const Op* ops, int n) {
  if (n <= 0) return;
  if (ring_fd_ >= 0) run_uring(ops, n);
  else run_sync(ops, n);
}

}  // namespace qsr
