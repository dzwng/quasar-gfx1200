#include "ple.hpp"

#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <map>

namespace qsr {

// ============================================================ hash
PleHash::PleHash(const ShardSet& st) {
  const std::string p = LM("layers.1.ple.ple_embedding.");
  const int64_t* m = st.i64(p + "layer_multipliers", {3});
  const int64_t* s = st.i64(p + "ngram_heads_vocab_sizes", {kPleHeads});
  const int64_t* o = st.i64(p + "ngram_heads_offsets", {kPleHeads});
  for (int i = 0; i < 3; ++i) mult[i] = m[i];
  for (int i = 0; i < kPleHeads; ++i) { sizes[i] = s[i]; offs[i] = o[i]; }
  weight_scale = *st.f32(p + "ngram_embedding.weight_scale", {1});
}

void PleHash::ids(const std::vector<int>& h, int64_t p, int64_t out[kPleHeads]) const {
  int64_t tok[3];
  for (int s = 0; s < 3; ++s) {
    int64_t v = kEos;
    if (p - s >= 0) {
      bool eos_between = false;
      for (int64_t j = p - s; j < p; ++j) eos_between |= (h[j] == kEos);
      if (!eos_between) v = h[p - s];
    }
    tok[s] = v;
  }
  auto mul = [](int64_t a, int64_t b) { return int64_t(uint64_t(a) * uint64_t(b)); };  // wrapping int64
  const int64_t bi = mul(tok[0], mult[0]) ^ mul(tok[1], mult[1]);
  const int64_t tri = bi ^ mul(tok[2], mult[2]);
  for (int j = 0; j < kPleHeads; ++j) {
    int64_t mixed = j < 8 ? bi : tri;
    int64_t r = mixed % sizes[j];
    if (r < 0) r += sizes[j];
    out[j] = r + offs[j];
  }
}

// ============================================================ reader
PleReader::PleReader(const ShardSet& st, Backend want) {
  std::map<int, int> fd_of_shard;
  for (int i = 0; i < kPleShards; ++i) {
    const TensorInfo& ti =
        st.info(LM("layers.1.ple.ple_embedding.ngram_embedding.shard_" + std::to_string(i) + ".weight"));
    if (ti.dtype != DType::F8_E4M3 || ti.shape.size() != 2 || ti.shape[0] != kPleRowsPerShard ||
        ti.shape[1] != kPleRowBytes)
      fail("unexpected PLE shard tensor layout");
    auto it = fd_of_shard.find(ti.shard);
    if (it == fd_of_shard.end()) {
      int fd = ::open(st.shard_path(ti.shard).c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) fail("cannot open " + st.shard_path(ti.shard));
      fds_.push_back(fd);
      it = fd_of_shard.emplace(ti.shard, fd).first;
    }
    shards_.push_back({it->second, ti.offset});
  }
  if (want == Backend::IoUring) {
    std::string why;
    if (setup_uring(why)) backend_ = Backend::IoUring;
    else note_ = "io_uring unavailable (" + why + "), using pread";
  }
}

PleReader::~PleReader() {
  if (sqes_) ::munmap(sqes_, sqes_sz_);
  if (cq_ring_ && cq_ring_ != sq_ring_) ::munmap(cq_ring_, cq_ring_sz_);
  if (sq_ring_) ::munmap(sq_ring_, sq_ring_sz_);
  if (ring_fd_ >= 0) ::close(ring_fd_);
  for (int fd : fds_) ::close(fd);
}

namespace {
int sys_io_uring_setup(unsigned entries, io_uring_params* p) {
  return int(::syscall(__NR_io_uring_setup, entries, p));
}
int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
  return int(::syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0));
}
template <class T>
T load_acquire(const T* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
template <class T>
void store_release(T* p, T v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
}  // namespace

bool PleReader::setup_uring(std::string& why) {
  io_uring_params p{};
  entries_ = 4096;  // a whole prefill chunk's reads (<= 256 rows x 16) in flight at once
  ring_fd_ = sys_io_uring_setup(entries_, &p);
  if (ring_fd_ < 0) {
    p = io_uring_params{};
    entries_ = 64;
    ring_fd_ = sys_io_uring_setup(entries_, &p);
  }
  if (ring_fd_ < 0) {
    why = std::string("io_uring_setup: ") + std::strerror(errno);
    ring_fd_ = -1;
    return false;
  }
  entries_ = p.sq_entries;
  sq_ring_sz_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
  cq_ring_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
  const bool single = p.features & IORING_FEAT_SINGLE_MMAP;
  if (single) sq_ring_sz_ = cq_ring_sz_ = std::max(sq_ring_sz_, cq_ring_sz_);
  sq_ring_ = ::mmap(nullptr, sq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_,
                    IORING_OFF_SQ_RING);
  if (sq_ring_ == MAP_FAILED) { sq_ring_ = nullptr; why = "mmap sq ring"; return false; }
  if (single) cq_ring_ = sq_ring_;
  else {
    cq_ring_ = ::mmap(nullptr, cq_ring_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_,
                      IORING_OFF_CQ_RING);
    if (cq_ring_ == MAP_FAILED) { cq_ring_ = nullptr; why = "mmap cq ring"; return false; }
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
  // probe: one real read must succeed (catches seccomp / disabled io_uring at submit time)
  uint8_t tmp[kPleRowBytes];
  int64_t row0 = 0;
  try {
    read_uring(&row0, 1, tmp);
  } catch (const std::exception& ex) {
    why = ex.what();
    return false;
  }
  return true;
}

void PleReader::read_uring(const int64_t* rows, int n, uint8_t* dst) {
  int done = 0;
  while (done < n) {
    const int batch = std::min<int>(n - done, int(entries_));
    unsigned tail = load_acquire(sq_tail_);
    const unsigned mask = *sq_mask_;
    auto* sqes = static_cast<io_uring_sqe*>(sqes_);
    for (int i = 0; i < batch; ++i) {
      const int64_t r = rows[done + i];
      const Shard& sh = shards_[size_t(r / kPleRowsPerShard)];
      const unsigned idx = tail & mask;
      io_uring_sqe* sqe = &sqes[idx];
      std::memset(sqe, 0, sizeof(*sqe));
      sqe->opcode = IORING_OP_READ;
      sqe->fd = sh.fd;
      sqe->off = sh.base + uint64_t(r % kPleRowsPerShard) * kPleRowBytes;
      sqe->addr = reinterpret_cast<uint64_t>(dst + size_t(done + i) * kPleRowBytes);
      sqe->len = kPleRowBytes;
      sqe->user_data = uint64_t(done + i);
      sq_array_[idx] = idx;
      ++tail;
    }
    store_release(sq_tail_, tail);
    int got = 0;
    unsigned to_submit = unsigned(batch);
    while (got < batch) {
      int rc = sys_io_uring_enter(ring_fd_, to_submit, unsigned(batch - got), IORING_ENTER_GETEVENTS);
      if (rc < 0) {
        if (errno == EINTR) continue;
        fail(std::string("io_uring_enter: ") + std::strerror(errno));
      }
      to_submit = 0;
      unsigned head = load_acquire(cq_head_);
      const unsigned ctail = load_acquire(cq_tail_);
      auto* cqes = static_cast<io_uring_cqe*>(cqes_);
      while (head != ctail) {
        const io_uring_cqe& c = cqes[head & *cq_mask_];
        if (c.res != kPleRowBytes)
          fail("io_uring read of PLE row " + std::to_string(rows[c.user_data]) + " returned " + std::to_string(c.res));
        ++head;
        ++got;
      }
      store_release(cq_head_, head);
    }
    done += batch;
  }
}

void PleReader::read_pread(const int64_t* rows, int n, uint8_t* dst) {
  for (int i = 0; i < n; ++i) {
    const Shard& sh = shards_[size_t(rows[i] / kPleRowsPerShard)];
    const off_t off = off_t(sh.base + uint64_t(rows[i] % kPleRowsPerShard) * kPleRowBytes);
    ssize_t got = ::pread(sh.fd, dst + size_t(i) * kPleRowBytes, kPleRowBytes, off);
    if (got != kPleRowBytes) fail("pread of PLE row failed");
  }
}

unsigned PleReader::queue_more() {
  unsigned tail = load_acquire(sq_tail_);
  const unsigned mask = *sq_mask_;
  auto* sqes = static_cast<io_uring_sqe*>(sqes_);
  unsigned q = 0;
  while (pend_sub_ < pend_n_ && pend_sub_ - pend_done_ < int(entries_)) {
    const int64_t r = pend_rows_[pend_sub_];
    const Shard& sh = shards_[size_t(r / kPleRowsPerShard)];
    const unsigned idx = tail & mask;
    io_uring_sqe* sqe = &sqes[idx];
    std::memset(sqe, 0, sizeof(*sqe));
    sqe->opcode = IORING_OP_READ;
    sqe->fd = sh.fd;
    sqe->off = sh.base + uint64_t(r % kPleRowsPerShard) * kPleRowBytes;
    sqe->addr = reinterpret_cast<uint64_t>(pend_dst_ + size_t(pend_sub_) * kPleRowBytes);
    sqe->len = kPleRowBytes;
    sqe->user_data = uint64_t(pend_sub_);
    sq_array_[idx] = idx;
    ++tail;
    ++pend_sub_;
    ++q;
  }
  store_release(sq_tail_, tail);
  return q;
}

void PleReader::enter(unsigned min_complete) {
  for (;;) {
    const unsigned to_submit = load_acquire(sq_tail_) - load_acquire(sq_head_);
    if (to_submit == 0 && min_complete == 0) break;
    const int rc = sys_io_uring_enter(ring_fd_, to_submit, min_complete, min_complete ? IORING_ENTER_GETEVENTS : 0);
    if (rc < 0) {
      if (errno == EINTR) continue;
      fail(std::string("io_uring_enter: ") + std::strerror(errno));
    }
    break;
  }
  unsigned head = load_acquire(cq_head_);
  const unsigned ctail = load_acquire(cq_tail_);
  auto* cqes = static_cast<io_uring_cqe*>(cqes_);
  while (head != ctail) {
    const io_uring_cqe& c = cqes[head & *cq_mask_];
    if (c.res != kPleRowBytes)
      fail("io_uring read of PLE row " + std::to_string(pend_rows_[c.user_data]) + " returned " + std::to_string(c.res));
    ++head;
    ++pend_done_;
  }
  store_release(cq_head_, head);
}

void PleReader::submit(const int64_t* rows, int n, uint8_t* dst) {
  if (pend_n_) wait();
  for (int i = 0; i < n; ++i)
    if (rows[i] < 0 || rows[i] >= int64_t(kPleShards) * kPleRowsPerShard) fail("PLE row id out of range");
  if (n <= 0) return;
  if (backend_ != Backend::IoUring) {
    read_pread(rows, n, dst);
    return;
  }
  pend_rows_ = rows;
  pend_dst_ = dst;
  pend_n_ = n;
  pend_sub_ = pend_done_ = 0;
  queue_more();
  enter(0);
}

void PleReader::wait() {
  if (!pend_n_) return;
  while (pend_done_ < pend_n_) {
    queue_more();
    enter(1);
  }
  pend_n_ = 0;
}

void PleReader::read_rows(const int64_t* rows, int n, uint8_t* dst) {
  if (pend_n_) wait();
  for (int i = 0; i < n; ++i)
    if (rows[i] < 0 || rows[i] >= int64_t(kPleShards) * kPleRowsPerShard) fail("PLE row id out of range");
  if (backend_ == Backend::IoUring) read_uring(rows, n, dst);
  else read_pread(rows, n, dst);
}

}  // namespace qsr
