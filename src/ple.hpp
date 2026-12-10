// PLE / Engram (layer index 1): n-gram row ids (Qwen4ExpTextNGramEmbedding) and the row reader.
//
// Row ids: for token position p with history h[0..p]:
//   tok_s(p) = h[p-s] if p-s >= 0 and no EOS (248044) in h[p-s .. p-1], else EOS     (s = 0, 1, 2)
//   bigram  heads j = 0..7 : mixed = tok_0*m0 XOR tok_1*m1
//   trigram heads j = 8..15: mixed = tok_0*m0 XOR tok_1*m1 XOR tok_2*m2       (wrapping int64)
//   id_j = (mixed mod size_j, non-negative as torch.remainder) + offset_j
// m, size, offset are the checkpoint buffers (layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets).
//
// Reader: 16 rows x 128 B per token from the FP8 shard tensors, read in place from the model files with
// raw io_uring syscalls (no liburing) or a pread fallback behind the same interface.
#pragma once
#include <string>
#include <vector>

#include "safetensors.hpp"

namespace qsr {

struct PleHash {
  int64_t mult[3];
  int64_t sizes[kPleHeads];
  int64_t offs[kPleHeads];
  float weight_scale = 0.f;
  explicit PleHash(const ShardSet& st);
  // ids for position p of `hist` (hist.size() > p)
  void ids(const std::vector<int>& hist, int64_t p, int64_t out[kPleHeads]) const;
};

class PleReader {
 public:
  enum class Backend { IoUring, Pread };
  PleReader(const ShardSet& st, Backend want);
  ~PleReader();
  PleReader(const PleReader&) = delete;
  PleReader& operator=(const PleReader&) = delete;
  // rows[n] global row ids -> dst[n * 128]
  void read_rows(const int64_t* rows, int n, uint8_t* dst);
  // Asynchronous form (PLE prefetch before layer 0): submit() queues the reads (io_uring: as many as the
  // ring holds are in flight at once; the pread fallback reads synchronously here); wait() completes all of
  // them. rows/dst must stay valid until wait() returns. One request at a time.
  void submit(const int64_t* rows, int n, uint8_t* dst);
  void wait();
  bool pending() const { return pend_n_ > 0; }
  Backend backend() const { return backend_; }
  const char* backend_name() const { return backend_ == Backend::IoUring ? "io_uring" : "pread"; }
  const std::string& note() const { return note_; }

 private:
  struct Shard {
    int fd;
    size_t base;  // absolute file offset of row 0
  };
  std::vector<Shard> shards_;
  std::vector<int> fds_;  // one per distinct model file
  Backend backend_ = Backend::Pread;
  std::string note_;
  // io_uring state
  int ring_fd_ = -1;
  void* sq_ring_ = nullptr;
  void* cq_ring_ = nullptr;
  void* sqes_ = nullptr;
  size_t sq_ring_sz_ = 0, cq_ring_sz_ = 0, sqes_sz_ = 0;
  unsigned *sq_head_ = nullptr, *sq_tail_ = nullptr, *sq_mask_ = nullptr, *sq_array_ = nullptr;
  unsigned *cq_head_ = nullptr, *cq_tail_ = nullptr, *cq_mask_ = nullptr;
  void* cqes_ = nullptr;
  unsigned entries_ = 0;
  bool setup_uring(std::string& why);
  void read_uring(const int64_t* rows, int n, uint8_t* dst);
  // async state
  const int64_t* pend_rows_ = nullptr;
  uint8_t* pend_dst_ = nullptr;
  int pend_n_ = 0, pend_sub_ = 0, pend_done_ = 0;
  unsigned queue_more();  // queue pending reads while <= ring size are in flight (no syscall)
  void enter(unsigned min_complete);  // io_uring_enter (submit queued SQEs, optionally wait) + reap
  void read_pread(const int64_t* rows, int n, uint8_t* dst);
};

}  // namespace qsr
