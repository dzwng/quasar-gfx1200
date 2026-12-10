// Read-only, zero-copy access to all safetensors shards of a model directory (mmap; one header parse
// per shard at start). Typed accessors check dtype and shape against what the caller expects.
#pragma once
#include <string>
#include <unordered_map>
#include <vector>

#include "common.hpp"

namespace qsr {

enum class DType { BF16, F32, F16, I64, U8, F8_E4M3, OTHER };
const char* dtype_name(DType d);

struct TensorInfo {
  DType dtype = DType::OTHER;
  std::vector<int64_t> shape;
  int shard = -1;
  size_t offset = 0;  // absolute byte offset in the shard file
  size_t nbytes = 0;
  const uint8_t* data = nullptr;  // into the shard mmap
};

class ShardSet {
 public:
  explicit ShardSet(const std::string& model_dir);
  ~ShardSet();
  ShardSet(const ShardSet&) = delete;
  ShardSet& operator=(const ShardSet&) = delete;

  bool has(const std::string& name) const { return t_.count(name) != 0; }
  const TensorInfo& info(const std::string& name) const;
  size_t count() const { return t_.size(); }
  size_t total_bytes() const;
  const std::string& shard_path(int i) const { return paths_[i]; }
  int num_shards() const { return int(paths_.size()); }
  double parse_seconds() const { return parse_s_; }

  // Typed accessors (abort with a clear message on dtype/shape mismatch). `shape` = expected, {} = scalar.
  const uint16_t* bf16(const std::string& name, std::initializer_list<int64_t> shape) const;
  const uint8_t* u8(const std::string& name, std::initializer_list<int64_t> shape) const;
  const uint8_t* f8(const std::string& name, std::initializer_list<int64_t> shape) const;
  const float* f32(const std::string& name, std::initializer_list<int64_t> shape) const;
  const int64_t* i64(const std::string& name, std::initializer_list<int64_t> shape) const;
  float f32_scalar(const std::string& name) const { return *f32(name, {}); }
  // Release the page-cache pages of a tensor's byte range (madvise(DONTNEED) on our mapping +
  // posix_fadvise(DONTNEED) on the file). Data stays readable (re-faulted from disk on next access).
  void drop_pages(const TensorInfo& ti) const;
  void drop_pages(const std::string& name) const { drop_pages(info(name)); }

 private:
  struct Map {
    int fd = -1;
    size_t size = 0;
    const uint8_t* base = nullptr;
  };
  std::vector<std::string> paths_;
  std::vector<Map> maps_;
  std::unordered_map<std::string, TensorInfo> t_;
  double parse_s_ = 0;
  const TensorInfo& check(const std::string& name, DType dt, std::initializer_list<int64_t> shape) const;
};

// "model.language_model." prefix helper
inline std::string LM(const std::string& s) { return "model.language_model." + s; }

}  // namespace qsr
