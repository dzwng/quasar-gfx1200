#include "safetensors.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>

namespace qsr {

const char* dtype_name(DType d) {
  switch (d) {
    case DType::BF16: return "BF16";
    case DType::F32: return "F32";
    case DType::F16: return "F16";
    case DType::I64: return "I64";
    case DType::U8: return "U8";
    case DType::F8_E4M3: return "F8_E4M3";
    default: return "OTHER";
  }
}

namespace {
DType parse_dtype(const std::string& s) {
  if (s == "BF16") return DType::BF16;
  if (s == "F32") return DType::F32;
  if (s == "F16") return DType::F16;
  if (s == "I64") return DType::I64;
  if (s == "U8") return DType::U8;
  if (s == "F8_E4M3") return DType::F8_E4M3;
  return DType::OTHER;
}

// Minimal streaming parser for the safetensors header: {"name": {"dtype": "..", "shape": [..],
// "data_offsets": [a, b]}, "__metadata__": {...}}. Unknown values are skipped generically.
class HeaderParser {
 public:
  HeaderParser(const char* s, size_t n) : s_(s), n_(n) {}
  template <class F>
  void parse(F&& on_tensor) {
    expect('{');
    if (peek() == '}') return;
    for (;;) {
      std::string key = str();
      expect(':');
      if (key == "__metadata__") {
        skip_value();
      } else {
        std::string dtype;
        std::vector<int64_t> shape, offs;
        expect('{');
        if (peek() != '}') {
          for (;;) {
            std::string k = str();
            expect(':');
            if (k == "dtype") dtype = str();
            else if (k == "shape") shape = int_array();
            else if (k == "data_offsets") offs = int_array();
            else skip_value();
            if (peek() == ',') { ++i_; continue; }
            break;
          }
        }
        expect('}');
        if (offs.size() != 2) fail("safetensors header: tensor " + key + " without data_offsets");
        on_tensor(key, dtype, shape, offs[0], offs[1]);
      }
      if (peek() == ',') { ++i_; continue; }
      expect('}');
      return;
    }
  }

 private:
  const char* s_;
  size_t n_, i_ = 0;
  void ws() {
    while (i_ < n_ && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
  }
  char peek() {
    ws();
    if (i_ >= n_) fail("safetensors header: unexpected end");
    return s_[i_];
  }
  void expect(char c) {
    if (peek() != c) fail(std::string("safetensors header: expected '") + c + "' at " + std::to_string(i_));
    ++i_;
  }
  std::string str() {
    expect('"');
    std::string out;
    while (i_ < n_ && s_[i_] != '"') {
      if (s_[i_] == '\\') { out += s_[i_]; ++i_; }
      out += s_[i_++];
    }
    ++i_;
    return out;
  }
  int64_t integer() {
    ws();
    size_t e = i_;
    while (e < n_ && (isdigit((unsigned char)s_[e]) || s_[e] == '-')) ++e;
    if (e == i_) fail("safetensors header: expected integer");
    int64_t v = std::stoll(std::string(s_ + i_, e - i_));
    i_ = e;
    return v;
  }
  std::vector<int64_t> int_array() {
    std::vector<int64_t> v;
    expect('[');
    if (peek() == ']') { ++i_; return v; }
    for (;;) {
      v.push_back(integer());
      if (peek() == ',') { ++i_; continue; }
      expect(']');
      return v;
    }
  }
  void skip_value() {
    char c = peek();
    if (c == '"') { str(); return; }
    if (c == '{' || c == '[') {
      char close = c == '{' ? '}' : ']';
      ++i_;
      if (peek() == close) { ++i_; return; }
      for (;;) {
        if (c == '{') { str(); expect(':'); }
        skip_value();
        if (peek() == ',') { ++i_; continue; }
        expect(close);
        return;
      }
    }
    while (i_ < n_ && s_[i_] != ',' && s_[i_] != '}' && s_[i_] != ']') ++i_;  // number / literal
  }
};
}  // namespace

ShardSet::ShardSet(const std::string& dir) {
  auto t0 = std::chrono::steady_clock::now();
  DIR* d = opendir(dir.c_str());
  if (!d) fail("cannot open model dir " + dir);
  while (dirent* e = readdir(d)) {
    std::string n = e->d_name;
    if ((n.rfind("model-", 0) == 0 && n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") ||
        n == "model.safetensors")  // single-file checkpoints (dflash2/)
      paths_.push_back(dir + "/" + n);
  }
  closedir(d);
  std::sort(paths_.begin(), paths_.end());
  if (paths_.empty()) fail("no model-*.safetensors / model.safetensors in " + dir);
  for (size_t si = 0; si < paths_.size(); ++si) {
    Map m;
    m.fd = ::open(paths_[si].c_str(), O_RDONLY);
    if (m.fd < 0) fail("cannot open " + paths_[si]);
    struct stat st{};
    ::fstat(m.fd, &st);
    m.size = size_t(st.st_size);
    void* p = ::mmap(nullptr, m.size, PROT_READ, MAP_SHARED, m.fd, 0);
    if (p == MAP_FAILED) fail("mmap failed: " + paths_[si]);
    m.base = static_cast<const uint8_t*>(p);
    uint64_t hn = 0;
    std::memcpy(&hn, m.base, 8);
    const size_t data0 = 8 + hn;
    HeaderParser hp(reinterpret_cast<const char*>(m.base + 8), hn);
    hp.parse([&](const std::string& name, const std::string& dt, const std::vector<int64_t>& shape, int64_t b,
                 int64_t e) {
      TensorInfo ti;
      ti.dtype = parse_dtype(dt);
      ti.shape = shape;
      ti.shard = int(si);
      ti.offset = data0 + size_t(b);
      ti.nbytes = size_t(e - b);
      if (ti.offset + ti.nbytes > m.size) fail("tensor " + name + " out of file bounds");
      ti.data = m.base + ti.offset;
      t_.emplace(name, std::move(ti));
    });
    maps_.push_back(m);
  }
  parse_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

ShardSet::~ShardSet() {
  for (auto& m : maps_) {
    if (m.base) ::munmap(const_cast<uint8_t*>(m.base), m.size);
    if (m.fd >= 0) ::close(m.fd);
  }
}

const TensorInfo& ShardSet::info(const std::string& name) const {
  auto it = t_.find(name);
  if (it == t_.end()) fail("tensor not found: " + name);
  return it->second;
}

void ShardSet::drop_pages(const TensorInfo& ti) const {
  const Map& m = maps_[size_t(ti.shard)];
  const size_t pg = 4096;
  const size_t a = ti.offset / pg * pg, b = std::min(m.size, (ti.offset + ti.nbytes + pg - 1) / pg * pg);
  if (b <= a) return;
  (void)::madvise(const_cast<uint8_t*>(m.base) + a, b - a, MADV_DONTNEED);
  (void)::posix_fadvise(m.fd, off_t(a), off_t(b - a), POSIX_FADV_DONTNEED);
}

size_t ShardSet::total_bytes() const {
  size_t s = 0;
  for (auto& kv : t_) s += kv.second.nbytes;
  return s;
}

const TensorInfo& ShardSet::check(const std::string& name, DType dt, std::initializer_list<int64_t> shape) const {
  const TensorInfo& ti = info(name);
  if (ti.dtype != dt) fail("tensor " + name + ": dtype " + dtype_name(ti.dtype) + ", expected " + dtype_name(dt));
  if (ti.shape.size() != shape.size() || !std::equal(shape.begin(), shape.end(), ti.shape.begin())) {
    std::string got, want;
    for (auto v : ti.shape) got += std::to_string(v) + ",";
    for (auto v : shape) want += std::to_string(v) + ",";
    fail("tensor " + name + ": shape [" + got + "], expected [" + want + "]");
  }
  return ti;
}

const uint16_t* ShardSet::bf16(const std::string& n, std::initializer_list<int64_t> s) const {
  return reinterpret_cast<const uint16_t*>(check(n, DType::BF16, s).data);
}
const uint8_t* ShardSet::u8(const std::string& n, std::initializer_list<int64_t> s) const {
  return check(n, DType::U8, s).data;
}
const uint8_t* ShardSet::f8(const std::string& n, std::initializer_list<int64_t> s) const {
  return check(n, DType::F8_E4M3, s).data;
}
const float* ShardSet::f32(const std::string& n, std::initializer_list<int64_t> s) const {
  return reinterpret_cast<const float*>(check(n, DType::F32, s).data);
}
const int64_t* ShardSet::i64(const std::string& n, std::initializer_list<int64_t> s) const {
  return reinterpret_cast<const int64_t*>(check(n, DType::I64, s).data);
}

}  // namespace qsr
