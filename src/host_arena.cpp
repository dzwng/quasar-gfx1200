#include "host_arena.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <thread>

#include "arena.hpp"

namespace qsr {

namespace {
constexpr size_t kLayerBytes = size_t(kExperts) * ExpertRecord::kBytes;  // 453,050,368 B = 432 MiB
constexpr size_t kIoAlign = 4096;

struct Piece {
  int shard;
  uint64_t off;
  uint32_t len;
  uint8_t* dst;
};
struct Window {
  int shard;
  uint64_t a, b;        // byte range [a, b) of the shard that holds pieces
  size_t p0, p1;        // pieces [p0, p1) of the sorted list that overlap it
};
}  // namespace

HostArena::HostArena(const ShardSet& st, const HostArenaConfig& cfg, long long min_free_after) {
  st_.mem_available_before = mem_available_bytes();
  const long long need = (long long)bytes() + min_free_after;
  if (st_.mem_available_before > 0 && st_.mem_available_before < need)
    fail("host memory: MemAvailable " + std::to_string(st_.mem_available_before >> 20) +
         " MiB < pinned expert arena " + std::to_string(bytes() >> 20) + " MiB + " +
         std::to_string(min_free_after >> 20) + " MiB (reserve + minimum warm KV + engine buffers); refusing to start");
  const double t0 = now_s();
  chunks_.assign(kLayers, nullptr);
  pinned_.assign(kLayers, 0);
  for (int L = 0; L < kLayers; ++L) {
    void* p = nullptr;
    if (L >= cfg.force_pageable_layers && hipHostMalloc(&p, kLayerBytes, hipHostMallocDefault) == hipSuccess) {
      pinned_[size_t(L)] = 1;
      ++st_.pinned_layers;
    } else {
      (void)hipGetLastError();
      p = std::aligned_alloc(kIoAlign, kLayerBytes);
      if (!p) fail("host arena: cannot allocate layer " + std::to_string(L) + " (pinned or pageable)");
      ++st_.pageable_layers;
    }
    chunks_[size_t(L)] = static_cast<uint8_t*>(p);
  }
  st_.alloc_s = now_s() - t0;
  fill(st, cfg);
  st_.mem_available_after = mem_available_bytes();
}

HostArena::~HostArena() {
  for (int L = 0; L < int(chunks_.size()); ++L) {
    if (!chunks_[size_t(L)]) continue;
    if (pinned_[size_t(L)]) (void)hipHostFree(chunks_[size_t(L)]);
    else std::free(chunks_[size_t(L)]);
  }
}

void HostArena::fill(const ShardSet& st, const HostArenaConfig& cfg) {
  const double t0 = now_s();
  // ---- every tensor piece of every expert -> destination inside its record (dtype/shape validated)
  std::vector<Piece> pieces;
  pieces.reserve(size_t(kLayers) * kExperts * 15);
  const char* proj[3] = {"gate_proj", "up_proj", "down_proj"};
  const size_t woff[3] = {ExpertRecord::kGateW, ExpertRecord::kUpW, ExpertRecord::kDownW};
  const size_t soff[3] = {ExpertRecord::kGateS, ExpertRecord::kUpS, ExpertRecord::kDownS};
  for (int L = 0; L < kLayers; ++L) {
    for (int e = 0; e < kExperts; ++e) {
      uint8_t* rec = chunks_[size_t(L)] + size_t(e) * ExpertRecord::kBytes;
      std::memset(rec, 0, ExpertRecord::kHeader);
      const uint32_t hdr[4] = {ExpertRecord::kMagic, uint32_t(L), uint32_t(e), 0u};
      std::memcpy(rec, hdr, sizeof(hdr));
      const std::string b = LM("layers." + std::to_string(L) + ".mlp.experts." + std::to_string(e) + ".");
      for (int i = 0; i < 3; ++i) {
        const bool down = i == 2;
        const std::string w = b + proj[i] + ".weight";
        (void)st.u8(w, {down ? kHidden : kInter, down ? kInter / 2 : kHidden / 2});
        (void)st.f8(w + "_scale", {down ? kHidden : kInter, down ? kInter / 16 : kHidden / 16});
        (void)st.f32(w + "_scale_2", {});
        (void)st.f32(b + proj[i] + ".input_scale", {});
        auto add = [&](const std::string& name, uint8_t* dst, size_t want) {
          const TensorInfo& ti = st.info(name);
          if (ti.nbytes != want) fail("host arena: unexpected size of " + name);
          pieces.push_back(Piece{ti.shard, ti.offset, uint32_t(ti.nbytes), dst});
        };
        add(w, rec + woff[i], ExpertRecord::kWBytes);
        add(w + "_scale", rec + soff[i], ExpertRecord::kSBytes);
        add(w + "_scale_2", rec + ExpertRecord::kOffS2 + 4 * i, 4);
        add(b + proj[i] + ".input_scale", rec + ExpertRecord::kOffIn + 4 * i, 4);
      }
    }
  }
  st_.pieces = pieces.size();
  std::sort(pieces.begin(), pieces.end(),
            [](const Piece& x, const Piece& y) { return x.shard != y.shard ? x.shard < y.shard : x.off < y.off; });
  for (size_t i = 1; i < pieces.size(); ++i)
    if (pieces[i].shard == pieces[i - 1].shard && pieces[i].off < pieces[i - 1].off + pieces[i - 1].len)
      fail("host arena: overlapping tensor pieces in the checkpoint (unexpected)");

  // ---- sequential windows over each shard's expert range
  std::vector<Window> wins;
  for (size_t i = 0; i < pieces.size();) {
    const int sh = pieces[i].shard;
    size_t j = i;
    while (j < pieces.size() && pieces[j].shard == sh) ++j;
    const uint64_t lo = pieces[i].off / kIoAlign * kIoAlign, hi = pieces[j - 1].off + pieces[j - 1].len;
    size_t p = i;
    for (uint64_t a = lo; a < hi; a += cfg.window_bytes) {
      const uint64_t b = std::min<uint64_t>(hi, a + cfg.window_bytes);
      while (p < j && pieces[p].off + pieces[p].len <= a) ++p;
      size_t q = p;
      while (q < j && pieces[q].off < b) ++q;
      if (q > p) wins.push_back(Window{sh, a, b, p, q});
    }
    i = j;
  }

  // ---- open shards (O_DIRECT if possible)
  std::vector<int> fds(size_t(st.num_shards()), -1);
  bool direct = cfg.direct_io;
  for (const Window& w : wins) {
    int& fd = fds[size_t(w.shard)];
    if (fd >= 0) continue;
    if (direct) {
      fd = ::open(st.shard_path(w.shard).c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
      if (fd < 0) direct = false;
    }
    if (fd < 0) fd = ::open(st.shard_path(w.shard).c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail("host arena: cannot open " + st.shard_path(w.shard));
  }
  st_.direct_io = direct;

  std::atomic<size_t> next{0}, bytes_read{0};
  std::atomic<bool> failed{false};
  std::string err;
  auto worker = [&]() {
    const size_t cap = cfg.window_bytes + 2 * kIoAlign;
    auto* buf = static_cast<uint8_t*>(std::aligned_alloc(kIoAlign, cap));
    if (!buf) { failed = true; return; }
    for (;;) {
      const size_t wi = next.fetch_add(1);
      if (wi >= wins.size() || failed) break;
      const Window& w = wins[wi];
      const int fd = fds[size_t(w.shard)];
      const uint64_t a = w.a / kIoAlign * kIoAlign;
      const uint64_t b = (w.b + kIoAlign - 1) / kIoAlign * kIoAlign;
      size_t got = 0;
      while (got < b - a) {
        const ssize_t r = ::pread(fd, buf + got, size_t(b - a - got), off_t(a + got));
        if (r < 0) {
          if (errno == EINTR) continue;
          failed = true;
          break;
        }
        if (r == 0) break;  // EOF (last window of a shard)
        got += size_t(r);
      }
      if (failed) break;
      if (a + got < w.b) { failed = true; break; }
      bytes_read += got;
      for (size_t p = w.p0; p < w.p1; ++p) {
        const Piece& pc = pieces[p];
        const uint64_t s = std::max<uint64_t>(pc.off, w.a), e = std::min<uint64_t>(pc.off + pc.len, w.b);
        if (e > s) std::memcpy(pc.dst + (s - pc.off), buf + (s - a), size_t(e - s));
      }
      if (!direct) (void)::posix_fadvise(fd, off_t(a), off_t(got), POSIX_FADV_DONTNEED);
    }
    std::free(buf);
  };
  std::vector<std::thread> th;
  for (int t = 0; t < std::max(1, cfg.threads); ++t) th.emplace_back(worker);
  for (auto& t : th) t.join();
  for (int fd : fds)
    if (fd >= 0) ::close(fd);
  if (failed) fail("host arena: read of the expert shards failed (" + std::string(std::strerror(errno)) + ")");
  st_.bytes_read = bytes_read;
  st_.fill_s = now_s() - t0;
}

int HostArena::verify(const ShardSet& st, int n, int* checked) const {
  std::vector<uint8_t> tmp(ExpertRecord::kBytes);
  const int total = kLayers * kExperts;
  if (n <= 0 || n > total) n = total;
  int bad = 0, cnt = 0;
  for (int i = 0; i < n; ++i) {
    const int k = n == total ? i : int((uint64_t(i) * 7919u + 13u) % uint64_t(total));
    const int L = k / kExperts, e = k % kExperts;
    pack_expert(st, L, e, tmp.data());
    if (std::memcmp(tmp.data(), record(L, e), ExpertRecord::kBytes) != 0) ++bad;
    ++cnt;
    const std::string b = LM("layers." + std::to_string(L) + ".mlp.experts." + std::to_string(e) + ".");
    for (const char* p : {"gate_proj", "up_proj", "down_proj"}) {
      st.drop_pages(b + p + ".weight");
      st.drop_pages(b + p + ".weight_scale");
    }
  }
  if (checked) *checked = cnt;
  return bad;
}

uint64_t HostArena::checksum() const {
  uint64_t h = 1469598103934665603ull;
  for (int L = 0; L < kLayers; ++L) {
    const uint64_t* p = reinterpret_cast<const uint64_t*>(chunks_[size_t(L)]);
    const size_t n = kLayerBytes / 8;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  }
  return h;
}

}  // namespace qsr
