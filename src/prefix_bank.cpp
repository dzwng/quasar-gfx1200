#include "prefix_bank.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>

#include "drafter.hpp"
#include "engine.hpp"

namespace qsr {

namespace {

constexpr char kMagic[8] = {'Q', 'P', 'B', 'N', 'O', 'D', 'E', '1'};
constexpr size_t kHeader = 4096;
constexpr int kChunkBlocks = 2048;  // KV blocks per I/O chunk (16 MiB of units)
constexpr size_t kUnitB = k::kUnitBytes, kKeyB = size_t(kIdxD) * 2;

struct Header {
  char magic[8];
  uint32_t version, header_bytes;
  uint64_t id, parent;
  int32_t pos, parent_pos, nb0, nb1, tail_tokens, n_qsa;
  int32_t unit_bytes, key_bytes, width, gdn_layers;
  uint64_t kv_bytes, state_bytes, tail_bytes, drafter_bytes;
  char drafter[16];
  uint64_t h_kv, h_state, h_tail, h_drafter, h_path;
  uint64_t geometry;
};
static_assert(sizeof(Header) < kHeader, "header too large");

uint64_t geometry_fp() {
  uint64_t g = 1469598103934665603ull;
  for (uint64_t v : {uint64_t(kLayers), uint64_t(kWidth), uint64_t(kVocab), uint64_t(kNumQsa), uint64_t(kNumGdn),
                     uint64_t(kGdnVH), uint64_t(kGdnDK), uint64_t(kGdnQkv), uint64_t(kPleState), uint64_t(kUnitB),
                     uint64_t(kIdxD), uint64_t(kIdxBlk)})
    g = (g ^ v) * 1099511628211ull;
  return g;
}

// FNV-1a over 64-bit little-endian words (+ a byte tail): ~8 GB/s, enough to detect a truncated / corrupted file
struct Hasher {
  uint64_t h = 1469598103934665603ull;
  uint8_t rem[8];
  int nrem = 0;
  void add(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    while (nrem && n) {
      rem[nrem++] = *b++;
      --n;
      if (nrem == 8) {
        uint64_t w;
        std::memcpy(&w, rem, 8);
        h = (h ^ w) * 1099511628211ull;
        nrem = 0;
      }
    }
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
      uint64_t w;
      std::memcpy(&w, b + i, 8);
      h = (h ^ w) * 1099511628211ull;
    }
    for (; i < n; ++i) rem[nrem++] = b[i];
  }
  uint64_t done() const {
    uint64_t x = h;
    for (int i = 0; i < nrem; ++i) x = (x ^ rem[i]) * 1099511628211ull;
    return x ^ uint64_t(nrem);
  }
};

struct AlignedBuf {
  uint8_t* p = nullptr;
  size_t n = 0;
  explicit AlignedBuf(size_t bytes) : n(bytes) {
    p = static_cast<uint8_t*>(std::aligned_alloc(4096, std::max<size_t>(4096, (bytes + 4095) / 4096 * 4096)));
    if (!p) fail("prefix bank: out of host memory for an I/O buffer");
  }
  ~AlignedBuf() { std::free(p); }
};

void pwrite_all(int fd, const void* p, size_t n, uint64_t off) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  while (n) {
    const ssize_t w = ::pwrite(fd, b, n, off_t(off));
    if (w <= 0) fail("prefix bank: write failed: " + std::string(std::strerror(errno)));
    b += w;
    n -= size_t(w);
    off += uint64_t(w);
  }
}
void pread_all(int fd, void* p, size_t n, uint64_t off) {
  uint8_t* b = static_cast<uint8_t*>(p);
  while (n) {
    const ssize_t r = ::pread(fd, b, n, off_t(off));
    if (r <= 0) fail("prefix bank: read failed or file truncated");
    b += r;
    n -= size_t(r);
    off += uint64_t(r);
  }
}
// keep the page cache from filling the host: flush and drop what was written / read so far
void drop_cache(int fd, bool written) {
  if (written) ::fdatasync(fd);
  ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
}

std::string hex(uint64_t v) {
  char b[24];
  std::snprintf(b, sizeof(b), "%016llx", (unsigned long long)v);
  return b;
}

}  // namespace

PrefixBank::PrefixBank(const BankConfig& c) : c_(c) {
  std::filesystem::create_directories(c_.dir);
  lock_fd_ = ::open((c_.dir + "/.lock").c_str(), O_RDWR | O_CREAT, 0600);
  if (lock_fd_ < 0 || ::flock(lock_fd_, LOCK_EX | LOCK_NB) != 0)
    fail("prefix bank " + c_.dir + " is locked by another process");
  load_index();
  // drop stale temporaries of an interrupted save
  for (auto& f : std::filesystem::directory_iterator(c_.dir))
    if (f.path().extension() == ".tmp") std::filesystem::remove(f.path());
}

PrefixBank::~PrefixBank() {
  if (lock_fd_ >= 0) {
    ::flock(lock_fd_, LOCK_UN);
    ::close(lock_fd_);
  }
}

std::string PrefixBank::path(uint64_t id, const char* ext) const { return c_.dir + "/" + hex(id) + ext; }

void PrefixBank::load_index() {
  nodes_.clear();
  seq_ = 0;
  std::ifstream in(c_.dir + "/index.txt");
  if (!in) return;
  std::string line;
  if (!std::getline(in, line) || line != "QPBANK-INDEX 1") fail("prefix bank: bad index " + c_.dir + "/index.txt");
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    std::string kind;
    ss >> kind;
    if (kind == "seq") {
      ss >> seq_;
    } else if (kind == "node") {
      BankNode n;
      std::string id, parent, dr;
      ss >> id >> parent >> n.pos >> n.parent_pos >> n.bytes >> n.lru >> dr;
      n.id = std::stoull(id, nullptr, 16);
      n.parent = std::stoull(parent, nullptr, 16);
      n.drafter = dr == "-" ? "" : dr;
      if (!std::filesystem::exists(path(n.id, ".qpb")) || !std::filesystem::exists(path(n.id, ".tok"))) continue;
      nodes_[n.id] = n;
    }
  }
  // a node whose parent is gone cannot be restored: drop it (whole node)
  bool changed = true;
  while (changed) {
    changed = false;
    for (auto it = nodes_.begin(); it != nodes_.end(); ++it)
      if (it->second.parent && !nodes_.count(it->second.parent)) {
        remove_node(it->first);
        changed = true;
        break;
      }
  }
}

void PrefixBank::write_index() {
  const std::string tmp = c_.dir + "/index.txt.tmp";
  {
    std::ofstream o(tmp);
    o << "QPBANK-INDEX 1\n" << "seq " << seq_ << "\n";
    for (auto& [id, n] : nodes_)
      o << "node " << hex(n.id) << " " << hex(n.parent) << " " << n.pos << " " << n.parent_pos << " " << n.bytes << " "
        << n.lru << " " << (n.drafter.empty() ? "-" : n.drafter) << "\n";
    if (!o) fail("prefix bank: cannot write the index");
  }
  std::filesystem::rename(tmp, c_.dir + "/index.txt");
}

const std::vector<int>& PrefixBank::edge(BankNode& n) {
  if (!n.edge_loaded) {
    const size_t cnt = size_t(n.pos - n.parent_pos);
    n.edge.resize(cnt);
    FILE* f = std::fopen(path(n.id, ".tok").c_str(), "rb");
    if (!f || std::fread(n.edge.data(), 4, cnt, f) != cnt) {
      if (f) std::fclose(f);
      fail("prefix bank: cannot read " + path(n.id, ".tok"));
    }
    std::fclose(f);
    n.edge_loaded = true;
  }
  return n.edge;
}

std::vector<uint64_t> PrefixBank::chain(uint64_t id) const {
  std::vector<uint64_t> c;
  while (id) {
    c.push_back(id);
    id = nodes_.at(id).parent;
  }
  std::reverse(c.begin(), c.end());
  return c;
}

bool PrefixBank::has_children(uint64_t id) const {
  for (auto& [k, n] : nodes_)
    if (n.parent == id) return true;
  return false;
}

int PrefixBank::node_pos(uint64_t id) const { return id ? nodes_.at(id).pos : 0; }

uint64_t PrefixBank::total_bytes() const {
  uint64_t t = 0;
  for (auto& [k, n] : nodes_) t += n.bytes;
  return t;
}

std::string PrefixBank::describe() const {
  char b[256];
  std::snprintf(b, sizeof(b), "%s: %zu nodes, %.2f GiB (cap %.1f GiB), min %d tokens per checkpoint%s", c_.dir.c_str(),
                nodes_.size(), double(total_bytes()) / 1073741824.0, c_.cap_gib, c_.min_tokens,
                c_.save ? "" : ", read-only");
  return b;
}

PrefixBank::Match PrefixBank::lookup(const std::vector<int>& prompt, int limit) {
  Match m;
  // children by parent
  std::multimap<uint64_t, uint64_t> kids;
  for (auto& [id, n] : nodes_) kids.insert({n.parent, id});
  struct Item {
    uint64_t id;
    int pos;
  };
  std::vector<Item> stack{{0, 0}};
  while (!stack.empty()) {
    const Item it = stack.back();
    stack.pop_back();
    auto r = kids.equal_range(it.id);
    for (auto k = r.first; k != r.second; ++k) {
      BankNode& c = nodes_.at(k->second);
      if (c.parent_pos != it.pos) continue;  // inconsistent index entry
      const std::vector<int>& e = edge(c);
      int l = 0;
      const int room = int(prompt.size()) - it.pos;
      while (l < int(e.size()) && l < room && e[size_t(l)] == prompt[size_t(it.pos + l)]) ++l;
      m.lcp = std::max(m.lcp, it.pos + l);
      if (l != int(e.size())) continue;  // the whole path of c is not a prefix of the prompt
      m.on_path.push_back(c.id);
      if (c.pos <= limit && c.pos > m.pos) {
        m.node = c.id;
        m.pos = c.pos;
      }
      stack.push_back({c.id, c.pos});
    }
  }
  std::sort(m.on_path.begin(), m.on_path.end(),
            [&](uint64_t a, uint64_t b) { return nodes_.at(a).pos < nodes_.at(b).pos; });
  return m;
}

bool PrefixBank::restore(uint64_t node, const std::vector<int>& prompt, Engine& e, Drafter* d, std::string& note) {
  const double t0 = now_s();
  const std::vector<uint64_t> ch = chain(node);
  const BankNode& X = nodes_.at(node);
  if (X.pos > int(prompt.size()) || X.pos > e.config().max_ctx) {
    note = "node longer than the prompt / --max-ctx";
    return false;
  }
  // ---- headers first (nothing imported yet: on any mismatch the engine is untouched)
  std::vector<Header> hs;
  std::vector<int> fds;
  auto close_all = [&]() {
    for (int fd : fds) ::close(fd);
    fds.clear();
  };
  for (uint64_t id : ch) {
    const BankNode& n = nodes_.at(id);
    const int fd = ::open(path(id, ".qpb").c_str(), O_RDONLY);
    if (fd < 0) {
      close_all();
      note = "cannot open " + path(id, ".qpb");
      return false;
    }
    fds.push_back(fd);
    Header h;
    pread_all(fd, &h, sizeof(h), 0);
    const bool ok = std::memcmp(h.magic, kMagic, 8) == 0 && h.version == 1 && h.geometry == geometry_fp() &&
                    h.id == id && h.pos == n.pos && h.parent_pos == n.parent_pos && h.nb0 == n.parent_pos / 4 &&
                    h.nb1 == n.pos / 4 && h.n_qsa == kNumQsa && h.unit_bytes == int(kUnitB) &&
                    h.key_bytes == int(kKeyB) && h.state_bytes == Engine::state_bytes();
    if (!ok) {
      close_all();
      note = "header mismatch in " + path(id, ".qpb");
      return false;
    }
    hs.push_back(h);
  }
  {
    Hasher hp;
    hp.add(prompt.data(), size_t(X.pos) * 4);
    if (hp.done() != hs.back().h_path) {
      close_all();
      note = "path-token hash mismatch";
      return false;
    }
  }
  // ---- import (from here on a failure is fatal: the engine holds a partial state)
  KvStore& kv = e.kv_store();
  uint64_t bytes = 0;
  AlignedBuf ub(size_t(kChunkBlocks) * kUnitB);
  for (size_t i = 0; i < ch.size(); ++i) {
    const Header& h = hs[i];
    const int fd = fds[i];
    const int nb = h.nb1 - h.nb0;
    Hasher hk;
    uint64_t off = kHeader;
    std::vector<uint8_t> keys(size_t(nb) * kKeyB);
    for (int qi = 0; qi < kNumQsa; ++qi) {
      const uint64_t units_off = off, keys_off = off + uint64_t(nb) * kUnitB;
      pread_all(fd, keys.data(), keys.size(), keys_off);
      for (int b = 0; b < nb; b += kChunkBlocks) {
        const int n = std::min(kChunkBlocks, nb - b);
        pread_all(fd, ub.p, size_t(n) * kUnitB, units_off + uint64_t(b) * kUnitB);
        if (c_.verify) hk.add(ub.p, size_t(n) * kUnitB);
        kv.import_committed(qi, h.nb0 + b, n, ub.p, keys.data() + size_t(b) * kKeyB, X.pos);
      }
      if (c_.verify) hk.add(keys.data(), keys.size());
      off = keys_off + keys.size();
      bytes += uint64_t(nb) * (kUnitB + kKeyB);
      if (qi % 4 == 3) drop_cache(fd, false);
    }
    if (c_.verify && hk.done() != h.h_kv) fail("prefix bank: KV section hash mismatch in " + path(ch[i], ".qpb"));
  }
  const Header& h = hs.back();
  const int fd = fds.back();
  uint64_t off = kHeader + h.kv_bytes;
  {
    std::vector<uint8_t> st(Engine::state_bytes());
    pread_all(fd, st.data(), st.size(), off);
    Hasher hh;
    hh.add(st.data(), st.size());
    if (c_.verify && hh.done() != h.h_state) fail("prefix bank: state section hash mismatch");
    e.import_states(st.data());
    off += st.size();
    bytes += st.size();
  }
  {
    std::vector<uint8_t> tl(h.tail_bytes);
    if (!tl.empty()) pread_all(fd, tl.data(), tl.size(), off);
    Hasher hh;
    hh.add(tl.data(), tl.size());
    if (c_.verify && hh.done() != h.h_tail) fail("prefix bank: tail section hash mismatch");
    const int t = h.tail_tokens;
    for (int qi = 0; t && qi < kNumQsa; ++qi) {
      const uint8_t* p = tl.data() + size_t(qi) * (kUnitB + size_t(t) * kKeyB);
      kv.import_tail(qi, X.pos, p, p + kUnitB);
    }
    off += tl.size();
    bytes += tl.size();
  }
  std::string dnote = "no drafter state restored";
  if (d && h.drafter_bytes && X.drafter == d->name() && h.drafter_bytes == d->state_bytes()) {
    std::vector<uint8_t> ds(h.drafter_bytes);
    pread_all(fd, ds.data(), ds.size(), off);
    Hasher hh;
    hh.add(ds.data(), ds.size());
    if (c_.verify && hh.done() != h.h_drafter) fail("prefix bank: drafter section hash mismatch");
    d->load_state(ds.data());
    bytes += ds.size();
    dnote = std::string("drafter state ") + d->name() + " restored";
  } else if (d) {
    dnote = std::string("drafter ") + d->name() + " starts without context (node has " +
            (X.drafter.empty() ? std::string("none") : X.drafter) + ")";
  }
  for (int f : fds) drop_cache(f, false);
  close_all();
  e.import_finish(prompt.data(), X.pos);
  for (uint64_t id : ch) nodes_.at(id).lru = ++seq_;
  write_index();
  st_.restore_s += now_s() - t0;
  st_.restore_bytes += bytes;
  char b[256];
  std::snprintf(b, sizeof(b), "restored %d tokens from %zu node(s), %.2f GiB in %.2f s; %s", X.pos, ch.size(),
                double(bytes) / 1073741824.0, now_s() - t0, dnote.c_str());
  note = b;
  return true;
}

void PrefixBank::remove_node(uint64_t id) {
  std::error_code ec;
  std::filesystem::remove(path(id, ".qpb"), ec);
  std::filesystem::remove(path(id, ".tok"), ec);
  nodes_.erase(id);
}

void PrefixBank::enforce_cap(const std::set<uint64_t>& protect) {
  const uint64_t cap = uint64_t(c_.cap_gib * 1073741824.0);
  bool changed = false;
  while (total_bytes() > cap) {
    uint64_t victim = 0, best = UINT64_MAX;
    for (auto& [id, n] : nodes_)
      if (!protect.count(id) && !has_children(id) && n.lru < best) {
        best = n.lru;
        victim = id;
      }
    if (!victim) break;
    st_.evicted++;
    st_.evicted_bytes += nodes_.at(victim).bytes;
    if (c_.verbose)
      std::printf("[bank] cap: deleting LRU leaf node %s (pos %d, %.1f MiB)\n", hex(victim).c_str(),
                  nodes_.at(victim).pos, double(nodes_.at(victim).bytes) / 1048576.0);
    remove_node(victim);
    changed = true;
  }
  if (changed) write_index();
}

uint64_t PrefixBank::save(Engine& e, Drafter* d, uint64_t parent, const std::vector<int>& tokens, std::string& note) {
  const double t0 = now_s();
  const int pos = e.n_total();
  if (e.n_commit() != pos) fail("prefix bank save: uncommitted tokens");
  if (int(tokens.size()) < pos) fail("prefix bank save: path tokens shorter than the position");
  const int ppos = parent ? nodes_.at(parent).pos : 0;
  if (pos - ppos < c_.min_tokens) {
    ++st_.skipped;
    note = "skipped: " + std::to_string(pos - ppos) + " tokens since the parent < --prefix-min-tokens";
    return 0;
  }
  const int nb0 = ppos / 4, nb1 = pos / 4, t = pos % 4, nb = nb1 - nb0;
  Header h{};
  std::memcpy(h.magic, kMagic, 8);
  h.version = 1;
  h.header_bytes = kHeader;
  h.parent = parent;
  h.pos = pos;
  h.parent_pos = ppos;
  h.nb0 = nb0;
  h.nb1 = nb1;
  h.tail_tokens = t;
  h.n_qsa = kNumQsa;
  h.unit_bytes = int(kUnitB);
  h.key_bytes = int(kKeyB);
  h.width = kWidth;
  h.gdn_layers = kNumGdn;
  h.kv_bytes = uint64_t(kNumQsa) * nb * (kUnitB + kKeyB);
  h.state_bytes = Engine::state_bytes();
  h.tail_bytes = t ? uint64_t(kNumQsa) * (kUnitB + size_t(t) * kKeyB) : 0;
  const bool with_d = d && d->state_bytes() > 0;
  h.drafter_bytes = with_d ? d->state_bytes() : 0;
  if (with_d) std::snprintf(h.drafter, sizeof(h.drafter), "%s", d->name());
  h.geometry = geometry_fp();
  const uint64_t total = kHeader + h.kv_bytes + h.state_bytes + h.tail_bytes + h.drafter_bytes + uint64_t(pos - ppos) * 4;
  const uint64_t cap = uint64_t(c_.cap_gib * 1073741824.0);
  if (total > cap) {
    ++st_.skipped;
    note = "skipped: the checkpoint (" + std::to_string(total >> 20) + " MiB) exceeds the bank cap";
    return 0;
  }
  {
    std::set<uint64_t> protect;
    for (uint64_t id : chain(parent)) protect.insert(id);
    const double keep = c_.cap_gib;
    c_.cap_gib = double(cap - total) / 1073741824.0;  // make room for the new node first
    enforce_cap(protect);
    c_.cap_gib = keep;
    if (total_bytes() + total > cap) {
      ++st_.skipped;
      note = "skipped: no room under the bank cap (only nodes of the current path left)";
      return 0;
    }
  }
  struct statvfs sv;
  if (::statvfs(c_.dir.c_str(), &sv) == 0) {
    const double free_gib = double(sv.f_bavail) * double(sv.f_frsize) / 1073741824.0;
    if (free_gib - double(total) / 1073741824.0 < c_.disk_reserve_gib) {
      ++st_.skipped;
      note = "skipped: free disk " + std::to_string(int(free_gib)) + " GiB - checkpoint < reserve";
      return 0;
    }
  }
  std::mt19937_64 rng(uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()) ^ uint64_t(pos) * 0x9E37ull);
  uint64_t id = 0;
  while (!id || nodes_.count(id)) id = rng();
  h.id = id;
  {
    Hasher hp;
    hp.add(tokens.data(), size_t(pos) * 4);
    h.h_path = hp.done();
  }
  const std::string tmp = path(id, ".qpb.tmp");
  const int fd = ::open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) fail("prefix bank: cannot create " + tmp);
  KvStore& kv = e.kv_store();
  uint64_t off = kHeader, since_drop = 0;
  {
    AlignedBuf ub(size_t(kChunkBlocks) * kUnitB);
    std::vector<uint8_t> keys(size_t(nb) * kKeyB);
    Hasher hk;
    for (int qi = 0; qi < kNumQsa; ++qi) {
      for (int b = 0; b < nb; b += kChunkBlocks) {
        const int n = std::min(kChunkBlocks, nb - b);
        kv.export_committed(qi, nb0 + b, n, ub.p, keys.data() + size_t(b) * kKeyB);
        hk.add(ub.p, size_t(n) * kUnitB);
        pwrite_all(fd, ub.p, size_t(n) * kUnitB, off);
        off += uint64_t(n) * kUnitB;
        since_drop += uint64_t(n) * kUnitB;
        if (since_drop >= (256ull << 20)) {
          drop_cache(fd, true);
          since_drop = 0;
        }
      }
      hk.add(keys.data(), keys.size());
      pwrite_all(fd, keys.data(), keys.size(), off);
      off += keys.size();
    }
    h.h_kv = hk.done();
  }
  {
    std::vector<uint8_t> st(h.state_bytes);
    e.export_states(st.data());
    Hasher hh;
    hh.add(st.data(), st.size());
    h.h_state = hh.done();
    pwrite_all(fd, st.data(), st.size(), off);
    off += st.size();
  }
  {
    std::vector<uint8_t> tl(h.tail_bytes);
    for (int qi = 0; t && qi < kNumQsa; ++qi) {
      uint8_t* p = tl.data() + size_t(qi) * (kUnitB + size_t(t) * kKeyB);
      kv.export_tail(qi, p, p + kUnitB);
    }
    Hasher hh;
    hh.add(tl.data(), tl.size());
    h.h_tail = hh.done();
    if (!tl.empty()) pwrite_all(fd, tl.data(), tl.size(), off);
    off += tl.size();
  }
  {
    std::vector<uint8_t> ds(h.drafter_bytes);
    if (with_d) d->save_state(ds.data());
    Hasher hh;
    hh.add(ds.data(), ds.size());
    h.h_drafter = hh.done();
    if (!ds.empty()) pwrite_all(fd, ds.data(), ds.size(), off);
    off += ds.size();
  }
  std::vector<uint8_t> hb(kHeader, 0);
  std::memcpy(hb.data(), &h, sizeof(h));
  pwrite_all(fd, hb.data(), hb.size(), 0);
  drop_cache(fd, true);
  ::close(fd);
  {
    const std::string tt = path(id, ".tok.tmp");
    FILE* f = std::fopen(tt.c_str(), "wb");
    if (!f) fail("prefix bank: cannot create " + tt);
    std::fwrite(tokens.data() + ppos, 4, size_t(pos - ppos), f);
    std::fflush(f);
    ::fdatasync(fileno(f));
    std::fclose(f);
    std::filesystem::rename(tt, path(id, ".tok"));
  }
  std::filesystem::rename(tmp, path(id, ".qpb"));
  BankNode n;
  n.id = id;
  n.parent = parent;
  n.pos = pos;
  n.parent_pos = ppos;
  n.bytes = total;
  n.lru = ++seq_;
  n.drafter = with_d ? d->name() : "";
  n.edge.assign(tokens.begin() + ppos, tokens.begin() + pos);
  n.edge_loaded = true;
  nodes_[id] = n;
  write_index();
  ++st_.saved;
  st_.save_s += now_s() - t0;
  st_.save_bytes += total;
  char b[256];
  std::snprintf(b, sizeof(b), "saved node %s: pos %d (parent pos %d), %.1f MiB in %.2f s%s", hex(id).c_str(), pos, ppos,
                double(total) / 1048576.0, now_s() - t0, with_d ? (std::string(", drafter ") + d->name()).c_str() : "");
  note = b;
  return id;
}

}  // namespace qsr
