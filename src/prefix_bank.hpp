// Phase 5: uncompressed prefix bank on NVMe (+ the page cache / the warm KV tier while restoring).
// Design inherited from inkling-gfx1200 phase6 src/prefix_bank.hpp (6B gate 2: a tree of checkpoints, sharing by
// provenance, LRU over whole entries), re-implemented for this engine's state and stored on disk.
//
// A checkpoint ("node") is the COMPLETE engine state at a committed position pos, in native dtypes, uncompressed:
//   * token history [0, pos) (the PLE n-gram context)          -> path tokens (root .. node edges)
//   * GDN FP32 recurrent states, GDN conv states, PLE conv state  -> node file, 63.1 MiB
//   * per QSA layer: committed KV units (BF16, 8 KiB per 4-token block) and indexer block keys (BF16, 256 B)
//     of the blocks completed since the parent checkpoint (the node's DELTA), plus the partial block at pos
//     (frontier unit + the raw indexer keys of its pos % 4 tokens)    -> node file
//   * the model drafter's own context (DFlash2 BF16 ring / MTP cells), if the saving run had one -> node file
// Nodes form a tree over token prefixes (a radix tree of checkpoints): a node's KV delta covers blocks
// [parent_pos / 4, pos / 4); restoring node X imports the deltas of every node on root .. X, then X's states and
// partial block. Children are only ever created from the engine state their parent chain describes, so a restore
// is bit for bit the state of one uninterrupted call sequence, and since chunked prefill == token-by-token
// (lock §2 corollary) it equals recomputing the prefix (scripts/run_prefix_gate.sh).
//
// On disk (DIR, default off, git-ignored prefix_bank/):
//   index.txt          "QPBANK-INDEX 1", "seq N", then "node ID PARENT POS PARENT_POS BYTES LRU DRAFTER" lines
//   ID.tok             int32 LE edge tokens [parent_pos, pos)
//   ID.qpb             4 KiB header (magic QPBNODE1, geometry, section sizes, FNV-1a-64 word hashes of every
//                      section and of the full path tokens) + sections: KV delta | states | tail | drafter
// Writes go to *.tmp and are renamed; the index is rewritten atomically. A size cap (bytes of all node files) is
// enforced by deleting WHOLE least-recently-used leaf nodes (never a partial node, never a node with children,
// never a node of the current path). A chain whose headers / geometry / path-token hash do not verify is not
// restored (cold prefill instead); a section hash mismatch found while importing stops the run with an error (the
// engine is partly written by then): a corrupted node never yields a silently wrong state.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace qsr {

class Engine;
class Drafter;

struct BankConfig {
  std::string dir;               // empty = bank off
  double cap_gib = 64.0;         // total bytes of all node files
  double disk_reserve_gib = 16.0;  // free disk that must remain after a save
  int min_tokens = 256;          // smallest delta (tokens since the parent) worth a checkpoint
  bool save = true;
  bool verify = true;            // check the section hashes while restoring
  bool verbose = true;
};

struct BankNode {
  uint64_t id = 0, parent = 0;   // parent 0 = root (empty prefix)
  int pos = 0, parent_pos = 0;
  uint64_t bytes = 0, lru = 0;
  std::string drafter;           // drafter state stored in the node ("" = none)
  std::vector<int> edge;         // tokens [parent_pos, pos) (loaded lazily)
  bool edge_loaded = false;
};

struct BankStats {
  double restore_s = 0, save_s = 0;
  uint64_t restore_bytes = 0, save_bytes = 0;
  int saved = 0, skipped = 0, evicted = 0;
  uint64_t evicted_bytes = 0;
};

class PrefixBank {
 public:
  explicit PrefixBank(const BankConfig& c);
  ~PrefixBank();
  PrefixBank(const PrefixBank&) = delete;
  PrefixBank& operator=(const PrefixBank&) = delete;

  struct Match {
    uint64_t node = 0;           // deepest restorable node (0 = none)
    int pos = 0;                 // its position
    int lcp = 0;                 // longest prefix of the prompt equal to a stored path (any node, any depth)
    std::vector<uint64_t> on_path;  // every node whose whole path is a prefix of the prompt (ascending pos)
  };
  // longest restorable prefix: the deepest node whose path tokens equal prompt[0, pos) with pos <= limit
  Match lookup(const std::vector<int>& prompt, int limit);
  // restore node into a FRESH engine (and drafter, if its stored state matches d->name()); returns false (engine
  // untouched) if the node fails verification before anything was imported
  bool restore(uint64_t node, const std::vector<int>& prompt, Engine& e, class Drafter* d, std::string& note);
  // checkpoint the engine's committed state (n_commit == n_total == pos) as a child of `parent`; returns its id,
  // or 0 if skipped (cap, disk, too short). tokens = the path tokens [0, pos).
  uint64_t save(Engine& e, class Drafter* d, uint64_t parent, const std::vector<int>& tokens, std::string& note);
  // delete whole LRU leaf nodes until the bank is under its cap (nodes in `protect` are kept)
  void enforce_cap(const std::set<uint64_t>& protect);
  int node_pos(uint64_t id) const;
  const BankConfig& config() const { return c_; }
  const BankStats& stats() const { return st_; }
  size_t nodes() const { return nodes_.size(); }
  uint64_t total_bytes() const;
  std::string describe() const;

 private:
  BankConfig c_;
  BankStats st_;
  std::map<uint64_t, BankNode> nodes_;
  uint64_t seq_ = 0;
  int lock_fd_ = -1;
  void load_index();
  void write_index();
  const std::vector<int>& edge(BankNode& n);
  std::string path(uint64_t id, const char* ext) const;
  std::vector<uint64_t> chain(uint64_t id) const;  // root-side first
  bool has_children(uint64_t id) const;
  void remove_node(uint64_t id);
};

}  // namespace qsr
