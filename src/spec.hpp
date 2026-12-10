// Phase-4 lossless speculative decoding loop (verify + exact rollback). See docs/phase4_report.md.
//   step: rows = [anchor, d1..dk] (anchor = last emitted token, not yet in the target) -> ONE verify forward
//   (M = k+1 <= 8, logits of every row) -> for i = 0..: t = sampler(row i logits) (the same function, on
//   bit-identical logits, in the same order as spec-off), emit t; continue while t == d_{i+1}; the first
//   mismatch emits the target's own token -> Engine::accept(rows kept) restores the exact sequential state ->
//   the drafter consumes the kept rows and proposes the next block.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "drafter.hpp"
#include "engine.hpp"
#include "sampler.hpp"

namespace qsr {

struct SpecConfig {
  int max_k = 7;                 // largest draft width (rows = k + 1 <= 8)
  std::vector<int> widths;       // forced width pattern (cycled), empty = adaptive
  double corrupt = 0.0;          // debug: probability that a draft token is replaced by a random wrong token
  uint64_t debug_seed = 1;       // debug RNG (corruption), never the sampler's
  int probe_every = 8;           // adaptive: try k+1 every N steps (backs off up to 8x for a useless drafter)
  // debug (stress gate): the spec-off token sequence (prompt + generated ids). When set, every step follows a
  // fixed schedule of (M, rows kept): the drafts are the oracle's next tokens with draft `kept` replaced by a
  // wrong token, so all 36 (kept, M) pairs occur at all 4 positions mod 4 (a 1-row step after each cycle shifts
  // the alignment). The drafter still runs every step (its state is exercised); its proposals are discarded.
  std::vector<int> oracle;
};

struct SpecStats {
  uint64_t steps = 0, drafted = 0, accepted = 0, emitted = 0;
  uint64_t hist[kMaxVerify + 1] = {};       // accepted drafts per verify step
  uint64_t width_hist[kMaxVerify] = {};     // chosen k per step
  double draft_ms = 0, verify_ms = 0, accept_ms = 0, sample_ms = 0;
  uint64_t coverage[kMaxVerify + 1][kMaxVerify + 1][4] = {};  // [rows kept][M][p0 mod 4]
  double vms_by_m[kMaxVerify + 1] = {}, dms_by_k[kMaxVerify] = {};
  uint64_t vn_by_m[kMaxVerify + 1] = {}, dn_by_k[kMaxVerify] = {};
  int covered() const;
};

// Generates up to `gen` tokens after the prompt (first_logits = logits of the last prompt row). Every emitted
// token is pushed to out (and its argmax margin to margins). Stops after a stop token when `stop`.
void spec_generate(Engine& e, Drafter& d, Sampler& smp, const SpecConfig& sc, const float* first_logits,
                   int n_prompt, int gen, bool stop, std::vector<int>& out, std::vector<float>& margins,
                   SpecStats& st);

std::string spec_report(const SpecStats& st);

}  // namespace qsr
