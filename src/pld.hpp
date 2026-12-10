// Phase 5: Prompt Lookup Decoding (PLD) - a host-side drafter with no VRAM and no GPU time.
// Design inherited from inkling-gfx1200 phase6 src/pld.hpp (6B gate 3), re-implemented for this engine.
//
// When the last few decided tokens also occur earlier in the history (prompt + everything emitted so far), the
// tokens that followed that occurrence are proposed as drafts to the SAME verify forward the model drafters use
// (spec.cpp: Engine::forward in verify mode + Engine::accept). The target decides every emitted token with the
// same sampler on bit-identical logits, so the output cannot change (Lock 3); PLD only changes how many rows a
// verify forward has.
//
//   index    per n in [nmin, nmax]: a direct-mapped table hash(n-gram) -> END index of its most recent
//            occurrence (2^table_bits int32 entries per n). A colliding n-gram replaces the entry; a hit is always
//            checked against the tokens, so a collision can only lose a match, never propose a wrong position.
//            n-grams are inserted lazily up to the token before the current suffix (the suffix never finds itself).
//   lookup   longest suffix first (nmax .. nmin), most recent occurrence; the match is extended backwards (up to
//            32 tokens): its length is the confidence class.
//   drafts   the tokens after the occurrence; running into the suffix itself continues periodically.
//
// Policy (measured costs, per request):
//   PLD cycle   drafts from the lookup alone, no model-drafter forward. Chosen when the expected tokens per ms of
//               the best width K (E[tokens | K] = 1 + a + .. + a^K with a = the class's per-token acceptance,
//               estimated from this request's own PLD cycles with a prior; cost = measured verify ms at M = K+1 +
//               measured fixed cost of a cycle) beats the measured rate of the alternative (the model drafter's
//               recent cycles, or plain decode when there is no model drafter) by `margin`.
//   extension   otherwise the model drafter drafts k tokens; if the lookup predicts exactly these k tokens its next
//               tokens are appended (up to 7 drafts) while the extension's acceptance estimate is >= ext_min.
// The model drafter's adaptive width sees only its own drafts (never a PLD cycle or an extension).
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace qsr {

class PromptLookup {
 public:
  static constexpr int kClasses = 5;  // match length 3 | 4 | 5..7 | >= 8 | copy in progress
  struct Params {
    int nmin = 3, nmax = 5;
    int kmax = 7;
    int min_drafts = 1;
    double prior[kClasses] = {0.45, 0.60, 0.75, 0.88, 0.95};
    double prior_n = 3.0;
    double decay = 0.90;
    double relax = 0.98;
    double margin = 0.05;
    double ext_min = 0.55;
    int table_bits = 20;
    bool force = false;  // debug/stress: every match is a PLD cycle (no rate test)
  };
  struct Stats {
    long lookups = 0, matches = 0, proposals = 0, drafted = 0, accepted = 0, full = 0, zero = 0, declined = 0;
    long ext_cycles = 0, ext_drafted = 0, ext_accepted = 0;
  };

  PromptLookup() : PromptLookup(Params{}) {}
  explicit PromptLookup(const Params& p) : p_(p) {
    p_.nmin = std::max(2, p_.nmin);
    p_.nmax = std::clamp(p_.nmax, p_.nmin, kMaxN);
    p_.kmax = std::clamp(p_.kmax, 1, 7);
    mask_ = (uint32_t(1) << p_.table_bits) - 1;
    tab_.assign(size_t(p_.nmax - p_.nmin + 1), std::vector<int32_t>(size_t(mask_) + 1, -1));
    for (int m = 0; m <= 8; ++m) { vms_[m] = kVms0[m]; seen_[m] = false; }
    for (int c = 0; c < kClasses; ++c) trials_[c] = succ_[c] = 0.0;
  }

  const Params& params() const { return p_; }
  const Stats& stats() const { return st_; }
  size_t size() const { return hist_.size(); }
  double class_accept(int c) const { return (succ_[c] + p_.prior[c] * p_.prior_n) / (trials_[c] + p_.prior_n); }
  double alt_rate() const { return alt_rate_; }
  double verify_ms(int M) const { return vms_[std::clamp(M, 1, 8)]; }
  int last_class() const { return cls_; }

  void reset(const int* toks, int n) {
    hist_.assign(toks, toks + n);
    for (auto& t : tab_) std::fill(t.begin(), t.end(), -1);
    indexed_ = 0;
  }
  void append(const int* toks, int n) { hist_.insert(hist_.end(), toks, toks + n); }

  // ---- measurements of the decode loop
  // one verify forward of M rows + its accept took `ms`
  void note_verify(int M, double ms) {
    M = std::clamp(M, 1, 8);
    // a stalled forward counts at most 2x the current estimate (or 3x the model's prior ratio for a first sample)
    if (seen_[M]) ms = std::min(ms, 2.0 * vms_[M]);
    else
      for (int m = 1; m <= 8; ++m)
        if (seen_[m]) ms = std::min(ms, 3.0 * vms_[m] * kVms0[M] / kVms0[m]);
    vms_[M] = seen_[M] ? 0.8 * vms_[M] + 0.2 * ms : ms;
    if (!seen_[M]) {
      seen_[M] = true;
      for (int m = 1; m <= 8; ++m)
        if (!seen_[m]) vms_[m] = kVms0[m] * vms_[M] / kVms0[M];
    }
  }
  // fixed per-cycle cost of a PLD cycle besides the verify (model-drafter context update, sampling)
  void note_pld_overhead(double ms) {
    if (ovh_seen_) ms = std::min(ms, 2.0 * ovh_ + 0.5);
    ovh_ = ovh_seen_ ? 0.8 * ovh_ + 0.2 * ms : ms;
    ovh_seen_ = true;
  }
  // a cycle of the alternative (model drafter, or a plain decode step) emitted `tokens` in `ms`
  void note_alt(int tokens, double ms) {
    if (ms <= 0) return;
    alt_tok_ = 0.85 * alt_tok_ + double(tokens);
    alt_ms_ = 0.85 * alt_ms_ + ms;
    alt_rate_ = alt_tok_ / alt_ms_;
    alt_seen_ = true;
  }
  // prior of the alternative's rate before any cycle of it was measured
  void set_alt_prior(double tokens_per_cycle, double ms_per_cycle) {
    alt_tok_ = tokens_per_cycle * 3;
    alt_ms_ = ms_per_cycle * 3;
    alt_rate_ = alt_tok_ / alt_ms_;
  }

  // Step 1: look the suffix up. Returns the drafts of a PLD cycle (0 = no match or not worth it), proposals in out.
  int propose(int room, int* out, int* match = nullptr) {
    ++st_.lookups;
    const int L = int(hist_.size());
    index_upto(L - 1);
    j_ = -1;
    cls_ = -1;
    if (match) *match = 0;
    int n = 0;
    for (n = std::min(p_.nmax, L - 1); n >= p_.nmin; --n) {
      const int cand = tab_[size_t(n - p_.nmin)][hash(L - 1, n) & mask_];
      if (cand >= 0 && cand < L - 1 &&
          std::equal(hist_.begin() + (L - n), hist_.end(), hist_.begin() + (cand - n + 1))) {
        j_ = cand;
        break;
      }
    }
    if (j_ < 0) {
      streak_ = false;
      return 0;
    }
    ++st_.matches;
    int m = n;
    while (m < kMaxMatch && j_ - m >= 0 && hist_[size_t(j_ - m)] == hist_[size_t(L - 1 - m)]) ++m;
    if (match) *match = m;
    cls_ = streak_ ? 4 : m >= 8 ? 3 : m >= 5 ? 2 : m == 4 ? 1 : 0;
    const int kcap = std::min(p_.kmax, room);
    if (kcap < p_.min_drafts) return 0;
    if (p_.force) {
      fill(kcap, out);
      ++st_.proposals;
      return kcap;
    }
    const double a = class_accept(cls_);
    int best = 0;
    double best_rate = 0, e = 1.0, run = 1.0;
    for (int k = 1; k <= kcap; ++k) {
      run *= a;
      e += run;
      const double r = e / (vms_[k + 1] + ovh_);
      if (k >= p_.min_drafts && r > best_rate) { best_rate = r; best = k; }
    }
    if (best == 0 || best_rate < alt_rate_ * (1.0 + p_.margin)) {
      ++st_.declined;
      trials_[cls_] *= p_.relax;
      succ_[cls_] *= p_.relax;
      return 0;
    }
    fill(best, out);
    ++st_.proposals;
    return best;
  }
  // result of the PLD cycle that verified the last proposal
  void observe(int proposed, int accepted) {
    if (proposed <= 0 || cls_ < 0) return;
    st_.drafted += proposed;
    st_.accepted += accepted;
    st_.full += accepted == proposed;
    st_.zero += accepted == 0;
    trials_[cls_] = trials_[cls_] * p_.decay + double(accepted + (accepted < proposed ? 1 : 0));
    succ_[cls_] = succ_[cls_] * p_.decay + double(accepted);
    streak_ = accepted == proposed;
  }

  // Step 2 (model cycle): ds = the model drafter's k drafts; if the lookup of this cycle predicts exactly these
  // k tokens, append its next tokens to out (out holds ds[0..k)). Returns the total number of drafts.
  int extend(const int* ds, int k, int room, int* out) {
    ext_k_ = 0;
    if (j_ < 0 || k <= 0) return k;
    const int kcap = std::min(p_.kmax, room);
    if (kcap <= k || (!p_.force && ext_accept() < p_.ext_min)) return k;
    int c[8];
    fill(kcap, c);
    if (!std::equal(ds, ds + k, c)) return k;
    for (int i = k; i < kcap; ++i) out[i] = c[i];
    ext_k_ = kcap - k;
    return kcap;
  }
  void observe_extension(int k, int accepted) {
    if (ext_k_ <= 0) return;
    ++st_.ext_cycles;
    st_.ext_drafted += ext_k_;
    if (accepted < k) return;  // the extension was never reached
    const int n = accepted - k;
    st_.ext_accepted += n;
    ext_trials_ = ext_trials_ * p_.decay + double(n + (n < ext_k_ ? 1 : 0));
    ext_succ_ = ext_succ_ * p_.decay + double(n);
    streak_ = n == ext_k_;
    if (streak_) {
      trials_[4] = trials_[4] * p_.decay + double(k + n);
      succ_[4] = succ_[4] * p_.decay + double(k + n);
    }
  }
  double ext_accept() const { return (ext_succ_ + 0.8 * p_.prior_n) / (ext_trials_ + p_.prior_n); }

 private:
  static constexpr int kMaxN = 8, kMaxMatch = 32;
  // verify + accept ms by rows M before anything is measured (Phase 4, docs/phase4_report.md); only the ratios
  // matter until note_verify has seen a width
  static constexpr double kVms0[9] = {0, 25.0, 27.0, 29.5, 35.0, 41.0, 40.0, 43.5, 52.0};

  void fill(int k, int* out) const {
    const int L = int(hist_.size()), period = L - 1 - j_;
    for (int i = 0; i < k; ++i) out[i] = i < period ? hist_[size_t(j_ + 1 + i)] : out[i - period];
  }
  uint32_t hash(int end, int n) const {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ uint64_t(n);
    for (int i = end - n + 1; i <= end; ++i) {
      h ^= uint64_t(uint32_t(hist_[size_t(i)]));
      h *= 0xFF51AFD7ED558CCDull;
      h ^= h >> 29;
    }
    return uint32_t(h ^ (h >> 32));
  }
  void index_upto(int end) {  // n-grams ending at indices [indexed_, end)
    for (int e = indexed_; e < end; ++e)
      for (int n = p_.nmin; n <= p_.nmax && n <= e + 1; ++n) tab_[size_t(n - p_.nmin)][hash(e, n) & mask_] = e;
    indexed_ = std::max(indexed_, end);
  }

  Params p_;
  std::vector<int> hist_;
  std::vector<std::vector<int32_t>> tab_;
  uint32_t mask_ = 0;
  int indexed_ = 0;
  int j_ = -1, cls_ = -1, ext_k_ = 0;
  bool streak_ = false;
  double trials_[kClasses], succ_[kClasses];
  double ext_trials_ = 0, ext_succ_ = 0;
  double vms_[9];
  bool seen_[9];
  double ovh_ = 0.5;
  bool ovh_seen_ = false;
  double alt_tok_ = 3, alt_ms_ = 75, alt_rate_ = 0.04;
  bool alt_seen_ = false;
  Stats st_;
};

}  // namespace qsr
