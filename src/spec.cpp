#include "spec.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <random>

#include "arena.hpp"

namespace qsr {

namespace {

// Adaptive draft width: maximise expected emitted tokens per ms.
//   E(k) = 1 + sum_{j<=k} prod_{i<=j} p_i   (p_i: EMA of P(draft i accepted | drafts < i accepted))
//   C(k) = verify_ms(M = k + 1) + draft_ms(k)  (EMAs; unmeasured entries are estimated optimistically so that
//   every width gets measured once). Every probe_every steps the width above the best one is tried.
struct Adaptive {
  double p[kMaxVerify + 1];
  double vcost[kMaxVerify + 1];  // by M
  double dcost[kMaxVerify];      // by k
  uint64_t n = 0;
  Adaptive() {
    for (double& v : p) v = 0.7;
    for (double& v : vcost) v = -1;
    for (double& v : dcost) v = -1;
  }
  static double est(const double* c, int i, int lo, int hi) {
    if (c[i] >= 0) return c[i];
    double below = -1, any = -1;
    for (int j = lo; j <= hi; ++j) {
      if (c[j] < 0) continue;
      if (j < i) below = std::max(below, c[j]);
      any = any < 0 ? c[j] : std::min(any, c[j]);
    }
    if (below >= 0) return below;
    return any >= 0 ? 0.5 * any : 1.0;
  }
  int choose(int kmax, int probe_every) {
    ++n;
    int best = 0;
    double bv = -1, e = 1, prod = 1;
    for (int k = 0; k <= kmax; ++k) {
      if (k > 0) {
        prod *= p[k];
        e += prod;
      }
      const double c = est(vcost, k + 1, 1, kMaxVerify) + est(dcost, k, 0, kMaxVerify - 1);
      const double v = e / std::max(c, 1e-6);
      if (v > bv) { bv = v; best = k; }
    }
    probing = false;
    if (probe_every > 0 && best < kmax) {
      if (interval == 0) interval = uint64_t(probe_every);
      if (n >= next_probe) {
        ++best;  // try one draft more than the model says (keeps the acceptance estimate of that depth alive)
        probing = true;
        probe_k = best;
        next_probe = n + interval;
      }
    }
    return best;
  }
  // probe back-off: while the acceptance estimate at the probed depth stays below 0.15 (a useless drafter) every
  // probe doubles the interval (up to 16x); otherwise the interval is probe_every
  void probe_result(int nacc, int probe_every) {
    (void)nacc;
    if (!probing) return;
    if (p[probe_k] >= 0.15) interval = uint64_t(probe_every);
    else interval = std::min<uint64_t>(interval * 2, uint64_t(probe_every) * 16);
  }
  bool probing = false;
  int probe_k = 0;
  uint64_t interval = 0, next_probe = 0;
  static void ema(double& x, double v, double a) { x = x < 0 ? v : x + a * (v - x); }
  // Phase 5 (width stability): one stalled forward (a page fault, a burst of expert misses, a thermal pause) used to
  // set a width's cost for many steps -- a 370 ms verify at M = 3 kept the MTP width off k = 2 for a whole run
  // (logs/p5/dvocab_100000/mtp_code.log). A sample now counts at most 2x the current estimate, and a first sample at
  // most 3x the cheapest measured verify. Policy only: the widths never change the output.
  void note_verify(int M, double ms) {
    double lo = -1;
    for (double c : vcost)
      if (c >= 0) lo = lo < 0 ? c : std::min(lo, c);
    if (vcost[M] >= 0) ms = std::min(ms, 2.0 * vcost[M]);
    else if (lo >= 0) ms = std::min(ms, 3.0 * lo);
    ema(vcost[M], ms, 0.2);
  }
  void note_draft(int k, double ms) {
    if (dcost[k] >= 0) ms = std::min(ms, 2.0 * dcost[k]);
    ema(dcost[k], ms, 0.2);
  }
};

}  // namespace

int SpecStats::covered() const {
  int c = 0;
  for (int a = 1; a <= kMaxVerify; ++a)
    for (int m = a; m <= kMaxVerify; ++m)
      for (int r = 0; r < 4; ++r) c += coverage[a][m][r] ? 1 : 0;
  return c;
}

void spec_generate(Engine& e, Drafter* d, PromptLookup* pl, Sampler& smp, const SpecConfig& sc,
                   const float* first_logits, int n_prompt, int gen, bool stop, std::vector<int>& out,
                   std::vector<float>& margins, SpecStats& st, const GenHooks* hk) {
  if (gen <= 0) return;
  std::mt19937_64 drng(sc.debug_seed);
  const int kcap = std::min({sc.max_k, d ? d->max_drafts() : kMaxVerify - 1, kMaxVerify - 1});
  const int pcap = std::min(sc.max_k, kMaxVerify - 1);  // PLD widths (no drafter limit)
  auto is_stop = [&](int t) {
    if (hk && hk->stop_ids) return std::find(hk->stop_ids->begin(), hk->stop_ids->end(), t) != hk->stop_ids->end();
    return t == 248046 || t == kEos;
  };
  auto done = [&](int t) { return (stop && is_stop(t)) || int(out.size()) >= gen; };
  auto notify = [&](int n) {
    if (hk && hk->on_tokens && n > 0) hk->on_tokens(out.data() + (out.size() - size_t(n)), n);
  };
  std::deque<int> oov_win;
  int oov_n = 0;
  auto emit = [&](const float* lg) {
    const double t0 = now_s();
    float mg = 0.f;
    const int am = argmax_margin(lg, kVocab, &mg);
    const int t = smp.greedy() ? am : smp.sample(lg, kVocab);
    margins.push_back(mg);
    out.push_back(t);
    if (pl) pl->append(&t, 1);
    if (d && d->draft_vocab() < kVocab && sc.vocab_guard > 0) {
      oov_win.push_back(t >= d->draft_vocab());
      oov_n += oov_win.back();
      if (oov_win.size() > 64) {
        oov_n -= oov_win.front();
        oov_win.pop_front();
      }
      if (oov_n >= sc.vocab_guard) d->set_draft_vocab(kVocab);
    }
    if (d) st.draft_vocab_end = d->draft_vocab();
    st.sample_ms += 1e3 * (now_s() - t0);
    ++st.emitted;
    return t;
  };
  Adaptive ad;
  size_t wi = 0;
  if (pl) {  // prior of the alternative's rate: the model drafter (Phase-4 averages) or a plain decode step
    if (d) pl->set_alt_prior(2.2, 40.0);
    else pl->set_alt_prior(1.0, 25.0);
  }
  // oracle schedule (stress gate): cycle over (M, kept) for M = 1..8, kept = 1..M, then one (1, 1) step
  std::vector<std::pair<int, int>> sched;
  for (int m = 1; m <= kMaxVerify; ++m)
    for (int a = 1; a <= m; ++a) sched.push_back({m, a});
  sched.push_back({1, 1});
  size_t si = 0;
  int want_keep = 0;
  if (!sc.oracle.empty() && (d ? kcap : pcap) < kMaxVerify - 1) fail("--spec-debug-oracle needs max k 7");
  std::vector<int> drafts(kMaxVerify, 0), rows(kMaxVerify, 0), pdr(kMaxVerify, 0);
  auto corrupt = [&](int k) {
    if (sc.corrupt <= 0) return;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int i = 0; i < k; ++i)
      if (u(drng) < sc.corrupt) drafts[i] = int((uint64_t(drafts[i]) + 1 + drng() % uint64_t(kVocab - 1)) % kVocab);
  };
  enum Kind { MODEL, PLD, PLAIN };
  Kind kind = PLAIN;
  int kmodel = 0;        // drafts of the model drafter in a model cycle (before a PLD extension)
  double cycle_pre = 0;  // ms spent before the verify of the current cycle (draft / context absorb)
  // Decide the next cycle after the verify that started at p0 kept a rows (a = 0: after the prompt), the last
  // emitted token `anchor` not yet in the target. Sets kind, k and drafts; feeds the model drafter its context.
  auto plan = [&](int p0, int a, const int* toks, int anchor) -> int {
    const int remaining = gen - int(out.size());
    const double t0 = now_s();
    if (!sc.oracle.empty()) {
      const auto [m, keep] = sched[si++ % sched.size()];
      want_keep = keep;
      int k = std::max(0, std::min({m - 1, d ? kcap : pcap, remaining - 1}));
      if (d) d->step(e, p0, a, toks, anchor, k, drafts.data());
      const int s = p0 + a;  // the anchor's position; draft i is position s + 1 + i
      for (int i = 0; i < k; ++i) {
        const size_t q = size_t(s) + 1 + size_t(i);
        drafts[i] = q < sc.oracle.size() ? sc.oracle[q] : 0;
      }
      if (want_keep >= 1 && want_keep <= k) drafts[want_keep - 1] = (drafts[want_keep - 1] + 1) % kVocab;
      corrupt(k);
      kind = d ? MODEL : PLD;
      kmodel = d ? k : 0;
      cycle_pre = 1e3 * (now_s() - t0);
      return k;
    }
    if (pl) {
      const int room = std::max(0, std::min(pcap, remaining - 1));
      const int np = room > 0 ? pl->propose(room, pdr.data()) : 0;
      if (np > 0) {
        if (d) d->step(e, p0, a, toks, anchor, 0, nullptr);  // the model drafter absorbs the kept rows only
        const double ms = 1e3 * (now_s() - t0);
        pl->note_pld_overhead(ms);
        for (int i = 0; i < np; ++i) drafts[i] = pdr[i];
        corrupt(np);
        kind = PLD;
        kmodel = 0;
        cycle_pre = ms;
        return np;
      }
    }
    if (!d) {
      kind = PLAIN;
      kmodel = 0;
      cycle_pre = 1e3 * (now_s() - t0);
      return 0;
    }
    int k = sc.widths.empty() ? ad.choose(kcap, sc.probe_every) : sc.widths[wi++ % sc.widths.size()];
    k = std::max(0, std::min({k, kcap, remaining - 1}));
    d->step(e, p0, a, toks, anchor, k, drafts.data());
    const double ms = 1e3 * (now_s() - t0);
    st.dms_by_k[k] += ms;
    st.dn_by_k[k]++;
    ad.note_draft(k, ms);
    kmodel = k;
    if (pl && k > 0) k = pl->extend(drafts.data(), k, std::max(0, std::min(pcap, remaining - 1)), drafts.data());
    corrupt(k);
    kind = MODEL;
    cycle_pre = 1e3 * (now_s() - t0);
    return k;
  };

  int t = emit(first_logits);
  notify(1);
  if (done(t)) return;
  if (hk && hk->cancelled && hk->cancelled()) return;
  int k = plan(n_prompt, 0, nullptr, t);
  st.draft_ms += cycle_pre;
  int anchor = t;
  for (;;) {
    const int p0 = e.n_total();
    const int M = k + 1;
    rows[0] = anchor;
    for (int i = 0; i < k; ++i) rows[i + 1] = drafts[i];
    double t0 = now_s();
    e.set_verify(true);
    const float* L = e.forward(rows.data(), M, M);
    e.set_verify(false);
    const double vms = 1e3 * (now_s() - t0);
    st.verify_ms += vms;
    st.vms_by_m[M] += vms;
    st.vn_by_m[M]++;
    ad.note_verify(M, vms);
    int a = 0, tested = 0, nacc = 0;
    bool fin = false;
    for (int i = 0; i < M; ++i) {
      t = emit(L + size_t(i) * kVocab);
      a = i + 1;
      if (done(t)) { fin = true; break; }
      if (i < k) {
        ++tested;
        if (t == drafts[i]) { ++nacc; continue; }
      }
      break;
    }
    t0 = now_s();
    e.accept(a);
    HIP_CHECK(hipStreamSynchronize(e.stream()));
    const double ams = 1e3 * (now_s() - t0);
    st.accept_ms += ams;
    ++st.steps;
    st.drafted += uint64_t(k);
    st.accepted += uint64_t(nacc);
    st.hist[nacc]++;
    st.width_hist[k]++;
    st.coverage[a][M][p0 & 3]++;
    const double cyc = cycle_pre + vms + ams;
    if (kind == MODEL) {
      ++st.model_steps;
      st.model_emitted += uint64_t(a);
      st.model_ms += cyc;
      // the adaptive width only learns from the model drafter's own drafts
      const int mt = std::min(tested, kmodel), mn = std::min(nacc, kmodel);
      for (int j = 1; j <= mt; ++j) Adaptive::ema(ad.p[j], j <= mn ? 1.0 : 0.0, 0.1);
      if (sc.widths.empty()) ad.probe_result(mn, sc.probe_every);
      if (pl) {
        pl->observe_extension(kmodel, nacc);
        pl->note_alt(a, cyc);
      }
    } else if (kind == PLD) {
      ++st.pld_steps;
      st.pld_drafted += uint64_t(k);
      st.pld_accepted += uint64_t(nacc);
      st.pld_emitted += uint64_t(a);
      st.pld_hist[nacc]++;
      st.pld_ms += cyc;
      if (pl) pl->observe(k, nacc);
    } else {
      ++st.plain_steps;
      if (pl) pl->note_alt(a, cyc);
    }
    if (pl) pl->note_verify(M, vms + ams);
    notify(a);
    if (fin) break;
    if (hk && hk->cancelled && hk->cancelled()) break;
    anchor = t;
    k = plan(p0, a, out.data() + (out.size() - size_t(a)), anchor);
    st.draft_ms += cycle_pre;
  }
}

std::string spec_report(const SpecStats& st, const PromptLookup* pl) {
  char b[1024];
  std::string s;
  const double steps = double(std::max<uint64_t>(1, st.steps));
  std::snprintf(b, sizeof(b),
                "[spec] verify steps %llu, drafted %llu, accepted %llu (%.1f%%), emitted %llu, mean emitted/step %.3f, "
                "mean accepted drafts %.3f | ms/step: draft %.3f verify %.3f rollback %.3f sample %.3f | coverage "
                "(kept, M, p0%%4) %d/144\n",
                (unsigned long long)st.steps, (unsigned long long)st.drafted, (unsigned long long)st.accepted,
                100.0 * st.accepted / std::max<double>(1, double(st.drafted)), (unsigned long long)st.emitted,
                double(st.emitted - 1) / steps, st.accepted / steps, st.draft_ms / steps, st.verify_ms / steps,
                st.accept_ms / steps, st.sample_ms / steps, st.covered());
  s += b;
  if (st.draft_vocab_end) {
    std::snprintf(b, sizeof(b), "[spec] model drafter head vocabulary at the end: %d of %d ids%s\n", st.draft_vocab_end,
                  kVocab, st.draft_vocab_end == kVocab ? "" : " (--draft-vocab)");
    s += b;
  }
  s += "[spec] accepted-drafts histogram:";
  for (int i = 0; i <= kMaxVerify - 1; ++i) {
    std::snprintf(b, sizeof(b), " %d:%llu", i, (unsigned long long)st.hist[i]);
    s += b;
  }
  s += " | width histogram:";
  for (int i = 0; i < kMaxVerify; ++i) {
    std::snprintf(b, sizeof(b), " %d:%llu", i, (unsigned long long)st.width_hist[i]);
    s += b;
  }
  s += "\n[spec] mean verify ms by rows M:";
  for (int m = 1; m <= kMaxVerify; ++m) {
    std::snprintf(b, sizeof(b), " %d:%.2f(%llu)", m, st.vn_by_m[m] ? st.vms_by_m[m] / st.vn_by_m[m] : 0.0,
                  (unsigned long long)st.vn_by_m[m]);
    s += b;
  }
  s += " | mean draft ms by k:";
  for (int k = 0; k < kMaxVerify; ++k) {
    std::snprintf(b, sizeof(b), " %d:%.2f(%llu)", k, st.dn_by_k[k] ? st.dms_by_k[k] / st.dn_by_k[k] : 0.0,
                  (unsigned long long)st.dn_by_k[k]);
    s += b;
  }
  std::snprintf(b, sizeof(b),
                "\n[spec] cycles: model %llu (%.3f emitted/cycle, %.2f ms/cycle) | pld %llu (drafted %llu accepted %llu, "
                "%.3f emitted/cycle, %.2f ms/cycle) | plain %llu",
                (unsigned long long)st.model_steps, st.model_steps ? double(st.model_emitted) / st.model_steps : 0.0,
                st.model_steps ? st.model_ms / st.model_steps : 0.0, (unsigned long long)st.pld_steps,
                (unsigned long long)st.pld_drafted, (unsigned long long)st.pld_accepted,
                st.pld_steps ? double(st.pld_emitted) / st.pld_steps : 0.0, st.pld_steps ? st.pld_ms / st.pld_steps : 0.0,
                (unsigned long long)st.plain_steps);
  s += b;
  s += " | pld accepted histogram:";
  for (int i = 0; i <= kMaxVerify - 1; ++i) {
    std::snprintf(b, sizeof(b), " %d:%llu", i, (unsigned long long)st.pld_hist[i]);
    s += b;
  }
  if (pl) {
    const PromptLookup::Stats& p = pl->stats();
    std::snprintf(b, sizeof(b),
                  "\n[pld] lookups %ld matches %ld proposals %ld declined %ld | drafted %ld accepted %ld full %ld zero %ld | "
                  "extensions %ld (drafted %ld accepted %ld) | class acceptance %.2f %.2f %.2f %.2f %.2f | alt rate %.4f tok/ms",
                  p.lookups, p.matches, p.proposals, p.declined, p.drafted, p.accepted, p.full, p.zero, p.ext_cycles,
                  p.ext_drafted, p.ext_accepted, pl->class_accept(0), pl->class_accept(1), pl->class_accept(2),
                  pl->class_accept(3), pl->class_accept(4), pl->alt_rate());
    s += b;
  }
  s += "\n[spec] coverage triples (kept/M/p0mod4):";
  for (int a = 1; a <= kMaxVerify; ++a)
    for (int m = a; m <= kMaxVerify; ++m)
      for (int r = 0; r < 4; ++r)
        if (st.coverage[a][m][r]) {
          std::snprintf(b, sizeof(b), " %d/%d/%d", a, m, r);
          s += b;
        }
  s += "\n";
  return s;
}

}  // namespace qsr
