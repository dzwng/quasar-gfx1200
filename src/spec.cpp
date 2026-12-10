#include "spec.hpp"

#include <algorithm>
#include <cmath>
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
};

}  // namespace

int SpecStats::covered() const {
  int c = 0;
  for (int a = 1; a <= kMaxVerify; ++a)
    for (int m = a; m <= kMaxVerify; ++m)
      for (int r = 0; r < 4; ++r) c += coverage[a][m][r] ? 1 : 0;
  return c;
}

void spec_generate(Engine& e, Drafter& d, Sampler& smp, const SpecConfig& sc, const float* first_logits,
                   int n_prompt, int gen, bool stop, std::vector<int>& out, std::vector<float>& margins,
                   SpecStats& st) {
  if (gen <= 0) return;
  std::mt19937_64 drng(sc.debug_seed);
  const int kcap = std::min({sc.max_k, d.max_drafts(), kMaxVerify - 1});
  auto done = [&](int t) { return (stop && (t == 248046 || t == kEos)) || int(out.size()) >= gen; };
  auto emit = [&](const float* lg) {
    const double t0 = now_s();
    float mg = 0.f;
    const int am = argmax_margin(lg, kVocab, &mg);
    const int t = smp.greedy() ? am : smp.sample(lg, kVocab);
    margins.push_back(mg);
    out.push_back(t);
    st.sample_ms += 1e3 * (now_s() - t0);
    ++st.emitted;
    return t;
  };
  Adaptive ad;
  size_t wi = 0;
  // oracle schedule (stress gate): cycle over (M, kept) for M = 1..8, kept = 1..M, then one (1, 1) step
  std::vector<std::pair<int, int>> sched;
  for (int m = 1; m <= kMaxVerify; ++m)
    for (int a = 1; a <= m; ++a) sched.push_back({m, a});
  sched.push_back({1, 1});
  size_t si = 0;
  int want_keep = 0;
  if (!sc.oracle.empty() && kcap < kMaxVerify - 1) fail("--spec-debug-oracle needs max k 7");
  auto choose = [&]() {
    const int remaining = gen - int(out.size());
    int k;
    if (!sc.oracle.empty()) {
      const auto [m, a] = sched[si++ % sched.size()];
      want_keep = a;
      k = m - 1;
    } else {
      k = sc.widths.empty() ? ad.choose(kcap, sc.probe_every) : sc.widths[wi++ % sc.widths.size()];
    }
    k = std::max(0, std::min({k, kcap, remaining - 1}));
    return k;
  };
  std::vector<int> drafts(kMaxVerify, 0), rows(kMaxVerify, 0);
  auto corrupt = [&](int k) {
    if (sc.corrupt <= 0) return;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int i = 0; i < k; ++i)
      if (u(drng) < sc.corrupt) drafts[i] = int((uint64_t(drafts[i]) + 1 + drng() % uint64_t(kVocab - 1)) % kVocab);
  };
  auto draft = [&](int p0, int a, const int* toks, int anchor, int k) {
    const double t0 = now_s();
    d.step(e, p0, a, toks, anchor, k, drafts.data());
    const double ms = 1e3 * (now_s() - t0);
    st.draft_ms += ms;
    st.dms_by_k[k] += ms;
    st.dn_by_k[k]++;
    Adaptive::ema(ad.dcost[k], ms, 0.2);
    if (!sc.oracle.empty()) {  // the anchor is at position s = p0 + a; draft i is position s + 1 + i
      const int s = p0 + a;
      for (int i = 0; i < k; ++i) {
        const size_t q = size_t(s) + 1 + size_t(i);
        drafts[i] = q < sc.oracle.size() ? sc.oracle[q] : 0;
      }
      if (want_keep >= 1 && want_keep <= k) drafts[want_keep - 1] = (drafts[want_keep - 1] + 1) % kVocab;
    }
    corrupt(k);
  };

  int t = emit(first_logits);
  if (done(t)) return;
  int k = choose();
  draft(n_prompt, 0, nullptr, t, k);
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
    Adaptive::ema(ad.vcost[M], vms, 0.2);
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
    st.accept_ms += 1e3 * (now_s() - t0);
    ++st.steps;
    st.drafted += uint64_t(k);
    st.accepted += uint64_t(nacc);
    st.hist[nacc]++;
    st.width_hist[k]++;
    st.coverage[a][M][p0 & 3]++;
    for (int j = 1; j <= tested; ++j) Adaptive::ema(ad.p[j], j <= nacc ? 1.0 : 0.0, 0.1);
    if (sc.widths.empty()) ad.probe_result(nacc, sc.probe_every);
    if (fin) break;
    anchor = t;
    k = choose();
    draft(p0, a, out.data() + (out.size() - size_t(a)), anchor, k);
  }
}

std::string spec_report(const SpecStats& st) {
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
