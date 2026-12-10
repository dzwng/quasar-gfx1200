#!/usr/bin/env python3
"""Reference-vs-reference FP32 noise at discrete decisions (supporting evidence for the decision audit).

  python3 ref/noise.py A.pkl B.pkl [--audit shadow.json ...] [--label NAME] [--tie 1e-5]

A and B come from `run_ref.py --save-scores` on the same token sequence, both replaying the same engine
decisions (so their states follow the same discrete path) but with different prefill chunking (different
FP32 matmul blocking inside torch). Any difference between them is pure FP32 rounding noise of the reference.
Reports
  * self-disagreements: decision points where reference A and reference B pick different top-k sets, with
    their relative gaps (same definition as ref/audit.py);
  * the relative change of the boundary gap (p[k-th] - p[k+1-th]) / p[k-th] between A and B (percentiles);
  * for every engine/reference disagreement listed in the given audit JSON(s): the gap in A, the gap in B
    and |gap_A - gap_B|, i.e. how much the reference's own value of that gap moves under re-chunking.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memguard  # noqa: E402


def topk_set(v, k):
    order = np.argsort(-v, kind="stable")[:k]
    return set(int(i) for i in order)


def gap(v, a, b):
    va = [float(v[i]) for i in a]
    vb = [float(v[i]) for i in b]
    top = max(va)
    g = top - min(vb)
    return g, (g / abs(top) if top != 0 else 0.0)


def main():
    memguard.install(6.0, "noise")
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--audit", nargs="*", default=[])
    ap.add_argument("--label", default="")
    ap.add_argument("--tie", type=float, default=1e-5)
    a = ap.parse_args()
    lab = f"[{a.label}] " if a.label else ""
    A = pickle.load(open(a.a, "rb"))
    B = pickle.load(open(a.b, "rb"))
    for kind, k in (("router", 8), ("blocks", 512)):
        keys = sorted(set(A[kind]) & set(B[kind]))
        if not keys:
            continue
        self_dis, bnd = [], []
        for key in keys:
            pa, pb = A[kind][key], B[kind][key]
            sa, sb = topk_set(pa, k), topk_set(pb, k)
            if sa != sb:
                g, r = gap(pa, sorted(sa - sb), sorted(sb - sa))
                self_dis.append((key, sorted(sa - sb), sorted(sb - sa), g, r))
            oa = np.argsort(-pa, kind="stable")
            kth, nxt = oa[k - 1], oa[k]
            ga = (pa[kth] - pa[nxt]) / abs(pa[kth]) if pa[kth] != 0 else 0.0
            gb = (pb[kth] - pb[nxt]) / abs(pb[kth]) if pb[kth] != 0 else 0.0
            bnd.append(abs(ga - gb))
        bnd = np.array(bnd)
        nt = sum(1 for d in self_dis if d[4] >= a.tie)
        print(f"{lab}{kind}: {len(keys)} decision points compared (reference A vs reference B, same decisions, "
              f"different chunking)")
        print(f"{lab}  self-disagreements {len(self_dis)}, of which relative gap >= {a.tie:g}: {nt}")
        for key, x, y, g, r in self_dis[:12]:
            print(f"{lab}    L{key[0]:02d} pos {key[1]:5d}: A-only {x[:6]} B-only {y[:6]} gap {g:.3e} rel {r:.3e}")
        print(f"{lab}  |change of relative boundary gap| A vs B: median {np.median(bnd):.2e}, p99 "
              f"{np.percentile(bnd, 99):.2e}, max {bnd.max():.2e}")
    for path in a.audit:
        d = json.load(open(path))
        for r in d["disagreements"]:
            kind = r["kind"]
            key = (r["layer"], r["pos"])
            if key not in A[kind] or key not in B[kind]:
                continue
            ga, ra = gap(A[kind][key], r["ref_only"], r["eng_only"])
            gb, rb = gap(B[kind][key], r["ref_only"], r["eng_only"])
            print(f"{lab}{path}: {kind} L{key[0]:02d} pos {key[1]:5d} ref-only {r['ref_only'][:4]} eng-only "
                  f"{r['eng_only'][:4]}: rel gap in A {ra:+.3e}, in B {rb:+.3e}, |A-B| {abs(ra - rb):.3e}"
                  f" (abs {abs(ga - gb):.3e})")


if __name__ == "__main__":
    main()
