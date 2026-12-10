#!/usr/bin/env python3
"""Decision audit (ARCHITECTURE_LOCK §7.1 item 2 as amended by §8.1).

  python3 ref/audit.py AUDIT.json [AUDIT2.json ...] [--label NAME] [--tol 1e-3]

Input: the JSON written by `run_ref.py --audit-out` in either mode
  replay : the reference followed the engine's decisions and, at every decision point, also computed its own
           choice from the same (replayed) state ("shadow" decisions). JUDGED: every shadow disagreement must
           have relative gap < --tol (1e-3, §8.1); one >= tol is a bug.
  free   : the reference used its OWN decisions (free-running) and compared each with the engine's.
           REPORTED, not judged (§8.1): after the first flip the two states differ, so later ("downstream")
           disagreements are not comparable. Clean ones (no earlier disagreement in their causal past) are
           listed with their gap for information.
For each disagreement: gap = max(reference-only values) - min(engine-only values) in the reference's own FP32
values (router: softmax probabilities; QSA: indexer block scores); relative gap = gap / max(reference-only).
Exit status 0 iff no replay-mode disagreement has relative gap >= tol.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memguard  # noqa: E402


def main():
    memguard.install(6.0, "audit")
    ap = argparse.ArgumentParser()
    ap.add_argument("audits", nargs="+")
    ap.add_argument("--label", default="")
    ap.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args()
    lab = f"[{a.label}] " if a.label else ""
    bugs = 0
    judged = 0
    for path in a.audits:
        d = json.load(open(path))
        dis = sorted(d["disagreements"], key=lambda r: (r["pos"], r["layer"]))
        over = [r for r in dis if r["gap_rel"] >= a.tol]
        maxrel = max((r["gap_rel"] for r in dis), default=0.0)
        if d["mode"] == "replay":
            judged += 1
            bugs += len(over)
            print(f"{lab}{path}: mode replay (JUDGED, tol {a.tol:g}): {d['n_router_dec']} router decisions "
                  f"(layer x position) + {d['n_block_dec']} QSA block-set decisions; shadow disagreements "
                  f"{len(dis)}, max relative gap {maxrel:.3e}, >= tol: {len(over)}")
        else:
            print(f"{lab}{path}: mode free (reported, not judged): {d['n_router_dec']} router + "
                  f"{d['n_block_dec']} block-set decisions compared; disagreements {len(dis)}")
        first = None
        for r in dis:
            clean = first is None or (r["pos"], r["layer"]) <= first
            if first is None:
                first = (r["pos"], r["layer"])
            if d["mode"] == "replay":
                tag = "BUG (>= tol)" if r["gap_rel"] >= a.tol else "< tol"
            else:
                tag = "clean" if clean else "downstream"
            print(f"{lab}  {r['kind']:6s} L{r['layer']:02d} pos {r['pos']:5d}: ref-only {r['ref_only'][:6]}"
                  f"{'...' if len(r['ref_only']) > 6 else ''} eng-only {r['eng_only'][:6]}"
                  f"{'...' if len(r['eng_only']) > 6 else ''} gap {r['gap_abs']:.3e} rel {r['gap_rel']:.3e} [{tag}]")
        if d["mode"] == "free" and first is not None:
            nclean = sum(1 for r in dis if (r["pos"], r["layer"]) <= first)
            print(f"{lab}  free mode: first disagreement at (pos {first[0]}, layer {first[1]}); clean "
                  f"disagreements {nclean}, downstream {len(dis) - nclean}")
    if judged == 0:
        print(f"{lab}AUDIT (no replay-mode audit given: nothing judged)")
        return 0
    print(f"{lab}AUDIT {'PASS' if bugs == 0 else 'FAIL'} ({bugs} replay-mode shadow disagreements with relative "
          f"gap >= {a.tol:g})")
    return 0 if bugs == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
