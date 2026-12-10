#!/usr/bin/env python3
"""Parity: compare an engine dump with a reference dump (format: ref/qdump.py).

  python3 ref/compare.py REF.qdmp ENG.qdmp [--json OUT] [--label NAME]

Per position (intersection of positions with the same input token):
  logits cosine, max |diff|, KLD(ref || eng) = sum p_ref (log p_ref - log p_eng) in float64,
  top-1 agreement (+ ref top-1 margin), NaN/Inf check;
  per-layer residual cosine for all layers (min / mean over positions reported).
Gate (Phase 1): every position cos > 0.9999 and KLD < 0.001, no NaN/Inf. Thresholds are fixed.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qdump import Dump  # noqa: E402
import memguard  # noqa: E402

COS_MIN = 0.9999
KLD_MAX = 0.001


# NOTE: all arithmetic is done in torch float64. numpy 1.26.4 on this Python 3.14 install corrupts operands
# through its temporary-elision optimisation (`a - b` on large arrays can overwrite `a` in place).
def T(x):
    return torch.from_numpy(np.array(x, dtype=np.float64))


def cos(a, b):
    a, b = T(a), T(b)
    return float((a @ b) / (a.norm() * b.norm()))


def logsoftmax(x):
    return torch.log_softmax(T(x), dim=-1)


def main():
    memguard.install(6.0, "compare")
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("eng")
    ap.add_argument("--json")
    ap.add_argument("--label", default="")
    ap.add_argument("--layer-gate", type=float, default=None,
                    help="also require every layer residual cosine > this at every position (replay gate: 0.99999)")
    a = ap.parse_args()
    R, E = Dump(a.ref), Dump(a.eng)
    assert (R.n_layers, R.width, R.vocab) == (E.n_layers, E.width, E.vocab)
    ri, ei = R.index_by_pos(), E.index_by_pos()
    common = sorted(set(ri) & set(ei))
    rows = []
    layer_cos = np.zeros((len(common), R.n_layers))
    nonfinite = 0
    for n, p in enumerate(common):
        i, j = ri[p], ei[p]
        if R.tok(i) != E.tok(j):
            sys.exit(f"token mismatch at pos {p}: ref {R.tok(i)} eng {E.tok(j)}")
        lr, le = R.logits(i), E.logits(j)
        rr, re = R.resid(i), E.resid(j)
        fin = bool(torch.isfinite(T(le)).all() and torch.isfinite(T(re)).all())
        nonfinite += (not fin)
        for L in range(R.n_layers):
            layer_cos[n, L] = cos(rr[L], re[L])
        lpr, lpe = logsoftmax(lr), logsoftmax(le)
        kld = float((lpr.exp() * (lpr - lpe)).sum())
        top_r, top_e = int(torch.argmax(T(lr))), int(torch.argmax(T(le)))
        srt = torch.sort(T(lr)).values
        rows.append({"pos": p, "tok": R.tok(i), "cos": cos(lr, le), "maxabs": float((T(lr) - T(le)).abs().max()),
                     "kld": kld, "top1_ref": top_r, "top1_eng": top_e, "top1_agree": top_r == top_e,
                     "ref_margin": float(srt[-1] - srt[-2]), "finite": fin})
    worst_cos = min(r["cos"] for r in rows)
    worst_kld = max(r["kld"] for r in rows)
    agree = sum(r["top1_agree"] for r in rows)
    ok = worst_cos > COS_MIN and worst_kld < KLD_MAX and nonfinite == 0
    lab = f"[{a.label}] " if a.label else ""
    bad_pos = [r["pos"] for r in rows if not (r["cos"] > COS_MIN and r["kld"] < KLD_MAX)]
    layer_fail = []
    if a.layer_gate is not None:
        for n, p in enumerate(common):
            for L in range(R.n_layers):
                if not layer_cos[n, L] > a.layer_gate:
                    layer_fail.append((p, L, float(layer_cos[n, L])))
        ok = ok and not layer_fail
    print(f"{lab}positions {len(rows)} (pos {common[0]}..{common[-1]})")
    print(f"{lab}logits: min cos {worst_cos:.8f} (gate > {COS_MIN}), max KLD {worst_kld:.3e} (gate < {KLD_MAX}), "
          f"mean KLD {np.mean([r['kld'] for r in rows]):.3e}, max|d| {max(r['maxabs'] for r in rows):.4e}")
    print(f"{lab}top-1 agreement {agree}/{len(rows)}; non-finite positions {nonfinite}")
    for r in rows:
        if not r["top1_agree"]:
            print(f"{lab}  top-1 differs at pos {r['pos']}: ref {r['top1_ref']} eng {r['top1_eng']} "
                  f"(ref margin {r['ref_margin']:.4f})")
    lmin, lmean = layer_cos.min(axis=0), layer_cos.mean(axis=0)
    print(f"{lab}per-layer residual cosine (min over positions):")
    for L0 in range(0, R.n_layers, 8):
        print(f"{lab}  " + "  ".join(f"L{L:02d} {lmin[L]:.7f}" for L in range(L0, min(L0 + 8, R.n_layers))))
    print(f"{lab}logit-gate failing positions: {len(bad_pos)}" + (f" {bad_pos[:20]}" if bad_pos else ""))
    if a.layer_gate is not None:
        print(f"{lab}layer-gate (> {a.layer_gate}) failing (pos, layer): {len(layer_fail)}"
              + (" " + " ".join(f"({p},{L}:{c:.7f})" for p, L, c in layer_fail[:12]) if layer_fail else ""))
    print(f"{lab}min layer cosine over all layers/positions {layer_cos.min():.8f}")
    print(f"{lab}GATE {'PASS' if ok else 'FAIL'}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"label": a.label, "positions": len(rows), "min_cos": worst_cos, "max_kld": worst_kld,
                       "top1_agree": agree, "nonfinite": nonfinite, "pass": ok,
                       "layer_cos_min": lmin.tolist(), "layer_cos_mean": lmean.tolist(), "bad_pos": bad_pos,
                       "layer_fail": layer_fail, "layer_gate": a.layer_gate, "rows": rows}, f, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
