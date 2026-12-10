#!/usr/bin/env python3
"""Indexer block-key provenance of QSA block-set disagreements.

  python3 ref/keycheck.py ENGINE.state REF_SCORES.pkl SHADOW.json [--tol 1e-3]

ENGINE.state : `quasar --dump-state` after the same token sequence (committed indexer block keys, BF16)
REF_SCORES   : `run_ref.py --save-scores` of the replay run (reference block keys + indexer queries iq at every
               selection-active QSA decision)
SHADOW.json  : the replay-mode audit
Reports (1) how many BF16 block-key elements differ between engine and reference and by how many ulps, and
(2) for every block-set disagreement: the reference's relative gap computed with the reference's own keys and
with the engine's keys (same reference query iq). If the gap changes sign / collapses when only the keys are
swapped, the disagreement is caused by BF16 rounding of the cached keys (ARCHITECTURE_LOCK: keys are BF16 at the
cache boundary), whose inputs differ between two FP32 implementations at the 1e-7 level.
"""
import argparse
import json
import os
import pickle
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memguard  # noqa: E402

NQSA, NGDN, WIDTH = 10, 30, 8192


def engine_bk(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"QSTATE01"
        n_total, n_commit, nbc, _ = struct.unpack("<4i", f.read(16))
        f.seek(4 * n_total, 1)
        f.seek(NGDN * 32 * 128 * 128 * 4 + NGDN * 8192 * 3 * 4 + 9 * WIDTH * 4, 1)
        bks = {}
        for qi in range(NQSA):
            f.seek(nbc * 8192, 1)
            bks[qi] = np.frombuffer(f.read(nbc * 128 * 2), dtype="<i2").reshape(nbc, 128).copy()
            f.seek((n_total - nbc * 4) * (1024 + 1024 + 256), 1)
            f.seek((n_total // 4 - nbc) * 256, 1)
        return bks, nbc


def bf2f(a):
    return (a.astype(np.uint16).astype(np.uint32) << 16).view(np.float32)


def scores(iq, bk):
    k = bf2f(bk).astype(np.float64)
    return np.maximum(iq.astype(np.float64) @ k.T, 0).sum(axis=0) / np.sqrt(128.0)


def rel_gap(sc, a, b):
    top = max(sc[i] for i in a)
    return (top - min(sc[i] for i in b)) / abs(top)


def main():
    memguard.install(6.0, "keycheck")
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("pkl")
    ap.add_argument("shadow")
    ap.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args()
    ebk, nbc = engine_bk(a.state)
    R = pickle.load(open(a.pkl, "rb"))
    tot = diff = 0
    ulps = {}
    for qi in range(NQSA):
        L = 4 * qi + 3
        rb = R["bk"][L][:nbc]
        eb = ebk[qi][: rb.shape[0]]
        d = rb != eb
        tot += d.size
        diff += int(d.sum())
        u = np.abs(rb.astype(np.int32) - eb.astype(np.int32))[d]
        for v in u:
            ulps[int(v)] = ulps.get(int(v), 0) + 1
    print(f"block keys: {diff} of {tot} BF16 elements differ between engine and reference "
          f"({100.0 * diff / max(tot, 1):.3f}%); |bit difference| histogram {dict(sorted(ulps.items())[:8])}")
    dis = [r for r in json.load(open(a.shadow))["disagreements"] if r["kind"] == "blocks"]
    nflip = 0
    for r in sorted(dis, key=lambda r: -r["gap_rel"]):
        L, pos = r["layer"], r["pos"]
        iq = R["iq"].get((L, pos))
        if iq is None:
            continue
        nb = (pos + 1) // 4
        own = scores(iq, R["bk"][L][:nb])
        eng = scores(iq, ebk[(L + 1) // 4 - 1][:nb])
        g_own, g_eng = rel_gap(own, r["ref_only"], r["eng_only"]), rel_gap(eng, r["ref_only"], r["eng_only"])
        flip = g_eng <= 0
        nflip += flip
        print(f"  blocks L{L:02d} pos {pos}: ref-only {r['ref_only'][:3]} eng-only {r['eng_only'][:3]}  rel gap with "
              f"reference keys {g_own:+.3e}, with engine keys {g_eng:+.3e}"
              f"{'  -> engine keys make the reference choose like the engine' if flip else ''}"
              f"{'  [>= tol]' if r['gap_rel'] >= a.tol else ''}")
    print(f"block-set disagreements explained by the key bytes alone: {nflip} of {len(dis)}")


if __name__ == "__main__":
    main()
