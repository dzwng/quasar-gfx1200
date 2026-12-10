#!/usr/bin/env python3
"""Compare greedy continuations: reference (run_ref.py --json-out) vs engine (quasar log).

  python3 ref/greedy_cmp.py REF.json ENG.log [--label NAME]
Prints the number of identical leading tokens and, at the first divergence, both logit margins.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_engine(path):
    ids, margins = [], []
    for line in open(path):
        if line.startswith("[quasar] generated ids:"):
            ids = [int(t) for t in line.split(":", 1)[1].split()]
        if line.startswith("[quasar] margins:"):
            margins = [float(t) for t in line.split(":", 1)[1].split()]
    return ids, margins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref_json")
    ap.add_argument("eng_log")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    ref = json.load(open(a.ref_json))
    rid, rm = ref["generated"], ref["margins"]
    eid, em = parse_engine(a.eng_log)
    lab = f"[{a.label}] " if a.label else ""
    n = min(len(rid), len(eid))
    k = next((i for i in range(n) if rid[i] != eid[i]), None)
    if k is None and len(rid) == len(eid):
        print(f"{lab}greedy: engine == reference for all {len(rid)} generated tokens "
              f"(min ref margin {min(rm):.4f}, min engine margin {min(em):.4f})")
        return 0
    if k is None:
        print(f"{lab}greedy: identical over the common {n} tokens, lengths differ (ref {len(rid)}, eng {len(eid)})")
        return 1
    print(f"{lab}greedy: first divergence at generated token {k}: ref {rid[k]} (margin {rm[k]:.4f}) vs engine "
          f"{eid[k]} (margin {em[k]:.4f}); {k} identical tokens before")
    return 1


if __name__ == "__main__":
    import memguard  # ARCHITECTURE_LOCK §8.1: RSS < 6 GiB self-limit, peak RSS printed at exit
    memguard.install(6.0, "greedy_cmp")
    sys.exit(main())
