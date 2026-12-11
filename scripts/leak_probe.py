#!/usr/bin/env python3
"""Host-heap growth probe of `quasar --serve` (Phase 6): per configuration, a series of requests on one engine,
anonymous RSS (STATS rss_anon_mib) after each; prints growth per request and per generated token.
    python3 scripts/leak_probe.py [--bin build/quasar] [--modes off,pld,mtp] [--reqs 8] [--gen 1000]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve_gate import ROOT, Serve  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/quasar")
    ap.add_argument("--modes", default="off,pld,mtp")
    ap.add_argument("--reqs", type=int, default=8)
    ap.add_argument("--gen", type=int, default=1000)
    ap.add_argument("--out", default="logs/p6/leak_probe")
    ap.add_argument("--extra", default="")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    prompt = [int(x) for x in open(ROOT / "logs/parity/prose.prompt.ids").read().split()]
    for mode in a.modes.split(","):
        s = Serve([a.bin, "--spec", mode, "--max-ctx", "16384", *a.extra.split()], out / f"{mode}.log")
        rows = []
        for i in range(a.reqs):
            r = s.gen(i + 1, prompt, max_tokens=a.gen, temp=0.8, seed=i, spec=mode, reuse=(i % 2 == 0))
            st = json.loads(s.cmd("STATS")[6:])
            rows.append((len(r["tokens"]), st["rss_anon_mib"]))
            print(f"[{mode}] req {i + 1}: gen {len(r['tokens'])} src {r['pre']['src']} anon {st['rss_anon_mib']:.1f} MiB", flush=True)
        s.quit()
        g = sum(n for n, _ in rows[1:])
        d = rows[-1][1] - rows[0][1]
        print(f"[{mode}] growth after request 1: {d:.1f} MiB over {len(rows) - 1} requests / {g} tokens = "
              f"{d / max(1, len(rows) - 1):.2f} MiB/request, {d * 1024 / max(1, g):.2f} KiB/token", flush=True)


if __name__ == "__main__":
    main()
