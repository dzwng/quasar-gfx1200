#!/usr/bin/env python3
"""Check build/select_test output against the reference's selection rule (qwen4_ref.select_blocks):
scores = sum_h relu(q_h . key) / sqrt(128); top-512 blocks, higher score first, ties -> lower block index;
token list = selected blocks ascending (4 tokens each) + tail tokens nb*4..pos.
  python3 ref/test_select.py OUT.bin
"""
import math
import os
import struct
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4_ref as R  # noqa: E402


def main(path):
    data = open(path, "rb").read()
    off, cases, fails = 0, 0, 0
    while off < len(data):
        nb, pos = struct.unpack_from("<2i", data, off)
        off += 8
        iq = torch.frombuffer(bytearray(data[off:off + 4 * 512]), dtype=torch.float32).reshape(4, 128)
        off += 4 * 512
        bk = torch.frombuffer(bytearray(data[off:off + 2 * nb * 128]), dtype=torch.bfloat16).reshape(nb, 128).float()
        off += 2 * nb * 128
        (n,) = struct.unpack_from("<i", data, off)
        off += 4
        tok = list(struct.unpack_from(f"<{n}i", data, off))
        off += 4 * n
        sc = torch.relu(iq @ bk.T).sum(dim=0) / math.sqrt(128)
        sel = R.select_blocks(sc, min(512, nb))
        ref = (sel[:, None] * 4 + torch.arange(4)[None, :]).flatten().tolist() + list(range(nb * 4, pos + 1))
        ties = int((sc == sc[torch.sort(-sc, stable=True).indices[511]]).sum()) if nb > 512 else 0
        ok = ref == tok
        cases += 1
        fails += not ok
        print(f"nb {nb:5d} pos {pos:5d} n_tok {n:5d} blocks tied with the 512th: {ties:4d} -> {'PASS' if ok else 'FAIL'}")
    print(f"select: {cases - fails}/{cases} cases identical")
    return fails == 0


if __name__ == "__main__":
    import memguard  # ARCHITECTURE_LOCK §8.1: RSS < 6 GiB self-limit, peak RSS printed at exit
    memguard.install(6.0, "test_select")
    sys.exit(0 if main(sys.argv[1]) else 1)
