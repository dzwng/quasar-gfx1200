#!/usr/bin/env python3
"""Compare the C++ host pieces with the Python reference, byte for byte.

  python3 ref/test_host.py ple  TOKENS  BIN     (BIN from: build/hosttest ple TOKENS BIN [uring|pread])
  python3 ref/test_host.py pack LAYER EXPERT BIN (BIN from: build/hosttest pack LAYER EXPERT BIN)
"""
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qwen4_ref as R  # noqa: E402
from ckpt import ckpt  # noqa: E402


def test_ple(tokens_path, bin_path):
    ids = [int(t) for t in open(tokens_path).read().split()]
    m = R.Model.__new__(R.Model)  # only the PLE helpers are needed
    m.w = R.Weights()
    ck = m.w.ck
    pe = "layers.1.ple.ple_embedding."
    m.ple_mult = ck.lm(pe + "layer_multipliers").clone()
    m.ple_sizes = ck.lm(pe + "ngram_heads_vocab_sizes").clone()
    m.ple_offs = ck.lm(pe + "ngram_heads_offsets").clone()
    m.ple_scale = ck.lm(pe + "ngram_embedding.weight_scale").clone().float()
    ref_ids = m.ple_ids(ids, len(ids))  # (T, 16), HF _shift_right_ignore_eos + hash
    raw, _ = m.ple_rows(ref_ids)
    rec = 16 * 8 + 16 * 128
    data = open(bin_path, "rb").read()
    assert len(data) == rec * len(ids), (len(data), rec * len(ids))
    bad_ids = bad_rows = 0
    for p in range(len(ids)):
        chunk = data[p * rec:(p + 1) * rec]
        eng_ids = np.frombuffer(chunk[:128], dtype="<i8")
        eng_rows = np.frombuffer(chunk[128:], dtype=np.uint8).reshape(16, 128)
        bad_ids += int((eng_ids != ref_ids[p].numpy()).sum())
        bad_rows += int((eng_rows != raw[p].numpy()).sum())
    ok = bad_ids == 0 and bad_rows == 0
    print(f"PLE {len(ids)} positions: id mismatches {bad_ids}, row byte mismatches {bad_rows} -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def test_pack(L, e, bin_path):
    ck = ckpt()
    rec = open(bin_path, "rb").read()
    assert len(rec) == 1769728, len(rec)
    magic, lay, ex, _ = struct.unpack("<4I", rec[:16])
    b = f"layers.{L}.mlp.experts.{e}."
    ok = magic == 0x31505851 and lay == L and ex == e
    s2 = struct.unpack("<3f", rec[16:28])
    ins = struct.unpack("<3f", rec[28:40])
    off = 256
    for i, p in enumerate(["gate_proj", "up_proj", "down_proj"]):
        ok &= np.float32(s2[i]) == ck.lm(b + p + ".weight_scale_2").float().item()
        ok &= np.float32(ins[i]) == ck.lm(b + p + ".input_scale").float().item()
    for p in ["gate_proj", "up_proj", "down_proj"]:
        t = ck.lm(b + p + ".weight").numpy().tobytes()
        ok &= rec[off:off + len(t)] == t
        off += len(t)
    for p in ["gate_proj", "up_proj", "down_proj"]:
        t = ck.lm(b + p + ".weight_scale").view(torch.uint8).numpy().tobytes()
        ok &= rec[off:off + len(t)] == t
        off += len(t)
    ok &= off == len(rec)
    print(f"pack layer {L} expert {e}: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    import memguard  # ARCHITECTURE_LOCK §8.1: RSS < 6 GiB self-limit, peak RSS printed at exit
    memguard.install(6.0, "test_host")
    if sys.argv[1] == "ple":
        sys.exit(0 if test_ple(sys.argv[2], sys.argv[3]) else 1)
    if sys.argv[1] == "pack":
        sys.exit(0 if test_pack(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]) else 1)
