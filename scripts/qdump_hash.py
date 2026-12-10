#!/usr/bin/env python3
"""Stream a QDMP0001 dump (engine --dump-layers, possibly a FIFO) and write one line per position:
   pos token md5(residuals of all 40 layers, FP32 bytes) md5(logits, FP32 bytes)
Constant memory (one record at a time); not the Python reference (no model weights are touched)."""
import hashlib
import struct
import sys


def main():
    src, out = sys.argv[1], sys.argv[2]
    with open(src, "rb", buffering=1 << 22) as f, open(out, "w") as o:
        hdr = f.read(24)
        if len(hdr) != 24 or hdr[:8] != b"QDMP0001":
            sys.exit("not a QDMP0001 stream")
        layers, width, vocab, _ = struct.unpack("<4i", hdr[8:])
        rb, lb = 4 * layers * width, 4 * vocab
        n = 0
        while True:
            ph = f.read(8)
            if not ph:
                break
            if len(ph) != 8:
                sys.exit("truncated record header")
            pos, tok = struct.unpack("<2i", ph)
            r = f.read(rb)
            lg = f.read(lb)
            if len(r) != rb or len(lg) != lb:
                sys.exit("truncated record")
            o.write(f"{pos} {tok} {hashlib.md5(r).hexdigest()} {hashlib.md5(lg).hexdigest()}\n")
            n += 1
    print(f"[qdump_hash] {n} positions -> {out}")


if __name__ == "__main__":
    main()
