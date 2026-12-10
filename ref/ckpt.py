"""Lazy, bounded-memory access to the 11 safetensors shards (READ-ONLY).

No mmap (ARCHITECTURE_LOCK §8.1): every access reads exactly the requested bytes with os.pread into a fresh
buffer owned by the returned tensor, so memory is released as soon as the caller drops the tensor and the
process RSS only ever holds what the reference is currently using. Large row-major tensors (embedding,
lm_head, PLE shards) are read by row ranges with rows(). Nothing is dequantised here.
"""
import json
import os
import struct

import torch

MODEL_DIR = os.environ.get("MODEL", "/home/zwng/Documents/Models/qwen4-35b-a3b/uncens--dealignai--nvfp4")

_DT = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F16": torch.float16,
    "I64": torch.int64,
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
}
_SZ = {"BF16": 2, "F32": 4, "F16": 2, "I64": 8, "U8": 1, "F8_E4M3": 1}

P = "model.language_model."


class Checkpoint:
    def __init__(self, model_dir: str = MODEL_DIR):
        self.dir = model_dir
        self.tensors = {}  # name -> (file, dtype, shape, abs_offset, nbytes)
        self.fds = {}
        files = sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors") and f.startswith("model-"))
        for f in files:
            path = os.path.join(model_dir, f)
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            hdr.pop("__metadata__", None)
            base = 8 + n
            for k, v in hdr.items():
                b, e = v["data_offsets"]
                self.tensors[k] = (f, v["dtype"], tuple(v["shape"]), base + b, e - b)

    def _fd(self, f):
        fd = self.fds.get(f)
        if fd is None:
            fd = os.open(os.path.join(self.dir, f), os.O_RDONLY)
            self.fds[f] = fd
        return fd

    def _read(self, f, off, nb):
        buf = bytearray(nb)
        mv = memoryview(buf)
        fd, got = self._fd(f), 0
        while got < nb:
            r = os.preadv(fd, [mv[got:]], off + got)
            if r <= 0:
                raise IOError(f"short read from {f} at {off + got}")
            got += r
        return buf

    def has(self, name):
        return name in self.tensors

    def info(self, name):
        return self.tensors[name]

    def get(self, name) -> torch.Tensor:
        """Owned copy of the whole tensor."""
        f, dt, shape, off, nb = self.tensors[name]
        t = torch.frombuffer(self._read(f, off, nb), dtype=torch.uint8) if nb else torch.empty(0, dtype=torch.uint8)
        if dt != "U8":
            t = t.view(_DT[dt])
        return t.reshape(shape) if len(shape) else t.reshape(())

    def rows(self, name, r0, r1) -> torch.Tensor:
        """Owned copy of rows [r0, r1) of a tensor (first dimension)."""
        f, dt, shape, off, nb = self.tensors[name]
        rb = nb // shape[0]
        t = torch.frombuffer(self._read(f, off + r0 * rb, (r1 - r0) * rb), dtype=torch.uint8)
        if dt != "U8":
            t = t.view(_DT[dt])
        return t.reshape((r1 - r0,) + shape[1:])

    def lm(self, name):
        return self.get(P + name)

    def lm_rows(self, name, r0, r1):
        return self.rows(P + name, r0, r1)


_CK = None


def ckpt() -> Checkpoint:
    global _CK
    if _CK is None:
        _CK = Checkpoint()
    return _CK
