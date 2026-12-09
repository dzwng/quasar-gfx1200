"""Zero-copy, lazy access to the 11 safetensors shards (READ-ONLY mmap).

Every tensor is returned as a torch view into the page cache (no copy). Nothing is dequantised here.
"""
import json
import mmap
import os
import struct
import warnings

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

P = "model.language_model."


class Checkpoint:
    def __init__(self, model_dir: str = MODEL_DIR):
        self.dir = model_dir
        self.tensors = {}  # name -> (file, dtype, shape, abs_offset, nbytes)
        self.maps = {}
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

    def _map(self, f):
        m = self.maps.get(f)
        if m is None:
            fd = os.open(os.path.join(self.dir, f), os.O_RDONLY)
            m = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
            os.close(fd)
            self.maps[f] = m
        return m

    def has(self, name):
        return name in self.tensors

    def info(self, name):
        return self.tensors[name]

    def get(self, name) -> torch.Tensor:
        """Zero-copy view (read-only memory; never write into it)."""
        f, dt, shape, off, nb = self.tensors[name]
        m = self._map(f)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = torch.frombuffer(m, dtype=torch.uint8, count=nb, offset=off)
        if dt != "U8":
            t = t.view(_DT[dt])
        return t.reshape(shape) if len(shape) else t.reshape(())

    def lm(self, name):
        return self.get(P + name)


_CK = None


def ckpt() -> Checkpoint:
    global _CK
    if _CK is None:
        _CK = Checkpoint()
    return _CK
