"""Dump format shared by the C++ engine (`--dump-layers`) and the Python reference (`--dump`).

File = header + N records, little endian.
  header : 8 bytes magic b"QDMP0001", int32 n_layers, int32 width, int32 vocab, int32 reserved
  record : int32 pos, int32 token_id (the input token at `pos`),
           float32[n_layers][width]  residual stream (4 x 2048) after every decoder layer,
           float32[vocab]            logits predicting position pos+1
"""
import struct

import numpy as np

MAGIC = b"QDMP0001"
HDR = 24


class DumpWriter:
    def __init__(self, path, n_layers=40, width=8192, vocab=248320):
        self.f = open(path, "wb")
        self.n_layers, self.width, self.vocab = n_layers, width, vocab
        self.f.write(MAGIC + struct.pack("<4i", n_layers, width, vocab, 0))

    def write(self, pos, token, resid, logits):
        resid = np.ascontiguousarray(resid, dtype=np.float32)
        logits = np.ascontiguousarray(logits, dtype=np.float32)
        assert resid.shape == (self.n_layers, self.width), resid.shape
        assert logits.shape == (self.vocab,), logits.shape
        self.f.write(struct.pack("<2i", int(pos), int(token)))
        self.f.write(resid.tobytes())
        self.f.write(logits.tobytes())

    def close(self):
        self.f.close()


class Dump:
    def __init__(self, path):
        with open(path, "rb") as f:
            h = f.read(HDR)
        if h[:8] != MAGIC:
            raise ValueError(f"{path}: bad magic {h[:8]!r}")
        self.n_layers, self.width, self.vocab, _ = struct.unpack("<4i", h[8:])
        rec_floats = self.n_layers * self.width + self.vocab
        dt = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("data", "<f4", (rec_floats,))])
        self.rec = np.memmap(path, dtype=dt, mode="r", offset=HDR)
        self.n = len(self.rec)

    def pos(self, i):
        return int(self.rec[i]["pos"])

    def tok(self, i):
        return int(self.rec[i]["tok"])

    def resid(self, i):
        # np.array(...) copies into a plain ndarray: reductions on np.memmap views misbehave (0-d memmap results)
        return np.array(self.rec[i]["data"][: self.n_layers * self.width], dtype=np.float32).reshape(
            self.n_layers, self.width)

    def logits(self, i):
        return np.array(self.rec[i]["data"][self.n_layers * self.width:], dtype=np.float32)

    def index_by_pos(self):
        return {self.pos(i): i for i in range(self.n)}
