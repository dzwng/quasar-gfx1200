"""Discrete-decision file written by the engine (`quasar --record-decisions FILE`), ARCHITECTURE_LOCK §7.1.

Little endian.
  header : 8 bytes magic b"QDEC0001", int32 n_positions, int32 n_layers (40), int32 topk (8), int32 n_qsa (10)
  record : int32 pos, int32 token,
           int32 experts[n_layers][topk]   routed expert ids in the router's rank order
                                           (descending probability, ties -> lower expert id),
           then for each of the n_qsa QSA layers (3, 7, ..., 39):
             int32 n   (-1: dense, i.e. <= 512 complete blocks -> every block attended)
             int32 blocks[n]  selected block ids, ascending
"""
import struct

import numpy as np

MAGIC = b"QDEC0001"


class Decisions:
    def __init__(self, path):
        with open(path, "rb") as f:
            data = f.read()
        if data[:8] != MAGIC:
            raise ValueError(f"{path}: bad magic {data[:8]!r}")
        n, self.n_layers, self.topk, self.n_qsa = struct.unpack_from("<4i", data, 8)
        off = 24
        self.experts = {}  # pos -> np.int32 [n_layers][topk]
        self.blocks = {}  # (qsa_index, pos) -> np.int32 [n] (only when selection was active)
        self.tokens = {}
        for _ in range(n):
            pos, tok = struct.unpack_from("<2i", data, off)
            off += 8
            e = np.frombuffer(data, dtype="<i4", count=self.n_layers * self.topk, offset=off)
            off += 4 * self.n_layers * self.topk
            self.experts[pos] = e.reshape(self.n_layers, self.topk).copy()
            self.tokens[pos] = tok
            for qi in range(self.n_qsa):
                (k,) = struct.unpack_from("<i", data, off)
                off += 4
                if k >= 0:
                    self.blocks[(qi, pos)] = np.frombuffer(data, dtype="<i4", count=k, offset=off).copy()
                    off += 4 * k
        if off != len(data):
            raise ValueError(f"{path}: {len(data) - off} trailing bytes")
        self.n = n

    def expert_ids(self, layer, pos):
        return self.experts[pos][layer]

    def block_ids(self, qsa_index, pos):
        return self.blocks.get((qsa_index, pos))
