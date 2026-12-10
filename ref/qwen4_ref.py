"""Lazy, layer-streaming FP32 CPU reference for dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4.

Mirrors transformers.models.qwen4_exp (modeling_qwen4_exp.py) line by line, reusing its helper
functions where practical (rotate_half, l2norm, torch_recurrent_gated_delta_rule,
Qwen4ExpTextNGramEmbedding._shift_right_ignore_eos). Semantics (= the engine's storage semantics):
  * activations FP32; every BF16 weight used at its exact BF16 value (widened to FP32);
  * routed experts: w = e2m1(nibble) * e4m3(weight_scale) * weight_scale_2, dequantised on demand for
    the experts actually selected (W4A16: input_scale ignored);
  * PLE rows: e4m3(byte) * weight_scale;
  * QSA K (after k_norm + RoPE) and V rounded to BF16 when written to the cache; indexer raw keys and
    block keys rounded to BF16 at the cache boundary (block key = BF16(mean of 4 BF16 raw keys) ->
    k_layernorm -> RoPE at the block's first position -> BF16);
  * GDN recurrent state and conv state FP32.

Bounded host memory (ARCHITECTURE_LOCK §8.1, RSS < 6 GiB): exactly one layer's weights are resident at a time
(Weights.drop() after every layer); routed experts are dequantised one at a time, only for selected experts;
KV / indexer keys are preallocated (BF16 storage of BF16-valued data, exact); prompts are processed
layer-by-layer (Model.prefill) over bounded chunks with the 8192-wide residual stream in a disk memmap, and
lm_head is streamed by vocabulary slices for the requested rows only. Per-(layer, chunk) arithmetic is the
same as the chunk-major forward with the same chunk size, so both orders give identical numbers.
"""
import gc
import math
import os
import types
from collections import OrderedDict

import numpy as np

import torch
import torch.nn.functional as F

from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

import memguard
from ckpt import ckpt

H = 2048
HC = 4
WIDTH = H * HC
NL = 40
VOCAB = 248320
EPS = 1e-6
EOS = 248044
N_EXP = 256
TOPK = 8
# GDN
NKH, NVH, DK, DV = 16, 32, 128, 128
# QSA
NQH, NKVH, HD = 16, 2, 256
ROT = 64
IDX_H, IDX_D, BLK, BLOCK_TOPK = 4, 128, 4, 512
# PLE
PLE_LAYER = 1
PLE_ROWS_PER_SHARD = 1250028
PLE_STATE = 9  # (kernel 4 - 1) * dilation 3

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
_b = torch.arange(256)
LUT2 = {
    # 'lo': low nibble = even (first) element of the pair (ModelOpt packing); 'hi': the opposite
    "lo": torch.stack([E2M1[_b & 15], E2M1[_b >> 4]], dim=-1),
    "hi": torch.stack([E2M1[_b >> 4], E2M1[_b & 15]], dim=-1),
}


def is_qsa(L):
    return (L + 1) % 4 == 0


def bf16r(x):
    return x.to(torch.bfloat16).to(torch.float32)


def rms(x, w, group=None):
    """Qwen4ExpTextRMSNorm (zero-centred weight: scale = 1 + w), optional grouped."""
    shp = x.shape
    if group is not None:
        x = x.reshape(*shp[:-1], -1, group)
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    if group is not None:
        out = out.reshape(shp)
    return out * (1.0 + w)


_INV_FREQ = 1.0 / (10000000 ** (torch.arange(0, ROT, 2, dtype=torch.float) / ROT))


def rope_cos_sin(pos):
    """pos: LongTensor (T,) -> cos, sin (T, 64) FP32 (text: all 3 mrope axes equal)."""
    freqs = pos.float()[:, None] * _INV_FREQ[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):
    """x (T, heads, D); rotate the first 64 dims (rotate_half convention)."""
    c, s = cos[:, None, :], sin[:, None, :]
    xr, xp = x[..., :ROT], x[..., ROT:]
    xr = xr * c + hf.rotate_half(xr) * s
    return torch.cat([xr, xp], dim=-1)


class Weights:
    """BF16 weights widened to FP32 on use. Layer-scoped: drop() releases everything after each layer."""

    def __init__(self, nibble="lo", expert_cache=32, fp8="fn"):
        self.ck = ckpt()
        # fp8: 'fn' = OCP float8_e4m3fn (bias 7, the checkpoint dtype F8_E4M3); 'fnuz' = the alternative
        # e4m3fnuz reading (bias 8 -> every value halves), kept only as the negative control of the proof.
        self.fp8_mul = 1.0 if fp8 == "fn" else 0.5
        self.c = {}
        self.nibble = nibble
        self.lut2 = LUT2[nibble]
        self.exp_cache = OrderedDict()
        self.exp_cap = min(int(expert_cache), 32)
        self.exp_loads = 0

    def f(self, name):
        t = self.c.get(name)
        if t is None:
            t = self.ck.lm(name).float()
            self.c[name] = t
        return t

    def raw(self, name):
        return self.ck.lm(name)

    def drop(self):
        self.c.clear()
        self.exp_cache.clear()
        gc.collect()
        memguard.check()

    def _deq(self, base):
        wq = self.ck.lm(base + ".weight")  # U8 (R, C/2)
        sc = self.ck.lm(base + ".weight_scale")  # F8_E4M3 (R, C/16)
        s2 = self.ck.lm(base + ".weight_scale_2").float()  # F32 scalar
        R = wq.shape[0]
        w = self.lut2[wq.long()].reshape(R, -1, 16)  # e2m1 values, (R, C/16, 16)
        w = w * (sc.float() * self.fp8_mul)[:, :, None]  # e2m1 * e4m3: exact in FP32
        return (w * s2).reshape(R, -1)

    def expert(self, L, e):
        key = (L, e)
        t = self.exp_cache.get(key)
        if t is not None:
            self.exp_cache.move_to_end(key)
            return t
        b = f"layers.{L}.mlp.experts.{e}."
        t = (self._deq(b + "gate_proj"), self._deq(b + "up_proj"), self._deq(b + "down_proj"))
        self.exp_loads += 1
        self.exp_cache[key] = t
        if len(self.exp_cache) > self.exp_cap:
            self.exp_cache.popitem(last=False)
        return t


class Cache:
    """maxlen = largest number of tokens this cache will hold (preallocated; BF16 storage of BF16 values)."""

    def __init__(self, maxlen):
        self.maxlen = maxlen
        self.n = 0
        self.tokens = []
        self.conv = {}  # GDN: (3, 8192) previous conv inputs
        self.S = {}  # GDN: (1, 32, 128, 128) FP32
        self.K = {}  # QSA: (maxlen, 2, 256) BF16
        self.V = {}
        self.rawk = {}  # indexer raw keys (maxlen, 128) BF16
        self.bk = {}  # indexer block keys (maxlen // 4, 128) BF16
        self.nbk = {}  # number of block keys computed
        self.ple_state = torch.zeros(PLE_STATE, WIDTH)
        for L in range(NL):
            if is_qsa(L):
                self.K[L] = torch.zeros(maxlen, NKVH, HD, dtype=torch.bfloat16)
                self.V[L] = torch.zeros(maxlen, NKVH, HD, dtype=torch.bfloat16)
                self.rawk[L] = torch.zeros(maxlen, IDX_D, dtype=torch.bfloat16)
                self.bk[L] = torch.zeros(maxlen // BLK + 1, IDX_D, dtype=torch.bfloat16)
                self.nbk[L] = 0
            else:
                self.conv[L] = torch.zeros(3, 8192)
                self.S[L] = torch.zeros(1, NVH, DK, DV)


def select_blocks(scores, k):
    """Deterministic top-k: higher score first, ties -> lower block index. Returns ascending block ids."""
    order = torch.sort(-scores, stable=True).indices
    return torch.sort(order[:k]).values


class Model:
    def __init__(self, nibble="lo", act_bf16=False, fp8="fn", norm_topk=True, spill_dir="logs/ref_spill"):
        self.w = Weights(nibble=nibble, fp8=fp8)
        self.spill_dir = spill_dir
        self.norm_topk = norm_topk  # norm_topk_prob: absent from config.json, class default True
        self.act_bf16 = act_bf16  # informational mode: round linear inputs/outputs to BF16 (HF bf16-like)
        ck = self.w.ck
        pe = "layers.1.ple.ple_embedding."
        self.ple_mult = ck.lm(pe + "layer_multipliers")
        self.ple_sizes = ck.lm(pe + "ngram_heads_vocab_sizes")
        self.ple_offs = ck.lm(pe + "ngram_heads_offsets")
        self.ple_scale = ck.lm(pe + "ngram_embedding.weight_scale").float()
        self.stats = {"routed": {}}
        # Replayed-decision parity (ARCHITECTURE_LOCK §7.1). replay = ref/decisions.Decisions of the engine;
        # audit_mode 'replay': use the engine's decisions (and audit the reference's own choice against them);
        # 'free': use the reference's own decisions and audit them against the engine's.
        self.replay = None
        self.audit_mode = None
        self.audit = []
        self.n_router_dec = 0
        self.n_block_dec = 0
        self._tok_checked = 0
        self.n_skipped = 0
        self.save_scores = False  # keep every router probability row and active block-score row (noise study)
        self.saved_router = {}  # (layer, pos) -> np.float32[256]
        self.saved_blocks = {}  # (layer, pos) -> np.float32[nb]
        self.saved_iq = {}  # (layer, pos) -> np.float32[4, 128] indexer query (selection-active positions)

    def _dec_ok(self, pos, cache):  # noqa: C901
        """True if the engine's decisions at `pos` apply: the engine processed this position with the same token
        history (free mode stops auditing after the first token divergence; replay mode requires it)."""
        ok = pos in self.replay.tokens and all(
            self.replay.tokens.get(p) == cache.tokens[p] for p in range(self._tok_checked, pos + 1))
        if ok:
            self._tok_checked = pos + 1
        if not ok and self.audit_mode == "replay":
            raise RuntimeError(f"replay: no engine decision for position {pos} with this token history")
        if not ok:
            self.n_skipped += 1
        return ok

    def _audit(self, kind, layer, pos, values, own, eng):
        """Record a disagreement between the reference's own top-k (own) and the engine's (eng).
        gap = (max over ref-only of v) - (min over engine-only of v), in the reference's FP32 values."""
        so, se = set(int(i) for i in own), set(int(i) for i in eng)
        if so == se:
            return
        a, b = sorted(so - se), sorted(se - so)
        va = [float(values[i]) for i in a]
        vb = [float(values[i]) for i in b]
        top = max(va)
        gap = top - min(vb)
        rel = gap / abs(top) if top != 0 else (0.0 if gap == 0 else float("inf"))
        self.audit.append({"kind": kind, "layer": layer, "pos": pos, "ref_only": a, "eng_only": b,
                           "ref_values": va, "eng_values": vb, "gap_abs": gap, "gap_rel": rel})

    # ------------------------------------------------------------------ helpers
    def lin(self, x, name):
        W = self.w.f(name + ".weight")
        if self.act_bf16:
            return bf16r(bf16r(x) @ W.T)
        return x @ W.T

    def hc(self, prefix, x):
        """Qwen4ExpTextGatedResidual. x (T, 8192) -> mixed (T, 2048), inj (T, 4) or None."""
        T = x.shape[0]
        n = rms(x, self.w.f(prefix + ".hc_norm.weight"), H)
        d = F.silu(self.lin(n, prefix + ".input_mix_weight_down") / HC)
        m = torch.sigmoid(self.lin(d, prefix + ".input_mix_weight_up"))
        mixed = (m.view(T, HC, H) * n.view(T, HC, H)).mean(dim=-2)
        if self.w.ck.has("model.language_model." + prefix + ".block_inject_weight.weight"):
            inj = 2 * torch.sigmoid(self.lin(n, prefix + ".block_inject_weight") / HC)
            return mixed, inj
        return mixed, None

    # ------------------------------------------------------------------ GDN
    def gdn(self, L, h, cache):
        T = h.shape[0]
        p = f"layers.{L}.linear_attn"
        qkv = self.lin(h, p + ".in_proj_qkv")  # (T, 8192)
        z = self.lin(h, p + ".in_proj_z")  # (T, 4096)
        b = self.lin(h, p + ".in_proj_b")  # (T, 32)
        a = self.lin(h, p + ".in_proj_a")
        cw = self.w.f(p + ".conv1d.weight").reshape(8192, 4)
        full = torch.cat([cache.conv[L], qkv], dim=0)  # (3 + T, 8192)
        out = torch.stack([(full[t:t + 4] * cw.T).sum(0) for t in range(T)])
        cache.conv[L] = full[-3:].clone()
        qkv = F.silu(out)
        q, k, v = torch.split(qkv, [NKH * DK, NKH * DK, NVH * DV], dim=-1)
        q = q.reshape(1, T, NKH, DK)
        k = k.reshape(1, T, NKH, DK)
        v = v.reshape(1, T, NVH, DV)
        beta = torch.sigmoid(b)
        g = -self.w.f(p + ".A_log").exp() * F.softplus(a + self.w.f(p + ".dt_bias"))
        core, state = hf.torch_recurrent_gated_delta_rule(
            q, k, v, g=g[None], beta=beta[None], initial_state=cache.S[L], output_final_state=True,
            use_qk_l2norm_in_kernel=True)
        cache.S[L] = state
        # Qwen4ExpTextRMSNormGated: weight used directly (NOT zero-centred), sigmoid output gate
        x = core.reshape(-1, DV)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
        x = self.w.f(p + ".norm.weight") * x
        x = x * torch.sigmoid(z.reshape(-1, DV))
        return self.lin(x.reshape(T, NVH * DV), p + ".out_proj")

    # ------------------------------------------------------------------ QSA
    def qsa(self, L, h, cache, p0):
        T = h.shape[0]
        pos = torch.arange(p0, p0 + T)
        cos, sin = rope_cos_sin(pos)
        p = f"layers.{L}.self_attn"
        # --- indexer
        qk = self.lin(h, p + ".indexer.index_qk_proj")  # (T, 640)
        iq = qk[:, : IDX_H * IDX_D].reshape(T, IDX_H, IDX_D)
        iq = rms(iq, self.w.f(p + ".indexer.q_layernorm.weight"))
        iq = apply_rope(iq, cos, sin)
        cache.rawk[L][p0:p0 + T] = qk[:, IDX_H * IDX_D:].to(torch.bfloat16)
        nb_total = (p0 + T) // BLK
        for blk in range(cache.nbk[L], nb_total):
            pooled = bf16r(cache.rawk[L][blk * BLK:(blk + 1) * BLK].float().mean(dim=0, keepdim=True))
            kn = rms(pooled, self.w.f(p + ".indexer.k_layernorm.weight"))  # (1, 128)
            c, s = rope_cos_sin(torch.tensor([blk * BLK]))
            cache.bk[L][blk] = apply_rope(kn[:, None, :], c, s)[0, 0, :].to(torch.bfloat16)
        cache.nbk[L] = max(cache.nbk[L], nb_total)
        # --- main attention projections
        qg = self.lin(h, p + ".q_proj").reshape(T, NQH, 2 * HD)
        q, gate = qg[..., :HD], qg[..., HD:].reshape(T, NQH * HD)
        q = rms(q, self.w.f(p + ".q_norm.weight"))
        k = rms(self.lin(h, p + ".k_proj").reshape(T, NKVH, HD), self.w.f(p + ".k_norm.weight"))
        v = self.lin(h, p + ".v_proj").reshape(T, NKVH, HD)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        cache.K[L][p0:p0 + T] = k.to(torch.bfloat16)
        cache.V[L][p0:p0 + T] = v.to(torch.bfloat16)
        outs = []
        scale = HD ** -0.5
        for t in range(T):
            pt = p0 + t
            nb = (pt + 1) // BLK
            parts = []
            if nb > 0:
                bk = cache.bk[L][:nb].float()
                sc = torch.relu(iq[t] @ bk.T).sum(dim=0) / math.sqrt(IDX_D)  # (nb,)
                sel = select_blocks(sc, min(BLOCK_TOPK, nb))
                if self.save_scores and nb > BLOCK_TOPK:
                    self.saved_blocks[(L, pt)] = sc.numpy().copy()
                    self.saved_iq[(L, pt)] = iq[t].numpy().copy()
                if self.replay is not None and self._dec_ok(pt, cache):
                    eb = self.replay.block_ids((L + 1) // 4 - 1, pt)
                    if (eb is None) != (nb <= BLOCK_TOPK):
                        raise RuntimeError(f"decision file inconsistent at layer {L} pos {pt} (nb {nb})")
                    if eb is not None:
                        self.n_block_dec += 1
                        self._audit("blocks", L, pt, sc, sel.tolist(), eb.tolist())
                        if self.audit_mode == "replay":
                            sel = torch.from_numpy(eb).long()
                parts.append((sel[:, None] * BLK + torch.arange(BLK)[None, :]).flatten())
            parts.append(torch.arange(nb * BLK, pt + 1))
            idx = torch.cat(parts)
            Kt, Vt = cache.K[L][idx].float(), cache.V[L][idx].float()  # (n, 2, 256)
            o = torch.empty(NQH, HD)
            for hh in range(NQH):
                kv = hh // (NQH // NKVH)
                s = (Kt[:, kv, :] @ q[t, hh]) * scale
                pr = torch.softmax(s, dim=0)
                o[hh] = pr @ Vt[:, kv, :]
            outs.append(o.reshape(-1))
        o = torch.stack(outs) * torch.sigmoid(gate)
        return self.lin(o, p + ".o_proj")

    # ------------------------------------------------------------------ MoE
    def route(self, L, h, p0):
        """Router for rows h at positions p0.. -> (order (T,8) rank order, topv (T,8) renormalised)."""
        T = h.shape[0]
        p = f"layers.{L}.mlp"
        logits = self.lin(h, p + ".gate")  # (T, 256)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
        order = torch.sort(-probs, dim=-1, stable=True).indices[:, :TOPK]  # ties -> lower expert id
        if self.save_scores:
            for t in range(T):
                self.saved_router[(L, p0 + t)] = probs[t].numpy().copy()
        if self.replay is not None:
            for t in range(T):
                if not self._dec_ok(p0 + t, self._cache):
                    continue
                eng = torch.from_numpy(self.replay.expert_ids(L, p0 + t)).long()
                self.n_router_dec += 1
                self._audit("router", L, p0 + t, probs[t], order[t].tolist(), eng.tolist())
                if self.audit_mode == "replay":
                    order[t] = eng
        topv = torch.gather(probs, 1, order)
        if self.norm_topk:
            topv = topv / topv.sum(dim=-1, keepdim=True)  # norm_topk_prob = True
        return order, topv

    def experts(self, L, chunks):
        """chunks: list of (h (T,2048), order, topv). Returns routed outputs per chunk. Experts in ascending id,
        each dequantised once for the whole list; per chunk the arithmetic is exactly that of a chunk-major
        forward (same rows per matmul, same ascending-expert accumulation order per row)."""
        outs = [torch.zeros(h.shape[0], H) for h, _, _ in chunks]
        uniq = sorted(set(int(e) for _, order, _ in chunks for e in torch.unique(order).tolist()))
        for e in uniq:
            gw, uw, dw = self.w.expert(L, e)
            for (h, order, topv), out in zip(chunks, outs):
                tok, slot = torch.where(order == e)
                if len(tok) == 0:
                    continue
                hs = h[tok]
                if self.act_bf16:
                    hs = bf16r(hs)
                    y = bf16r(bf16r(F.silu(bf16r(hs @ gw.T)) * bf16r(hs @ uw.T)) @ dw.T)
                else:
                    y = (F.silu(hs @ gw.T) * (hs @ uw.T)) @ dw.T
                out.index_add_(0, tok, y * topv[tok, slot, None])
                self.stats["routed"][(L, e)] = self.stats["routed"].get((L, e), 0) + len(tok)
            del gw, uw, dw
            self.w.exp_cache.pop((L, e), None)
        return outs

    def shared(self, L, h):
        p = f"layers.{L}.mlp"
        se = p + ".shared_expert"
        sh = self.lin(F.silu(self.lin(h, se + ".gate_proj")) * self.lin(h, se + ".up_proj"), se + ".down_proj")
        return torch.sigmoid(self.lin(h, p + ".shared_expert_gate")) * sh

    def moe(self, L, h, p0):
        order, topv = self.route(L, h, p0)
        out = self.experts(L, [(h, order, topv)])[0]
        self.last_route = (order, topv)
        return out + self.shared(L, h)

    # ------------------------------------------------------------------ PLE (layer index 1)
    def ple_ids(self, history, T):
        """n-gram row ids (T, 16) for the last T tokens of `history` (full token history incl. them)."""
        ns = types.SimpleNamespace(eos_token_id=EOS)
        th = torch.tensor([[EOS, EOS] + list(history)], dtype=torch.long)
        sh = [hf.Qwen4ExpTextNGramEmbedding._shift_right_ignore_eos(ns, th, s) for s in range(3)]
        blocks = []
        for ngram in (2, 3):
            st = (ngram - 2) * 8
            mixed = sh[0] * self.ple_mult[0]
            for q in range(1, ngram):
                mixed = torch.bitwise_xor(mixed, sh[q] * self.ple_mult[q])
            ids = torch.remainder(mixed.unsqueeze(-1), self.ple_sizes[st:st + 8].view(1, 1, -1))
            blocks.append(ids + self.ple_offs[st:st + 8].view(1, 1, -1))
        return torch.cat(blocks, dim=-1)[0, -T:]  # (T, 16)

    def ple_rows(self, ids):
        """ids (T, 16) -> raw FP8 bytes (T, 16, 128) uint8 and decoded embedding (T, 2048)."""
        T = ids.shape[0]
        raw = torch.empty(T, 16, 128, dtype=torch.uint8)
        for t in range(T):
            for j in range(16):
                r = int(ids[t, j])
                name = f"layers.1.ple.ple_embedding.ngram_embedding.shard_{r // PLE_ROWS_PER_SHARD}.weight"
                rr = r % PLE_ROWS_PER_SHARD
                raw[t, j] = self.w.ck.lm_rows(name, rr, rr + 1)[0].view(torch.uint8)
        emb = (raw.view(torch.float8_e4m3fn).float() * self.w.fp8_mul) * self.ple_scale
        return raw, emb.reshape(T, 16 * 128)

    def ple(self, x, cache, p0):
        T = x.shape[0]
        p = "layers.1.ple"
        ids = self.ple_ids(cache.tokens[:p0 + T], T)
        _, emb = self.ple_rows(ids)
        key = rms(self.lin(emb, p + ".key_proj"), self.w.f(p + ".norm_key.weight"), H).reshape(T, HC, H)
        value = self.lin(emb, p + ".value_proj")
        query = rms(x, self.w.f(p + ".norm_query.weight"), H).reshape(T, HC, H)
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = torch.sigmoid(gate) * value.unsqueeze(-2)  # (T, 4, 2048)
        gvn = rms(gv.reshape(T, WIDTH), self.w.f(p + ".norm_conv.weight"), H)
        gv = gv.reshape(T, WIDTH)
        cw = self.w.f(p + ".conv1d.weight").reshape(WIDTH, 4)
        full = torch.cat([cache.ple_state, gvn], dim=0)  # (9 + T, 8192)
        conv = torch.stack([sum(cw[:, kk] * full[t + 3 * kk] for kk in range(4)) for t in range(T)])
        cache.ple_state = full[-PLE_STATE:].clone()
        return gv + F.silu(conv)

    # ------------------------------------------------------------------ layers / model
    def attn_half(self, L, x, cache, p0):
        T = x.shape[0]
        if L == PLE_LAYER:
            x = x + self.ple(x, cache, p0)
        mixed, inj = self.hc(f"layers.{L}.attn_hyper_connection", x)
        out = self.qsa(L, mixed, cache, p0) if is_qsa(L) else self.gdn(L, mixed, cache)
        return x + (out.unsqueeze(-2) * inj.unsqueeze(-1)).reshape(T, WIDTH)

    def layer(self, L, x, cache, p0=0):
        T = x.shape[0]
        x = self.attn_half(L, x, cache, p0)
        mixed, inj = self.hc(f"layers.{L}.mlp_hyper_connection", x)
        out = self.moe(L, mixed, p0)
        return x + (out.unsqueeze(-2) * inj.unsqueeze(-1)).reshape(T, WIDTH)

    def embed(self, ids):
        rows = [self.w.ck.lm_rows("embed_tokens.weight", int(i), int(i) + 1) for i in ids]
        return torch.cat(rows).float().repeat(1, HC)

    def final_mixed(self, x):
        mixed, _ = self.hc("hyper_connection_mixer", x)
        if self.act_bf16:
            mixed = bf16r(mixed)
        return mixed

    def lm_head(self, mixed, out=None, slice_rows=16384):
        """logits (n, vocab) = mixed @ lm_head^T, lm_head streamed in vocabulary slices (FP32 per slice)."""
        n = mixed.shape[0]
        if out is None:
            out = np.empty((n, VOCAB), dtype=np.float32)
        for v0 in range(0, VOCAB, slice_rows):
            v1 = min(VOCAB, v0 + slice_rows)
            W = self.w.ck.rows("lm_head.weight", v0, v1).float()
            out[:, v0:v1] = (mixed @ W.T).numpy()
            del W
        return out

    def forward(self, ids, cache, capture=False):
        """Chunk-major (decode): process `ids` appended to `cache`, one layer's weights at a time.
        Returns logits (T, vocab) torch [, resid (T, 40, 8192)]."""
        with torch.inference_mode():
            T = len(ids)
            p0 = cache.n
            self._cache = cache
            cache.tokens.extend(int(i) for i in ids)
            x = self.embed(ids)
            res = torch.empty(T, NL, WIDTH) if capture else None
            for L in range(NL):
                x = self.layer(L, x, cache, p0)
                self.w.drop()
                if capture:
                    res[:, L] = x
            cache.n += T
            logits = torch.from_numpy(self.lm_head(self.final_mixed(x)))
            self.w.drop()
            return (logits, res) if capture else logits

    def prefill(self, ids, cache, chunk, logit_pos=(), capture_pos=()):
        """Layer-major prompt processing (ARCHITECTURE_LOCK §8.1): for each layer, every chunk of `chunk` tokens
        in order (attention/GDN/PLE are sequential), then the MoE of every chunk with each selected expert
        dequantised once. Residual stream in a disk memmap; residuals captured only at capture_pos and logits
        computed only at logit_pos (absolute positions). Returns (logits {pos: np row}, resid {pos: (40,8192)})
        as np.memmap-backed arrays."""
        with torch.inference_mode():
            T = len(ids)
            p0 = cache.n
            self._cache = cache
            cache.tokens.extend(int(i) for i in ids)
            os.makedirs(self.spill_dir, exist_ok=True)
            tag = f"{os.getpid()}_{p0}"
            xpath = os.path.join(self.spill_dir, f"x_{tag}.f32")
            X = np.memmap(xpath, dtype=np.float32, mode="w+", shape=(T, WIDTH))
            spans = [(s, min(T, s + chunk)) for s in range(0, T, chunk)]
            for s, e in spans:
                X[s:e] = self.embed(ids[s:e]).numpy()
            cap = sorted(p for p in set(capture_pos) if p0 <= p < p0 + T)
            cidx = {p: i for i, p in enumerate(cap)}
            R = None
            if cap:
                rpath = os.path.join(self.spill_dir, f"r_{tag}.f32")
                R = np.memmap(rpath, dtype=np.float32, mode="w+", shape=(len(cap), NL, WIDTH))
            for L in range(NL):
                xs, ms = [], []
                for s, e in spans:
                    x = self.attn_half(L, torch.from_numpy(np.array(X[s:e])), cache, p0 + s)
                    mixed, inj = self.hc(f"layers.{L}.mlp_hyper_connection", x)
                    order, topv = self.route(L, mixed, p0 + s)
                    X[s:e] = x.numpy()
                    ms.append((mixed, order, topv, inj))
                    memguard.check()
                outs = self.experts(L, [(m, o, t) for m, o, t, _ in ms])
                for (s, e), (mixed, _, _, inj), out in zip(spans, ms, outs):
                    out = out + self.shared(L, mixed)
                    x = torch.from_numpy(np.array(X[s:e])) + (out.unsqueeze(-2) * inj.unsqueeze(-1)).reshape(-1, WIDTH)
                    X[s:e] = x.numpy()
                    for t in range(s, e):
                        if p0 + t in cidx:
                            R[cidx[p0 + t], L] = x[t - s].numpy()
                del ms, outs
                self.w.drop()
            cache.n += T
            lp = sorted(p for p in set(logit_pos) if p0 <= p < p0 + T)
            logits = {}
            if lp:
                rows = torch.from_numpy(np.stack([np.array(X[p - p0]) for p in lp]))
                mixed = torch.cat([self.final_mixed(rows[i:i + 64]) for i in range(0, len(lp), 64)])
                self.w.drop()
                lpath = os.path.join(self.spill_dir, f"l_{tag}.f32")
                Lm = np.memmap(lpath, dtype=np.float32, mode="w+", shape=(len(lp), VOCAB))
                self.lm_head(mixed, out=Lm)
                logits = {p: Lm[i] for i, p in enumerate(lp)}
                os.unlink(lpath)  # data stays valid while mapped
            resid = {p: R[cidx[p]] for p in cap} if cap else {}
            if cap:
                os.unlink(rpath)
            del X
            os.unlink(xpath)
            return logits, resid
