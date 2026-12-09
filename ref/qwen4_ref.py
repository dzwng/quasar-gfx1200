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
"""
import math
import types
from collections import OrderedDict

import torch
import torch.nn.functional as F

from transformers.models.qwen4_exp import modeling_qwen4_exp as hf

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
    """BF16 weights widened to FP32 on first use (cached; dense part ~8.6 GiB FP32 if all cached)."""

    def __init__(self, cache_f32=True, nibble="lo", expert_cache=384, fp8="fn"):
        self.ck = ckpt()
        # fp8: 'fn' = OCP float8_e4m3fn (bias 7, the checkpoint dtype F8_E4M3); 'fnuz' = the alternative
        # e4m3fnuz reading (bias 8 -> every value halves), kept only as the negative control of the proof.
        self.fp8_mul = 1.0 if fp8 == "fn" else 0.5
        self.cache_f32 = cache_f32
        self.c = {}
        self.nibble = nibble
        self.lut2 = LUT2[nibble]
        self.exp_cache = OrderedDict()
        self.exp_cap = expert_cache
        self.exp_loads = 0

    def f(self, name):
        t = self.c.get(name)
        if t is None:
            t = self.ck.lm(name).float()
            if self.cache_f32:
                self.c[name] = t
        return t

    def raw(self, name):
        return self.ck.lm(name)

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
    def __init__(self):
        self.n = 0
        self.tokens = []
        self.conv = {}  # GDN: (3, 8192) previous conv inputs
        self.S = {}  # GDN: (1, 32, 128, 128) FP32
        self.K = {}  # QSA: (n, 2, 256) BF16-valued FP32
        self.V = {}
        self.rawk = {}  # indexer raw keys (n, 128) BF16-valued
        self.bk = {}  # indexer block keys (nb, 128) BF16-valued
        self.ple_state = torch.zeros(PLE_STATE, WIDTH)
        for L in range(NL):
            if is_qsa(L):
                self.K[L] = torch.zeros(0, NKVH, HD)
                self.V[L] = torch.zeros(0, NKVH, HD)
                self.rawk[L] = torch.zeros(0, IDX_D)
                self.bk[L] = torch.zeros(0, IDX_D)
            else:
                self.conv[L] = torch.zeros(3, 8192)
                self.S[L] = torch.zeros(1, NVH, DK, DV)


def select_blocks(scores, k):
    """Deterministic top-k: higher score first, ties -> lower block index. Returns ascending block ids."""
    order = torch.sort(-scores, stable=True).indices
    return torch.sort(order[:k]).values


class Model:
    def __init__(self, nibble="lo", cache_f32=True, act_bf16=False, fp8="fn", norm_topk=True):
        self.w = Weights(cache_f32=cache_f32, nibble=nibble, fp8=fp8)
        self.norm_topk = norm_topk  # norm_topk_prob: absent from config.json, class default True
        self.act_bf16 = act_bf16  # informational mode: round linear inputs/outputs to BF16 (HF bf16-like)
        ck = self.w.ck
        pe = "layers.1.ple.ple_embedding."
        self.ple_mult = ck.lm(pe + "layer_multipliers").clone()
        self.ple_sizes = ck.lm(pe + "ngram_heads_vocab_sizes").clone()
        self.ple_offs = ck.lm(pe + "ngram_heads_offsets").clone()
        self.ple_scale = ck.lm(pe + "ngram_embedding.weight_scale").clone().float()
        self.stats = {"routed": {}}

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
    def qsa(self, L, h, cache):
        T = h.shape[0]
        p0 = cache.n
        pos = torch.arange(p0, p0 + T)
        cos, sin = rope_cos_sin(pos)
        p = f"layers.{L}.self_attn"
        # --- indexer
        qk = self.lin(h, p + ".indexer.index_qk_proj")  # (T, 640)
        iq = qk[:, : IDX_H * IDX_D].reshape(T, IDX_H, IDX_D)
        iq = rms(iq, self.w.f(p + ".indexer.q_layernorm.weight"))
        iq = apply_rope(iq, cos, sin)
        cache.rawk[L] = torch.cat([cache.rawk[L], bf16r(qk[:, IDX_H * IDX_D:])], dim=0)
        nb_total = (p0 + T) // BLK
        new_bk = []
        for blk in range(cache.bk[L].shape[0], nb_total):
            pooled = bf16r(cache.rawk[L][blk * BLK:(blk + 1) * BLK].mean(dim=0, keepdim=True))
            kn = rms(pooled, self.w.f(p + ".indexer.k_layernorm.weight"))  # (1, 128)
            c, s = rope_cos_sin(torch.tensor([blk * BLK]))
            new_bk.append(bf16r(apply_rope(kn[:, None, :], c, s)[:, 0, :]))
        if new_bk:
            cache.bk[L] = torch.cat([cache.bk[L]] + new_bk, dim=0)
        # --- main attention projections
        qg = self.lin(h, p + ".q_proj").reshape(T, NQH, 2 * HD)
        q, gate = qg[..., :HD], qg[..., HD:].reshape(T, NQH * HD)
        q = rms(q, self.w.f(p + ".q_norm.weight"))
        k = rms(self.lin(h, p + ".k_proj").reshape(T, NKVH, HD), self.w.f(p + ".k_norm.weight"))
        v = self.lin(h, p + ".v_proj").reshape(T, NKVH, HD)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        cache.K[L] = torch.cat([cache.K[L], bf16r(k)], dim=0)
        cache.V[L] = torch.cat([cache.V[L], bf16r(v)], dim=0)
        outs = []
        scale = HD ** -0.5
        for t in range(T):
            pt = p0 + t
            nb = (pt + 1) // BLK
            parts = []
            if nb > 0:
                bk = cache.bk[L][:nb]
                sc = torch.relu(iq[t] @ bk.T).sum(dim=0) / math.sqrt(IDX_D)  # (nb,)
                sel = select_blocks(sc, min(BLOCK_TOPK, nb))
                parts.append((sel[:, None] * BLK + torch.arange(BLK)[None, :]).flatten())
            parts.append(torch.arange(nb * BLK, pt + 1))
            idx = torch.cat(parts)
            Kt, Vt = cache.K[L][idx], cache.V[L][idx]  # (n, 2, 256)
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
    def moe(self, L, h):
        T = h.shape[0]
        p = f"layers.{L}.mlp"
        logits = self.lin(h, p + ".gate")  # (T, 256)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
        order = torch.sort(-probs, dim=-1, stable=True).indices[:, :TOPK]  # ties -> lower expert id
        topv = torch.gather(probs, 1, order)
        if self.norm_topk:
            topv = topv / topv.sum(dim=-1, keepdim=True)  # norm_topk_prob = True
        out = torch.zeros(T, H)
        for e in torch.unique(order).tolist():
            tok, slot = torch.where(order == e)
            gw, uw, dw = self.w.expert(L, e)
            hs = h[tok]
            if self.act_bf16:
                hs = bf16r(hs)
                y = bf16r(bf16r(F.silu(bf16r(hs @ gw.T)) * bf16r(hs @ uw.T)) @ dw.T)
            else:
                y = (F.silu(hs @ gw.T) * (hs @ uw.T)) @ dw.T
            out.index_add_(0, tok, y * topv[tok, slot, None])
            self.stats["routed"][(L, e)] = self.stats["routed"].get((L, e), 0) + len(tok)
        se = p + ".shared_expert"
        sh = self.lin(F.silu(self.lin(h, se + ".gate_proj")) * self.lin(h, se + ".up_proj"), se + ".down_proj")
        sh = torch.sigmoid(self.lin(h, p + ".shared_expert_gate")) * sh
        self.last_route = (order, topv)
        return out + sh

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
                tab = self.w.ck.lm(f"layers.1.ple.ple_embedding.ngram_embedding.shard_{r // PLE_ROWS_PER_SHARD}.weight")
                raw[t, j] = tab[r % PLE_ROWS_PER_SHARD].view(torch.uint8)
        emb = (raw.view(torch.float8_e4m3fn).float() * self.w.fp8_mul) * self.ple_scale
        return raw, emb.reshape(T, 16 * 128)

    def ple(self, x, cache, T):
        p = "layers.1.ple"
        ids = self.ple_ids(cache.tokens, T)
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
    def layer(self, L, x, cache):
        T = x.shape[0]
        if L == PLE_LAYER:
            x = x + self.ple(x, cache, T)
        mixed, inj = self.hc(f"layers.{L}.attn_hyper_connection", x)
        out = self.qsa(L, mixed, cache) if is_qsa(L) else self.gdn(L, mixed, cache)
        x = x + (out.unsqueeze(-2) * inj.unsqueeze(-1)).reshape(T, WIDTH)
        mixed, inj = self.hc(f"layers.{L}.mlp_hyper_connection", x)
        out = self.moe(L, mixed)
        x = x + (out.unsqueeze(-2) * inj.unsqueeze(-1)).reshape(T, WIDTH)
        return x

    def embed(self, ids):
        E = self.w.ck.lm("embed_tokens.weight")
        return E[torch.tensor(ids, dtype=torch.long)].float().repeat(1, HC)

    @torch.no_grad()
    def forward(self, ids, cache, capture=False):
        """Process the chunk `ids` (list of ints) appended to `cache`. Returns logits (T, vocab) [, resid (T,40,8192)]."""
        T = len(ids)
        cache.tokens.extend(int(i) for i in ids)
        x = self.embed(ids)
        res = torch.empty(T, NL, WIDTH) if capture else None
        for L in range(NL):
            x = self.layer(L, x, cache)
            if capture:
                res[:, L] = x
        cache.n += T
        mixed, _ = self.hc("hyper_connection_mixer", x)
        if self.act_bf16:
            mixed = bf16r(mixed)
        logits = mixed @ self._lm_head().T
        return (logits, res) if capture else logits

    def _lm_head(self):
        W = self.w.c.get("__lm_head")
        if W is None:
            W = self.w.ck.get("lm_head.weight").float()
            if self.w.cache_f32:
                self.w.c["__lm_head"] = W
        return W
