#!/usr/bin/env python3
"""vision_sidecar.py -- Phase 5 zero-VRAM CPU vision sidecar (off by default; the engine never starts it).

    vision_sidecar.py IMAGE "user text" OUTDIR [--max-pixels N] [--system S] [--validate] [--threads N]

Runs strictly before the engine (never concurrently; ref/memguard.py caps RSS at 6 GiB):
  1. image -> pixel patches + grid (T, H, W) with the checkpoint's own image processor settings
     (preprocessor_config.json: Qwen2VLImageProcessorFast, patch 16, temporal 2, merge 2, mean/std 0.5);
  2. the chat prompt (compat template, reasoning off): <|vision_start|><|image_pad|><|vision_end|> + text, the
     single pad expanded to N = T*H*W/4 pads in token space (as processing_qwen4.Qwen4VLProcessor.__call__);
  3. the vision tower model.visual.* (27 ViT blocks + patch merger), exact BF16 checkpoint weights upcast to FP32,
     all arithmetic FP32, implemented here independently of transformers (transformers is used only for the
     image preprocessing and the vision index helpers: position ids and the bilinear position-table taps);
  4. multimodal RoPE positions exactly as Qwen4ExpModel.get_rope_index: text tokens advance by 1 on all three
     axes, the image's merged tokens get (start, start + row, start + col), and the next text starts at
     start + max(H, W) / 2; generated tokens continue at index + delta.

Outputs in OUTDIR: prompt.ids (expanded), mm.bin for `quasar --mm` ("QMM1", int32 n_tok, n_rows, delta,
int32 map[n_tok] (row or -1), int32 pos3[n_tok][3], float32 rows[n_rows][2048]), image_embeds.npy.
--validate: also runs transformers' Qwen4ExpVisionModel on the same weights (FP32, then BF16) and prints the
cosine / max-abs differences of the merged embeddings."""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
import memguard  # noqa: E402
import tok  # noqa: E402

IMAGE_PAD, VISION_START, VISION_END = 248056, 248053, 248054


def load_visual(model_dir):
    """model.visual.* through ref/ckpt.py (os.pread of exactly the tensor bytes, no mmap: lock 8.1)."""
    import torch
    from ckpt import Checkpoint

    ck = Checkpoint(model_dir)
    ix = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    sd = {}
    for k in sorted(k for k in ix if k.startswith("model.visual.")):
        t = ck.get(k)
        if t.dtype != torch.bfloat16:
            raise SystemExit(f"{k}: expected BF16, got {t.dtype}")
        sd[k[len("model.visual."):]] = t.float()  # exact: every BF16 value is an FP32 value
    return sd


class Tower:
    """The vision tower, FP32, written from the reference's math (modeling_qwen4_exp.Qwen4ExpVision*)."""

    def __init__(self, sd, cfg, rope_theta):
        self.sd, self.cfg, self.theta = sd, cfg, rope_theta
        self.d, self.nh = cfg["hidden_size"], cfg["num_heads"]
        self.hd = self.d // self.nh
        self.merge = cfg["spatial_merge_size"]
        self.side = int(cfg["num_position_embeddings"] ** 0.5)

    def __call__(self, pixel_values, grid_thw):
        import torch
        import torch.nn.functional as F
        from transformers.vision_utils import (get_vision_interpolation_indices_and_weights,
                                               get_vision_position_ids)

        sd, d, nh, hd = self.sd, self.d, self.nh, self.hd
        x = pixel_values.float().reshape(pixel_values.shape[0], -1)
        # patch embedding: Conv3d with kernel == stride == (2, 16, 16) is one linear map per patch
        w = sd["patch_embed.proj.weight"].reshape(d, -1)
        x = x @ w.t() + sd["patch_embed.proj.bias"]
        # learned position table resampled (bilinear, align_corners) to the grid, in merge-block patch order
        idx, wt = get_vision_interpolation_indices_and_weights(grid_thw, num_grid_per_side=self.side, mode="bilinear",
                                                               align_corners=True, spatial_merge_size=self.merge)
        pe = (sd["pos_embed.weight"][idx] * wt[:, :, None].float()).sum(1)
        x = x + pe
        # axial 2-D RoPE over the whole head dim: [freq_h | freq_w] x 2
        pos = get_vision_position_ids(grid_thw, self.merge)  # (N, 2): h, w
        sp = hd // 2
        inv = 1.0 / (self.theta ** (torch.arange(0, sp, 2, dtype=torch.float) / sp))
        fr = pos[..., None].float() * inv  # (N, 2, sp/2)
        ang = torch.cat([fr[:, 0], fr[:, 1]], dim=-1)
        ang = torch.cat([ang, ang], dim=-1)  # (N, hd)
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]

        def rot_half(t):
            h = t.shape[-1] // 2
            return torch.cat([-t[..., h:], t[..., :h]], dim=-1)

        N = x.shape[0]
        for i in range(self.cfg["depth"]):
            p = f"blocks.{i}."
            h = F.layer_norm(x, (d,), sd[p + "norm1.weight"], sd[p + "norm1.bias"], eps=1e-6)
            qkv = (h @ sd[p + "attn.qkv.weight"].t() + sd[p + "attn.qkv.bias"]).reshape(N, 3, nh, hd)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # (N, nh, hd)
            q = q * cos + rot_half(q) * sin
            k = k * cos + rot_half(k) * sin
            # one image = one attention segment, non-causal, scale hd^-0.5, softmax in FP32
            s = torch.einsum("qhd,khd->hqk", q, k) * (hd ** -0.5)
            a = torch.softmax(s, dim=-1)
            o = torch.einsum("hqk,khd->qhd", a, v).reshape(N, d)
            x = x + (o @ sd[p + "attn.proj.weight"].t() + sd[p + "attn.proj.bias"])
            h = F.layer_norm(x, (d,), sd[p + "norm2.weight"], sd[p + "norm2.bias"], eps=1e-6)
            h = h @ sd[p + "mlp.linear_fc1.weight"].t() + sd[p + "mlp.linear_fc1.bias"]
            h = F.gelu(h, approximate="tanh")
            x = x + (h @ sd[p + "mlp.linear_fc2.weight"].t() + sd[p + "mlp.linear_fc2.bias"])
            memguard.check()
        # patch merger: LayerNorm(1152) -> 4 consecutive patches (a 2x2 block) -> fc1 -> GELU (erf) -> fc2
        x = F.layer_norm(x, (d,), sd["merger.norm.weight"], sd["merger.norm.bias"], eps=1e-6)
        x = x.reshape(-1, d * self.merge ** 2)
        x = F.gelu(x @ sd["merger.linear_fc1.weight"].t() + sd["merger.linear_fc1.bias"])
        return x @ sd["merger.linear_fc2.weight"].t() + sd["merger.linear_fc2.bias"]


def mrope_positions(ids, grid_thw, merge):
    """Qwen4ExpModel.get_rope_index for one sequence with images: (n, 3) positions and the decode delta."""
    pos = []
    cur = 0
    grids = iter(grid_thw.tolist())
    i = 0
    n = len(ids)
    while i < n:
        if ids[i] != IMAGE_PAD:
            pos.append((cur, cur, cur))
            cur += 1
            i += 1
            continue
        t, h, w = next(grids)
        gt, gh, gw = t, h // merge, w // merge
        cnt = gt * gh * gw
        for tt in range(gt):
            for r in range(gh):
                for c in range(gw):
                    pos.append((cur + tt, cur + r, cur + c))
        assert all(x == IMAGE_PAD for x in ids[i:i + cnt]), "image pad run shorter than its grid"
        i += cnt
        cur += max(h, w) // merge
    mx = max(max(p) for p in pos)
    return pos, mx + 1 - n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("text")
    ap.add_argument("out")
    ap.add_argument("--max-pixels", type=int, default=448 * 448)
    ap.add_argument("--system", default=None)
    ap.add_argument("--effort", default="off")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ids", default=None, help="Phase 6 server: prompt ids (the model's own encoder, one "
                    "<|vision_start|><|image_pad|><|vision_end|>) instead of rendering `text` with the compat template")
    a = ap.parse_args()
    import numpy as np
    import torch
    import torch.nn.functional  # noqa: F401
    from PIL import Image
    from transformers import Qwen2VLImageProcessorFast
    from transformers import vision_utils  # noqa: F401
    from transformers.models.qwen4_exp import modeling_qwen4_exp  # noqa: F401

    torch.set_num_threads(a.threads)
    tok.tokenizer()
    # the RSS guard after the library imports: RLIMIT_AS is set from the current address-space size
    memguard.install(6.0, "vision_sidecar")
    os.makedirs(a.out, exist_ok=True)
    model = tok.MODEL
    cfg = json.load(open(os.path.join(model, "config.json")))["vision_config"]
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig

    vcfg = Qwen4ExpVisionConfig(**{k: v for k, v in cfg.items() if k != "model_type"})
    theta = vcfg.rope_parameters["rope_theta"]
    # ---- 1. image processor (the checkpoint's settings; the pixel budget capped for a CPU tower)
    pc = json.load(open(os.path.join(model, "preprocessor_config.json")))
    proc = Qwen2VLImageProcessorFast(size={"shortest_edge": pc["size"]["shortest_edge"], "longest_edge": a.max_pixels},
                                     patch_size=pc["patch_size"], temporal_patch_size=pc["temporal_patch_size"],
                                     merge_size=pc["merge_size"], image_mean=pc["image_mean"], image_std=pc["image_std"])
    img = Image.open(a.image).convert("RGB")
    feats = proc(images=[img], return_tensors="pt")
    pv, grid = feats["pixel_values"], feats["image_grid_thw"]
    n_img = int(grid.prod()) // cfg["spatial_merge_size"] ** 2
    print(f"[sidecar] image {a.image} {img.size} -> grid {grid.tolist()[0]} = {pv.shape[0]} patches -> {n_img} tokens")
    # ---- 2. prompt ids, one pad per image expanded in token space
    if a.ids:
        ids1 = [int(x) for x in open(a.ids).read().split()]
    else:
        msgs = []
        if a.system:
            msgs.append({"role": "system", "content": a.system})
        msgs.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": a.text}]})
        text = tok.tokenizer().apply_chat_template(msgs, add_generation_prompt=True, tokenize=False,
                                                   reasoning_effort=a.effort)
        ids1 = tok.encode(text)
    if ids1.count(IMAGE_PAD) != 1:
        raise SystemExit(f"expected one image pad in the rendered prompt, got {ids1.count(IMAGE_PAD)}")
    j = ids1.index(IMAGE_PAD)
    assert ids1[j - 1] == VISION_START and ids1[j + 1] == VISION_END
    ids = ids1[:j] + [IMAGE_PAD] * n_img + ids1[j + 1:]
    # ---- 3. vision tower (FP32)
    t0 = time.time()
    sd = load_visual(model)
    print(f"[sidecar] model.visual.*: {len(sd)} tensors, {sum(v.numel() for v in sd.values()) / 1e6:.1f} M params "
          f"(BF16 -> FP32), load {time.time() - t0:.1f} s, RSS {memguard.rss() / 2**30:.2f} GiB")
    t0 = time.time()
    with torch.no_grad():
        emb = Tower(sd, cfg, theta)(pv, grid)
    print(f"[sidecar] tower FP32: {tuple(emb.shape)} in {time.time() - t0:.1f} s ({a.threads} threads), "
          f"RSS {memguard.rss() / 2**30:.2f} GiB")
    assert emb.shape == (n_img, cfg["out_hidden_size"])
    # ---- 4. multimodal RoPE positions
    pos, delta = mrope_positions(ids, grid, cfg["spatial_merge_size"])
    mp = np.full(len(ids), -1, dtype=np.int32)
    r = 0
    for i, t in enumerate(ids):
        if t == IMAGE_PAD:
            mp[i] = r
            r += 1
    with open(os.path.join(a.out, "prompt.ids"), "w") as f:
        f.write(" ".join(map(str, ids)) + "\n")
    with open(os.path.join(a.out, "mm.bin"), "wb") as f:
        f.write(b"QMM1")
        f.write(np.array([len(ids), n_img, delta], dtype=np.int32).tobytes())
        f.write(mp.tobytes())
        f.write(np.array(pos, dtype=np.int32).reshape(-1).tobytes())
        f.write(emb.numpy().astype(np.float32).tobytes())
    np.save(os.path.join(a.out, "image_embeds.npy"), emb.numpy())
    print(f"[sidecar] prompt {len(ids)} tokens ({n_img} image pads at {j}..{j + n_img - 1}), rope delta {delta} "
          f"-> {a.out}/prompt.ids, mm.bin")
    # ---- validation against transformers' own vision model (same weights)
    if a.validate:
        from transformers.models.qwen4_exp import modeling_qwen4_exp as mq

        vcfg._attn_implementation = "eager"
        with torch.device("meta"):
            ref = mq.Qwen4ExpVisionModel(vcfg)
        ref.load_state_dict(sd, assign=True, strict=True)
        ref.rotary_pos_emb = mq.Qwen4ExpVisionRotaryEmbedding(vcfg)
        ref.eval()
        res = {}
        for dt in (torch.float32, torch.bfloat16):
            t0 = time.time()
            if dt == torch.bfloat16:
                ref = ref.to(torch.bfloat16)
            with torch.no_grad():
                out = ref(pv.to(dt), grid_thw=grid).pooler_output.float()
            c = torch.nn.functional.cosine_similarity(out.double(), emb.double(), dim=-1)
            o64, e64 = out.double().flatten(), emb.double().flatten()
            g = float((o64 @ e64) / (o64.norm() * e64.norm()))
            res[str(dt)] = dict(min_row_cos=float(c.min()), mean_row_cos=float(c.mean()), global_cos=g,
                                max_abs=float((out - emb).abs().max()), ref_max_abs=float(out.abs().max()))
            print(f"[validate] transformers Qwen4ExpVisionModel {dt}: per-token cos min {float(c.min()):.8f} mean "
                  f"{float(c.mean()):.8f}, global cos {g:.8f}, max |diff| {res[str(dt)]['max_abs']:.3e} "
                  f"(max |ref| {res[str(dt)]['ref_max_abs']:.2f}), {time.time() - t0:.1f} s")
            memguard.check()
        json.dump(res, open(os.path.join(a.out, "validate.json"), "w"), indent=1)
        ok = res["torch.float32"]["min_row_cos"] > 0.9999
        print(f"[validate] sidecar vs transformers FP32 per-token cos > 0.9999: {'PASS' if ok else 'FAIL'}")
    print(f"[memguard] vision_sidecar peak RSS {memguard.peak() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
