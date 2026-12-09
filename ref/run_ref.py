#!/usr/bin/env python3
"""CPU reference runner.

Examples
  # greedy continuation of a chat prompt, dump per-layer residuals + logits of every position
  python3 ref/run_ref.py --chat "Explain photosynthesis." --gen 40 --dump logs/ref_p1.qdmp --out-tokens logs/p1.ids
  # teacher-forced scoring (mean log-prob of tokens after position K)
  python3 ref/run_ref.py --tokens logs/para.ids --score-from 0 --nibble hi
  # single-layer mode: feed layer L the input saved in a dump, compare with the dump's layer-L output
  python3 ref/run_ref.py --single-layer 7 --from-dump logs/eng_p1.qdmp
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import qwen4_ref as R  # noqa: E402
from qdump import Dump, DumpWriter  # noqa: E402

STOP = (248046, 248044)


def log(*a):
    print(*a, flush=True)


def tokdec(ids):
    try:
        import tok

        return tok.decode(ids)
    except Exception as ex:  # tokenizer optional for pure-id runs
        return f"<decode failed: {ex}>"


def run_sequence(model, prompt, gen, dump_path, chunk, stop, capture, dump_from=0):
    cache = R.Cache()
    dw = DumpWriter(dump_path) if dump_path else None
    seq = list(prompt)
    t0 = time.time()
    margins = []
    all_logits_lp = []  # (pos, logsoftmax row) kept only for scoring

    def feed(ids, pos0):
        out = model.forward(ids, cache, capture=capture or dw is not None)
        logits, res = (out if isinstance(out, tuple) else (out, None))
        if dw is not None:
            for t in range(len(ids)):
                if pos0 + t < dump_from:
                    continue
                dw.write(pos0 + t, ids[t], res[t].numpy(), logits[t].numpy())
        return logits

    logits = None
    for s in range(0, len(prompt), chunk):
        part = prompt[s:s + chunk]
        logits = feed(part, s)
        all_logits_lp.append(torch.log_softmax(logits, dim=-1))
        log(f"[ref] prefill {s + len(part)}/{len(prompt)}  {time.time() - t0:.1f}s  expert loads {model.w.exp_loads}")
    t_prefill = time.time() - t0
    generated = []
    for i in range(gen):
        last = logits[-1]
        top2 = torch.topk(last, 2)
        nxt = int(torch.argmax(last))
        margins.append(float(top2.values[0] - top2.values[1]))
        generated.append(nxt)
        seq.append(nxt)
        if (stop and nxt in STOP) or i == gen - 1:
            break
        logits = feed([nxt], len(seq) - 1)
    t_all = time.time() - t0
    if dw:
        dw.close()
    return seq, generated, margins, torch.cat(all_logits_lp, dim=0), t_prefill, t_all


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--tokens")
    src.add_argument("--chat")
    src.add_argument("--text")
    ap.add_argument("--effort", default="off")
    ap.add_argument("--gen", type=int, default=0)
    ap.add_argument("--no-stop", action="store_true")
    ap.add_argument("--dump")
    ap.add_argument("--dump-from", type=int, default=0, help="dump only positions >= this")
    ap.add_argument("--out-tokens")
    ap.add_argument("--nibble", default="lo", choices=["lo", "hi"])
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--no-norm-topk", action="store_true", help="sanity check: norm_topk_prob=False")
    ap.add_argument("--fp8", default="fn", choices=["fn", "fnuz"], help="FP8 reading (fnuz = negative control)")
    ap.add_argument("--score-from", type=int, default=None,
                    help="teacher-forced: mean log-prob of tokens [K+1..] of the prompt")
    ap.add_argument("--act-bf16", action="store_true", help="informational: BF16-rounded linear activations")
    ap.add_argument("--no-f32-cache", action="store_true")
    ap.add_argument("--single-layer", type=int, default=None)
    ap.add_argument("--from-dump")
    ap.add_argument("--json-out")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)

    model = R.Model(nibble=a.nibble, cache_f32=not a.no_f32_cache, act_bf16=a.act_bf16, fp8=a.fp8,
                    norm_topk=not a.no_norm_topk)

    if a.single_layer is not None:
        return single_layer(model, a.single_layer, a.from_dump, a.json_out)

    import tok

    if a.tokens:
        prompt = tok.read_ids(a.tokens)
    elif a.chat:
        prompt = tok.chat(a.chat, effort=a.effort)
    elif a.text:
        prompt = tok.encode(a.text)
    else:
        ap.error("need --tokens/--chat/--text")
    log(f"[ref] prompt {len(prompt)} tokens, nibble={a.nibble}, act_bf16={a.act_bf16}")
    seq, gen, margins, lp, tp, ta = run_sequence(model, prompt, a.gen, a.dump, a.chunk, not a.no_stop,
                                                 capture=False, dump_from=a.dump_from)
    summary = {"prompt_len": len(prompt), "nibble": a.nibble, "fp8": a.fp8, "norm_topk": not a.no_norm_topk, "act_bf16": a.act_bf16,
               "prefill_s": round(tp, 2), "total_s": round(ta, 2), "expert_loads": model.w.exp_loads}
    if a.score_from is not None:
        K = a.score_from
        tgt = torch.tensor(prompt[K + 1:])
        rows = lp[K:len(prompt) - 1]
        tok_lp = rows.gather(1, tgt[:, None])[:, 0]
        top1 = (rows.argmax(-1) == tgt).float().mean().item()
        summary.update({"score_tokens": len(tgt), "mean_logprob": tok_lp.mean().item(),
                        "ppl": float(torch.exp(-tok_lp.mean())), "top1_acc": top1})
        log(f"[ref] score: {len(tgt)} tokens mean logprob {tok_lp.mean().item():.4f} "
            f"ppl {float(torch.exp(-tok_lp.mean())):.3f} top1 {top1:.3f}")
    if gen:
        summary.update({"generated": gen, "margins": [round(m, 4) for m in margins],
                        "text": tokdec(gen)})
        log("[ref] generated ids: " + " ".join(map(str, gen)))
        log("[ref] generated text: " + repr(tokdec(gen)))
    if a.out_tokens:
        tok.write_ids(a.out_tokens, seq)
    log(f"[ref] prefill {tp:.1f}s total {ta:.1f}s expert loads {model.w.exp_loads}")
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(summary, f, indent=1)


def single_layer(model, L, dump_path, json_out):
    d = Dump(dump_path)
    cache = R.Cache()
    ids = [d.tok(i) for i in range(d.n)]
    assert [d.pos(i) for i in range(d.n)] == list(range(d.n)), "dump must hold positions 0..n-1"
    cache.tokens = list(ids)
    if L == 0:
        x = model.embed(ids)
    else:
        x = torch.from_numpy(np.stack([d.resid(i)[L - 1] for i in range(d.n)]).copy())
    ref_out = model.layer(L, x, cache)
    eng = torch.from_numpy(np.stack([d.resid(i)[L] for i in range(d.n)]).copy())
    rows = []
    for t in range(d.n):
        a, b = ref_out[t].double(), eng[t].double()
        cos = float((a @ b) / (a.norm() * b.norm()))
        rows.append({"pos": t, "cos": cos, "maxabs": float((a - b).abs().max()),
                     "ref_norm": float(a.norm())})
    worst = min(r["cos"] for r in rows)
    log(f"[single-layer L={L}] positions {d.n}: min cos {worst:.8f}  max|d| "
        f"{max(r['maxabs'] for r in rows):.4e}")
    if json_out:
        with open(json_out, "w") as f:
            json.dump({"layer": L, "rows": rows, "min_cos": worst}, f, indent=1)


if __name__ == "__main__":
    main()
