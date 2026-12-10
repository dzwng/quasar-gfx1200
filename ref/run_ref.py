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
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))

import memguard  # noqa: E402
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


def run_sequence(model, prompt, gen, dump_path, chunk, stop, dump_from=0, score_from=None):
    """Prompt: layer-major Model.prefill (logits/residuals only where needed); generation: chunk-major forward."""
    cache = R.Cache(len(prompt) + max(gen, 0) + 1)
    dw = DumpWriter(dump_path) if dump_path else None
    seq = list(prompt)
    t0 = time.time()
    margins = []
    n = len(prompt)
    dump_pos = [p for p in range(n) if p >= dump_from] if dw else []
    score_pos = list(range(score_from, n - 1)) if score_from is not None else []
    logits, resid = model.prefill(prompt, cache, chunk, logit_pos=set(dump_pos) | set(score_pos) | {n - 1},
                                  capture_pos=dump_pos)
    for p in dump_pos:
        dw.write(p, prompt[p], resid[p], logits[p])
    score = None
    if score_pos:
        lps, hits = [], 0
        for p in score_pos:  # one row at a time (no (n, vocab) matrix in memory)
            row = torch.log_softmax(torch.from_numpy(np.array(logits[p])), dim=-1)
            lps.append(float(row[prompt[p + 1]]))
            hits += int(int(torch.argmax(row)) == prompt[p + 1])
        score = (len(lps), sum(lps) / len(lps), hits / len(lps))
    last = torch.from_numpy(np.array(logits[n - 1]))
    del logits, resid
    log(f"[ref] prefill {n}/{n}  {time.time() - t0:.1f}s  expert loads {model.w.exp_loads}  "
        f"RSS {memguard.rss() / 2**30:.2f} GiB")
    t_prefill = time.time() - t0
    generated = []
    for i in range(gen):
        top2 = torch.topk(last, 2)
        nxt = int(torch.argmax(last))
        margins.append(float(top2.values[0] - top2.values[1]))
        generated.append(nxt)
        seq.append(nxt)
        if (stop and nxt in STOP) or i == gen - 1:
            break
        out = model.forward([nxt], cache, capture=dw is not None)
        lg, res = (out if isinstance(out, tuple) else (out, None))
        if dw is not None:
            dw.write(len(seq) - 1, nxt, res[0].numpy(), lg[0].numpy())
        last = lg[-1]
        if (i + 1) % 16 == 0:
            log(f"[ref] gen {i + 1}/{gen}  {time.time() - t0:.1f}s  RSS {memguard.rss() / 2**30:.2f} GiB")
    t_all = time.time() - t0
    if dw:
        dw.close()
    model.final_cache = cache
    return seq, generated, margins, score, t_prefill, t_all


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
    ap.add_argument("--spill-dir", default="logs/ref_spill", help="disk memmap for the prompt's residual stream")
    ap.add_argument("--mem-limit-gib", type=float, default=6.0, help="hard RSS self-limit (ARCHITECTURE_LOCK §8.1)")
    ap.add_argument("--single-layer", type=int, default=None)
    ap.add_argument("--from-dump")
    ap.add_argument("--json-out")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--replay", help="engine decision file: use its expert ids / block sets (replayed-decision parity)")
    ap.add_argument("--audit-against", help="engine decision file: free-running, audit own decisions against it")
    ap.add_argument("--save-scores", help="pickle every router probability row and active block-score row "
                    "(for ref/noise.py: reference-vs-reference FP32 noise at the audited decision points)")
    ap.add_argument("--audit-out", help="JSON with every engine/reference decision disagreement")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    torch.ones(64, 64) @ torch.ones(64, 64)  # start the thread pool before the address-space limit is set
    memguard.install(a.mem_limit_gib, "run_ref")

    model = R.Model(nibble=a.nibble, act_bf16=a.act_bf16, fp8=a.fp8, norm_topk=not a.no_norm_topk,
                    spill_dir=a.spill_dir)

    if a.replay or a.audit_against:
        from decisions import Decisions

        model.replay = Decisions(a.replay or a.audit_against)
        model.audit_mode = "replay" if a.replay else "free"
        log(f"[ref] decisions: {model.replay.n} positions from {a.replay or a.audit_against}, mode {model.audit_mode}")

    model.save_scores = bool(a.save_scores)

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
    seq, gen, margins, score, tp, ta = run_sequence(model, prompt, a.gen, a.dump, a.chunk, not a.no_stop,
                                                    dump_from=a.dump_from, score_from=a.score_from)
    summary = {"peak_rss_gib": round(memguard.peak() / 2**30, 3), "prompt_len": len(prompt), "nibble": a.nibble, "fp8": a.fp8, "norm_topk": not a.no_norm_topk, "act_bf16": a.act_bf16,
               "prefill_s": round(tp, 2), "total_s": round(ta, 2), "expert_loads": model.w.exp_loads}
    if score is not None:
        nt, mlp, top1 = score
        summary.update({"score_tokens": nt, "mean_logprob": mlp, "ppl": math.exp(-mlp), "top1_acc": top1})
        log(f"[ref] score: {nt} tokens mean logprob {mlp:.4f} ppl {math.exp(-mlp):.3f} top1 {top1:.3f}")
    if gen:
        summary.update({"generated": gen, "margins": [round(m, 4) for m in margins],
                        "text": tokdec(gen)})
        log("[ref] generated ids: " + " ".join(map(str, gen)))
        log("[ref] generated text: " + repr(tokdec(gen)))
    if a.out_tokens:
        tok.write_ids(a.out_tokens, seq)
    log(f"[ref] prefill {tp:.1f}s total {ta:.1f}s expert loads {model.w.exp_loads}")
    if a.save_scores:
        import pickle

        cache = model.final_cache
        with open(a.save_scores, "wb") as f:
            pickle.dump({"router": model.saved_router, "blocks": model.saved_blocks, "iq": model.saved_iq,
                         "bk": {L: cache.bk[L][:cache.nbk[L]].view(torch.int16).numpy().copy() for L in cache.bk}},
                        f, protocol=4)
    if model.audit_mode:
        nt = sum(1 for d in model.audit if d["gap_rel"] >= 1e-3)
        log(f"[ref] audit ({model.audit_mode}): {model.n_router_dec} router + {model.n_block_dec} block-set decisions, "
            f"{len(model.audit)} disagreements, {nt} with relative gap >= 1e-3 (ARCHITECTURE_LOCK 8.1); "
            f"{model.n_skipped} decision points skipped (no engine decision with the same token history)")
        summary.update({"audit_mode": model.audit_mode, "n_router_dec": model.n_router_dec,
                        "n_block_dec": model.n_block_dec, "n_disagree": len(model.audit), "n_nontie": nt,
                        "n_skipped": model.n_skipped})
        if a.audit_out:
            with open(a.audit_out, "w") as f:
                json.dump({"mode": model.audit_mode, "n_router_dec": model.n_router_dec,
                           "n_block_dec": model.n_block_dec, "n_skipped": model.n_skipped,
                           "disagreements": model.audit}, f, indent=1)
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(summary, f, indent=1)


def single_layer(model, L, dump_path, json_out):
    d = Dump(dump_path)
    cache = R.Cache(d.n)
    ids = [d.tok(i) for i in range(d.n)]
    assert [d.pos(i) for i in range(d.n)] == list(range(d.n)), "dump must hold positions 0..n-1"
    cache.tokens = list(ids)
    if L == 0:
        x = model.embed(ids)
    else:
        x = torch.from_numpy(np.stack([d.resid(i)[L - 1] for i in range(d.n)]).copy())
    with torch.inference_mode():
        model._cache = cache
        ref_out = model.layer(L, x, cache, 0)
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
