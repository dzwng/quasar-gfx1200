#!/usr/bin/env python3
"""Phase 6 gate: `quasar --serve` (exact prefix reuse, checkpoints, cancel, reset, prefix bank, per-request spec
modes and samplers) == fresh CLI runs, on the generated tokens AND the full final engine state (GDN/conv/PLE states,
every KV unit, indexer keys, frontier, history), byte for byte.

    python3 scripts/serve_gate.py [--bin build/quasar] [--dir logs/p6/serve_gate] [--gen 64]

Order (never two engines at once): serve session 1 (--spec dflash2), the CPU vision sidecar (one image prompt; no
engine running), serve session 2 (--spec mtp --prefix-bank; ends with an image request and the text request after
it, which must restore from the bank), then one CLI run per case (--spec off, fresh process, the same prompt +
sampler, --mm for the image case), then the comparison.
Summary: DIR/summary.log
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


class Serve:
    """Synchronous driver of one `quasar --serve` process (through scripts/safe_run.sh)."""

    def __init__(self, args: list[str], log: Path, timeout: int = 3600):
        env = dict(os.environ, SAFE_TIMEOUT=str(timeout), HIP_VISIBLE_DEVICES="0")
        self.err = open(log, "w")
        self.p = subprocess.Popen([str(ROOT / "scripts/safe_run.sh"), *args, "--serve"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1, env=env, cwd=ROOT)
        self.ready = json.loads(self.wait_kind("READY")[6:])

    def line(self) -> str:
        ln = self.p.stdout.readline()
        if not ln:
            raise RuntimeError("engine exited")
        return ln.rstrip("\n")

    def wait_kind(self, kind: str) -> str:
        while True:
            ln = self.line()
            if ln.startswith(kind):
                return ln

    def send(self, s: str) -> None:
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def gen(self, rid: int, ids: list[int], *, max_tokens: int, temp=0.0, seed=0, top_k=20, top_p=0.95, spec="default",
            snap=(), reuse=True, stop=(), cancel_after=None, mm=None) -> dict:
        f = [f"GEN {rid}", f"max={max_tokens}", f"temp={temp}", f"top_p={top_p}", f"top_k={top_k}", f"seed={seed}",
             f"spec={spec}", "stop=" + ",".join(map(str, stop)), "reuse=" + ("1" if reuse else "0")]
        if snap:
            f.append("snap=" + ",".join(map(str, snap)))
        if mm:
            f.append(f"mm={mm}")
        f.append("ids=" + ",".join(map(str, ids)))
        t0 = time.time()
        self.send(" ".join(f))
        out, pre, end, ttft = [], None, None, None
        sent_cancel = False
        while True:
            ln = self.line()
            k = ln.split(" ", 2)
            if k[0] == "PRE" and k[1] == str(rid):
                pre = json.loads(k[2])
            elif k[0] == "TOK" and k[1] == str(rid):
                if ttft is None:
                    ttft = time.time() - t0
                out += [int(x) for x in ln.split()[2:]]
                if cancel_after is not None and len(out) >= cancel_after and not sent_cancel:
                    self.send(f"CANCEL {rid}")
                    sent_cancel = True
            elif k[0] == "END" and k[1] == str(rid):
                end = json.loads(k[2])
                break
            elif k[0] == "ERR":
                raise RuntimeError(ln)
        return {"tokens": out, "pre": pre, "end": end, "ttft": ttft, "wall": time.time() - t0}

    def dump(self, path: Path) -> str:
        self.send(f"DUMPSTATE {path}")
        self.wait_kind("OK DUMPSTATE")
        h = md5(path)
        path.unlink()
        return h

    def cmd(self, c: str) -> str:
        self.send(c)
        if c == "STATS":
            return self.wait_kind("STATS")
        return self.wait_kind("OK")

    def quit(self) -> None:
        try:
            self.send("QUIT")
            self.p.wait(timeout=120)
        except Exception:  # noqa: BLE001
            self.p.terminate()  # SIGTERM: safe_run.sh's trap forwards it to the engine (SIGKILL would orphan it)
            try:
                self.p.wait(timeout=30)
            except Exception:  # noqa: BLE001
                self.p.kill()
        self.err.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/quasar")
    ap.add_argument("--dir", default="logs/p6/serve_gate")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--max-ctx", type=int, default=8192)
    a = ap.parse_args()
    D = ROOT / a.dir
    if D.exists():
        shutil.rmtree(D)
    D.mkdir(parents=True)
    import tok  # scripts/tok.py (HF tokenizer, CPU)

    rd = lambda p: [int(x) for x in open(p).read().split()]  # noqa: E731
    prose = rd(ROOT / "logs/parity/prose.prompt.ids")
    code = rd(ROOT / "logs/parity/code.prompt.ids")
    longp = D / "long.ids"
    subprocess.run([str(ROOT / "scripts/long_prompt.sh"), "2600", str(longp)], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL)
    long_ids = rd(longp)
    turn = tok.encode("<|im_end|>\n<|im_start|>user\nNow say it again, shorter, and add one example.<|im_end|>\n"
                      "<|im_start|>assistant\n<think></think>")
    other = tok.encode("<|im_end|>\n<|im_start|>user\nForget that. Write a limerick about tensors.<|im_end|>\n"
                       "<|im_start|>assistant\n<think></think>")
    tail = tok.encode("\n\nQuestion: summarise the text above in two sentences.")
    G = a.gen
    common = ["--max-ctx", str(a.max_ctx)]
    cases: list[dict] = []  # each: name, prompt, sampler, serve result + state md5
    summ = open(D / "summary.log", "w")

    def log(s: str) -> None:
        print(s, flush=True)
        summ.write(s + "\n")
        summ.flush()

    def record(name, ids, res, state, temp=0.0, seed=0, note="", mm=None):
        cases.append(dict(name=name, ids=ids, temp=temp, seed=seed, tokens=res["tokens"], state=state, pre=res["pre"],
                          end=res["end"], note=note, mm=mm))
        p = res["pre"]
        log(f"[serve] {name}: src={p['src']} start={p['start']} prompt={p['prompt']} prefilled={p['prefilled']} "
            f"spec={res['end'].get('spec')} reason={res['end']['reason']} gen={len(res['tokens'])} "
            f"ttft={res['ttft']:.3f}s {note}")

    # ------------------------------------------------------------------ session 1: --spec dflash2
    s = Serve([a.bin, "--spec", "dflash2", *common], D / "serve1.log")
    log(f"[serve1] READY {s.ready}")
    rid = 0

    def nxt():
        nonlocal rid
        rid += 1
        return rid

    r1 = s.gen(nxt(), prose, max_tokens=G)
    record("r1_cold_prose", prose, r1, s.dump(D / "x.state"))
    p2 = prose + r1["tokens"] + turn  # the whole previous turn is a prefix: live continuation
    r2 = s.gen(nxt(), p2, max_tokens=G)
    record("r2_live_continuation", p2, r2, s.dump(D / "x.state"))
    p3 = prose + other  # diverges right after the first prompt: checkpoint at len(prose)
    r3 = s.gen(nxt(), p3, max_tokens=G)
    record("r3_branch_checkpoint", p3, r3, s.dump(D / "x.state"))
    # the same prompt again, seeded T=0.7, three spec modes: checkpoint with stored logits (no forward)
    for m in ("dflash2", "off", "pld", "dflash2+pld"):
        r = s.gen(nxt(), p3, max_tokens=G, temp=0.7, seed=11, spec=m)
        record(f"r4_regen_T07_{m.replace('+', '_')}", p3, r, s.dump(D / "x.state"), temp=0.7, seed=11)
    # long prompt with snap marks, then a branch inside it (checkpoint at the 2000 mark)
    r5 = s.gen(nxt(), long_ids, max_tokens=G, snap=(1000, 2000))
    record("r5_long_cold_snaps", long_ids, r5, s.dump(D / "x.state"))
    p6 = long_ids[:2100] + tail
    r6 = s.gen(nxt(), p6, max_tokens=G, spec="pld")
    record("r6_branch_at_snap2000", p6, r6, s.dump(D / "x.state"))
    # cancel mid-generation, then the same prompt again (checkpoint at the prompt end)
    p7 = code
    r7 = s.gen(nxt(), p7, max_tokens=2000, cancel_after=5)
    log(f"[serve] r7_cancel: reason={r7['end']['reason']} gen={len(r7['tokens'])} (cancel after 5)")
    r7ok = r7["end"]["reason"] == "cancelled" and len(r7["tokens"]) < 2000
    r8 = s.gen(nxt(), p7, max_tokens=G)
    record("r8_after_cancel", p7, r8, s.dump(D / "x.state"))
    # cancel before it starts
    s.send(f"CANCEL {rid + 1}")
    time.sleep(0.2)
    r9 = s.gen(nxt(), prose, max_tokens=G)
    log(f"[serve] r9_cancel_before_start: reason={r9['end']['reason']} gen={len(r9['tokens'])}")
    r9ok = r9["end"]["reason"] == "cancelled" and not r9["tokens"]
    # reuse=0 (cold) and RESET
    r10 = s.gen(nxt(), p2, max_tokens=G, reuse=False)
    record("r10_reuse0", p2, r10, s.dump(D / "x.state"))
    s.cmd("RESET")
    r11 = s.gen(nxt(), prose, max_tokens=G)
    record("r11_after_reset", prose, r11, s.dump(D / "x.state"))
    # over-context request
    s.send(f"GEN {nxt()} max=4 ids=" + ",".join(["11"] * (a.max_ctx + 1)))
    err = s.wait_kind("ERR")
    log(f"[serve] r12_over_context: {err[:120]}")
    r12ok = "context_length_exceeded" in err
    st1 = s.cmd("STATS")
    log(f"[serve1] {st1}")
    s.quit()

    # ------------------------------------------------------------------ vision prompt (CPU sidecar, no engine running)
    import base64
    import types

    import qwen4_tok
    import quasar_server as qsrv

    vdir = D / "vision"
    vdir.mkdir()
    url = "data:image/png;base64," + base64.b64encode((ROOT / "logs/p5/vision/shapes.png").read_bytes()).decode()
    vbody = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                       {"type": "text", "text": "Describe this image in one sentence."}]}],
             "reasoning_effort": "off"}
    vpr, _ = qsrv.build_prompt(qwen4_tok.get(), vbody, qsrv.ReasoningMemo(), True)
    image_ids, mm = qsrv.run_sidecar(types.SimpleNamespace(vision_threads=8), vpr.ids, url, vdir)
    log(f"[vision] image prompt {len(image_ids)} tokens -> {mm}")
    ask = tok.encode("\n\nQuestion: name three topics of the text above.")

    # ------------------------------------------------------------------ session 2: --spec mtp + prefix bank
    bank = D / "bank"
    s = Serve([a.bin, "--spec", "mtp", "--prefix-bank", str(bank), "--prefix-min-tokens", "64", *common],
              D / "serve2.log")
    log(f"[serve2] READY {s.ready}")
    b1 = s.gen(nxt(), long_ids, max_tokens=G, spec="mtp")
    record("b1_long_bank_save", long_ids, b1, s.dump(D / "x.state"))
    s.cmd("RESET")
    p_b2 = long_ids + tail
    b2 = s.gen(nxt(), p_b2, max_tokens=G, temp=0.7, seed=5, spec="mtp+pld")
    record("b2_bank_restore", p_b2, b2, s.dump(D / "x.state"), temp=0.7, seed=5)
    b3 = s.gen(nxt(), p_b2, max_tokens=G, temp=0.7, seed=5, spec="off")
    record("b3_regen_off", p_b2, b3, s.dump(D / "x.state"), temp=0.7, seed=5)
    p_b4 = p_b2 + b3["tokens"] + turn
    b4 = s.gen(nxt(), p_b4, max_tokens=G, spec="mtp")
    record("b4_live_after_bank", p_b4, b4, s.dump(D / "x.state"))
    # an image request while mtp + the bank are active (the engine runs it pld, cold, no bank), then a text request:
    # it must reset the image state and restore the banked long prefix (src=bank), with full mtp+pld
    v1 = s.gen(nxt(), image_ids, max_tokens=G, spec="mtp+pld", mm=str(mm))
    record("v1_image_pld_cold", image_ids, v1, s.dump(D / "x.state"), mm=str(mm))
    v1ok = v1["pre"]["src"] == "cold" and v1["end"].get("spec") == "pld"
    p_v2 = long_ids + ask
    v2 = s.gen(nxt(), p_v2, max_tokens=G, spec="mtp+pld")
    record("v2_text_after_image_bank", p_v2, v2, s.dump(D / "x.state"))
    v2ok = v2["pre"]["src"] == "bank" and v2["pre"]["start"] == len(long_ids) and v2["end"].get("spec") == "mtp+pld"
    s.quit()
    shutil.rmtree(bank, ignore_errors=True)

    # ------------------------------------------------------------------ CLI references (fresh process, spec off)
    ok = r7ok and r9ok and r12ok and v1ok and v2ok
    for c in cases:
        n = c["name"]
        ids = D / f"{n}.ids"
        ids.write_text(" ".join(map(str, c["ids"])) + "\n")
        st = D / f"{n}.cli.state"
        cmd = [str(ROOT / "scripts/safe_run.sh"), a.bin, "--tokens", str(ids), "--gen", str(G), "--no-stop", *common,
               "--spec", "off", "--out-tokens", str(D / f"{n}.cli.tok"), "--dump-state", str(st)]
        if c["temp"] > 0:
            cmd += ["--temperature", str(c["temp"]), "--seed", str(c["seed"])]
        if c.get("mm"):
            cmd += ["--mm", c["mm"]]
        with open(D / f"{n}.cli.log", "w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT,
                                env=dict(os.environ, SAFE_TIMEOUT="900")).returncode
        cli_tok = rd(D / f"{n}.cli.tok")[len(c["ids"]):]
        h = md5(st)
        st.unlink()
        same_t = cli_tok == c["tokens"]
        same_s = h == c["state"]
        ok = ok and rc == 0 and same_t and same_s
        log(f"[gate] {n}: tokens {'IDENTICAL' if same_t else 'DIFFERENT'} ({len(cli_tok)}), final state "
            f"{'IDENTICAL' if same_s else 'DIFFERENT'} (serve src={c['pre']['src']} start={c['pre']['start']}, "
            f"spec={c['end'].get('spec')}, T={c['temp']})")
    log(f"[gate] cancel mid-generation {'PASS' if r7ok else 'FAIL'}; cancel before start {'PASS' if r9ok else 'FAIL'}; "
        f"over-context refused {'PASS' if r12ok else 'FAIL'}; image request pld + cold {'PASS' if v1ok else 'FAIL'}; "
        f"text after image restored from the bank {'PASS' if v2ok else 'FAIL'}")
    log(f"SERVE GATE {'PASS' if ok else 'FAIL'}: {len(cases)} serve requests vs fresh CLI runs")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
