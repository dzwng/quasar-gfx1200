#!/usr/bin/env python3
"""End-to-end test of the control panel + vision next to mtp+pld and the prefix bank, through scripts/serve.sh.

    python3 scripts/ui_e2e_test.py [--port 8091] [--out logs/p7/ui/e2e]

Starts the server (defaults: --max-ctx 262144 --spec mtp+pld --vision, bank off) with its own --ui-config and a
scratch bank directory, then:
  1. UI endpoints: GET /ui, GET /api/status, POST /api/config hot-reload (default_max_tokens, default_effort take
     effect on the next request), the control guard (415 / 403 / 400), POST /api/config + restart (bank on)
  2. text chats with mtp+pld + prefix bank, reasoning_effort off / low / high / xhigh
  3. an image chat in Open WebUI's format (stream, `data:image/png;base64,...` inside messages[].content[] with
     type image_url): spec pld, cold, no bank; the MemAvailable minimum and swap traffic during it
  4. the next text chat: mtp+pld, restored from the prefix bank
  5. penalties dropped with a warning, n > 1 / logprobs still 400
  6. POST /api/restart, POST /api/prefix_bank/clear (restarts the engine), the persisted config file
Summary: OUT/summary.log; exit code 0 when every check passes. Never runs next to another engine.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "logs/p5/vision/shapes.png"
SYSTEM = ("You are a careful assistant for GPU kernel engineers. " + " ".join(
    f"Rule {i}: when you discuss a kernel, state its memory traffic, its arithmetic intensity, the occupancy it "
    f"reaches on RDNA4 with 64 VGPRs per lane, and whether its accumulation order is deterministic." for i in range(1, 25)))


class T:
    def __init__(self, port: int, out: Path):
        self.base = f"http://127.0.0.1:{port}"
        self.out = out
        self.sum = open(out / "summary.log", "w")
        self.fails = 0
        self.n = 0

    def log(self, s: str) -> None:
        print(s, flush=True)
        self.sum.write(s + "\n")
        self.sum.flush()

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.n += 1
        self.fails += 0 if ok else 1
        self.log(f"{'OK  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""))
        return ok

    def req(self, method: str, path: str, body=None, headers=None, timeout=1800, raw=None):
        h = {"Content-Type": "application/json"}
        h.update(headers or {})
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        r = urllib.request.Request(self.base + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(r, timeout=timeout) as resp:
                txt = resp.read().decode()
                return resp.status, dict(resp.headers), txt
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read().decode()

    def j(self, method: str, path: str, body=None, **kw):
        code, hdr, txt = self.req(method, path, body, **kw)
        try:
            return code, hdr, json.loads(txt)
        except ValueError:
            return code, hdr, {"_text": txt[:200]}

    def status(self) -> dict:
        return self.j("GET", "/api/status")[2]

    def wait_idle(self, restarts: int | None = None, timeout: float = 300) -> tuple[dict, float]:
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                s = self.status()
                if s.get("state") == "idle" and (restarts is None or s.get("restarts", 0) >= restarts):
                    return s, time.time() - t0
                if s.get("state") == "error":
                    return s, time.time() - t0
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)
        return self.status(), time.time() - t0

    def chat(self, body: dict) -> dict:
        code, hdr, r = self.j("POST", "/v1/chat/completions", body)
        r["_code"], r["_hdr"] = code, hdr
        return r

    def chat_stream(self, body: dict) -> dict:
        """Open WebUI style: SSE, include_usage; returns content, reasoning, timings, usage."""
        r = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                   headers={"Content-Type": "application/json"})
        out = {"content": "", "reasoning": "", "timings": None, "usage": None, "finish": None, "error": None}
        try:
            with urllib.request.urlopen(r, timeout=1800) as resp:
                out["_code"] = resp.status
                for raw in resp:
                    ln = raw.decode().strip()
                    if not ln.startswith("data: ") or ln == "data: [DONE]":
                        continue
                    o = json.loads(ln[6:])
                    if "error" in o:
                        out["error"] = o["error"]["message"]
                        continue
                    for ch in o.get("choices", []):
                        d = ch.get("delta", {})
                        out["content"] += d.get("content") or ""
                        out["reasoning"] += d.get("reasoning_content") or ""
                        out["finish"] = ch.get("finish_reason") or out["finish"]
                    if o.get("timings"):
                        out["timings"] = o["timings"]
                    if o.get("usage"):
                        out["usage"] = o["usage"]
        except urllib.error.HTTPError as e:
            out["_code"], out["error"] = e.code, e.read().decode()[:300]
        return out


def engine_swap_mib(pid) -> float:
    try:
        for ln in open(f"/proc/{pid}/status"):
            if ln.startswith("VmSwap:"):
                return int(ln.split()[1]) / 1024.0
    except (OSError, TypeError):
        pass
    return 0.0


class MemWatch:
    """MemAvailable minimum and swap-in/out (pages) while active."""

    def __init__(self):
        self.min_gib, self.stop = 1e9, threading.Event()
        self.sw0 = self.swap()

    @staticmethod
    def swap() -> tuple[int, int]:
        d = {}
        for ln in open("/proc/vmstat"):
            k, v = ln.split()
            d[k] = int(v)
        return d.get("pswpin", 0), d.get("pswpout", 0)

    def run(self):
        while not self.stop.is_set():
            for ln in open("/proc/meminfo"):
                if ln.startswith("MemAvailable:"):
                    self.min_gib = min(self.min_gib, int(ln.split()[1]) / 1048576.0)
            time.sleep(0.2)

    def __enter__(self):
        self.th = threading.Thread(target=self.run, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.th.join()
        s1 = self.swap()
        self.swin_mib = (s1[0] - self.sw0[0]) * 4 / 1024
        self.swout_mib = (s1[1] - self.sw0[1]) * 4 / 1024


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--out", default="logs/p7/ui/e2e")
    ap.add_argument("--bank", default="prefix_bank/ui_e2e")
    a = ap.parse_args()
    out = ROOT / a.out
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    bank = ROOT / a.bank
    shutil.rmtree(bank, ignore_errors=True)
    if subprocess.run(["pgrep", "-x", "quasar"], capture_output=True).returncode == 0:
        print("another quasar engine is running: stop it first", file=sys.stderr)
        return 3
    t = T(a.port, out)
    cfg = out / "ui_config.json"
    srv = subprocess.Popen([str(ROOT / "scripts/serve.sh"), "--port", str(a.port), "--ui-config", str(cfg),
                            "--engine-log", str(out / "engine.log")], stdout=open(out / "server.log", "w"),
                           stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
    try:
        t0 = time.time()
        while time.time() - t0 < 300:
            try:
                if t.j("GET", "/health")[0] == 200:
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1)
        t.log(f"server up in {time.time() - t0:.1f} s")

        # ---------------- 1. UI endpoints
        code, hdr, html = t.req("GET", "/ui")
        t.check("GET /ui serves the control panel", code == 200 and "control panel" in html and "<script>" in html,
                f"{len(html)} bytes, {hdr.get('content-type')}")
        t.check("/ui has no external resources", not any(x in html for x in ("src=\"http", "href=\"http", "@import",
                                                                             "cdn")))
        s = t.status()
        t.log(f"status: {json.dumps({k: s[k] for k in ('state', 'active', 'gpu', 'host', 'vision', 'prefix_bank')})}")
        t.check("/api/status: idle, mtp+pld, 256K, vision on, bank off",
                s["state"] == "idle" and s["active"]["spec"] == "mtp+pld" and s["active"]["max_ctx"] == 262144
                and s["active"]["vision"] is True and s["active"]["prefix_bank"] is False)
        t.check("/api/status telemetry: VRAM, edge + junction temp, MemAvailable, engine RSS",
                s["gpu"].get("vram_total_mib", 0) > 15000 and "edge_c" in s["gpu"] and "junction_c" in s["gpu"]
                and s["host"]["mem_available_gib"] > 0 and (s["host"]["engine_rss_gib"] or 0) > 10,
                f"VRAM {s['gpu'].get('vram_used_mib')}/{s['gpu'].get('vram_total_mib')} MiB, edge "
                f"{s['gpu'].get('edge_c')} C, junction {s['gpu'].get('junction_c')} C, MemAvailable "
                f"{s['host']['mem_available_gib']} GiB, engine RSS {s['host']['engine_rss_gib']} GiB, warm cap "
                f"{s['engine'].get('warm_cap_mib')} MiB")
        # control guard
        c1 = t.req("POST", "/api/config", raw=b"default_max_tokens=1", headers={"Content-Type": "text/plain"})[0]
        c2 = t.j("POST", "/api/config", {"default_max_tokens": 5}, headers={"Origin": "http://evil.example"})[0]
        c3 = t.j("POST", "/api/config", {"spec": "eagle3"})[0]
        c4 = t.j("POST", "/api/config", {"prefix_bank_path": "/etc"})[0]
        t.check("control guard: text/plain 415, cross-origin 403, bad values 400", (c1, c2, c3, c4) == (415, 403, 400, 400),
                f"{c1} {c2} {c3} {c4}")
        # hot reload
        code, _, r = t.j("POST", "/api/config", {"default_max_tokens": 24, "default_effort": "off"})
        t.check("POST /api/config hot settings", code == 200 and set(r["hot_applied"]) == {"default_max_tokens",
                "default_effort"} and not r["pending_restart"] and not r["restarting"], json.dumps(r)[:200])
        r = t.chat({"messages": [{"role": "user", "content": "Count from 1 to 100, separated by commas."}],
                    "temperature": 0})
        t.check("hot reload takes effect: no max_tokens -> 24, no effort -> off",
                r["_code"] == 200 and r["usage"]["completion_tokens"] <= 24 and r["choices"][0]["finish_reason"] == "length"
                and not r["choices"][0]["message"].get("reasoning_content"),
                f"completion {r.get('usage', {}).get('completion_tokens')}, finish {r['choices'][0]['finish_reason']}")
        # restart settings: bank on (+ hot settings back) with restart
        code, _, r = t.j("POST", "/api/config", {"prefix_bank": True, "prefix_bank_path": a.bank, "default_max_tokens": 8192,
                                                 "default_effort": "high", "restart": True})
        t.check("POST /api/config restart setting + restart", code == 200 and r["restarting"]
                and set(r["pending_restart"]) == {"prefix_bank", "prefix_bank_path"}, json.dumps(r)[:200])
        s, dt = t.wait_idle(restarts=1)
        t.check("engine restarted with the bank on", s["state"] == "idle" and s["active"]["prefix_bank"] is True
                and s["active"]["prefix_bank_path"] == a.bank and not s["pending_restart"] and not s["last_error"],
                f"{dt:.1f} s, engine {s['engine'].get('load_s', 0):.1f} s load, bank {s['engine'].get('bank')}")

        # ---------------- 2. text chats: mtp+pld + bank, every effort
        def text(q: str, effort: str | None, max_tokens=160):
            b = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                 "temperature": 0, "max_tokens": max_tokens}
            if effort:
                b["reasoning_effort"] = effort
            return t.chat(b)

        res = {}
        for eff, q in (("off", "What is a GEMV kernel? One sentence."), ("off", "What is a reduction kernel? One sentence."),
                       ("low", "Name one GPU memory space."), ("high", "Name one GPU memory space."),
                       ("xhigh", "Name one GPU memory space.")):
            r = t.chat({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                        "temperature": 0, "max_tokens": 160, "reasoning_effort": eff})
            m, tm = r["choices"][0]["message"], r["timings"]
            res.setdefault(eff, r)
            t.check(f"text effort={eff}: mtp+pld", r["_code"] == 200 and tm["spec"] == "mtp+pld"
                    and (bool(m.get("reasoning_content")) == (eff != "off")),
                    f"prompt {r['usage']['prompt_tokens']} cached {tm['cache_n']} ({tm['cache_src']}), gen "
                    f"{tm['predicted_n']} at {tm['predicted_per_second']} tok/s, {tm['spec_emitted_per_step']}/step, "
                    f"reasoning {len(m.get('reasoning_content') or '')} chars, content {(m.get('content') or '')[:60]!r}")
        s = t.status()
        t.check("prefix bank holds nodes after the text chats", s["prefix_bank"]["files"] >= 3
                and s["prefix_bank"]["disk_gib"] > 0, f"{s['prefix_bank']}")
        lr = s["last_request"]
        t.check("last request stats in /api/status", lr and lr["decode_tps"] > 0 and lr["spec"] == "mtp+pld"
                and lr["spec_emitted_per_step"] is not None, json.dumps(lr))

        # ---------------- 3. image chat, Open WebUI payload, while mtp+pld + bank are active
        url = "data:image/png;base64," + base64.b64encode(IMG.read_bytes()).decode()
        body = {"model": "qwen4-35b-a3b-uncensored-nvfp4", "stream": True, "stream_options": {"include_usage": True},
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": [{"type": "text", "text": "Describe this image in two sentences."},
                                                          {"type": "image_url", "image_url": {"url": url}}]}],
                "temperature": 0, "max_tokens": 200, "reasoning_effort": "off"}
        mem0 = s["host"]["mem_available_gib"]
        with MemWatch() as mw:
            t1 = time.time()
            r = t.chat_stream(body)
            t_img = time.time() - t1
        tm = r["timings"] or {}
        low = r["content"].lower()
        t.check("image chat (Open WebUI stream payload): answered", r.get("_code") == 200 and not r["error"]
                and sum(w in low for w in ("triangle", "circle", "square")) >= 2,
                f"{t_img:.1f} s: {r['content'][:200]!r} {r['error'] or ''}")
        t.check("image chat ran spec pld, cold (no bank, no reuse)", tm.get("spec") == "pld" and tm.get("cache_n") == 0
                and tm.get("cache_src") == "cold", json.dumps({k: tm.get(k) for k in ("spec", "cache_n", "cache_src",
                                                                                       "prompt_n", "predicted_per_second")}))
        eswap = engine_swap_mib(s["host"]["engine_pid"])
        # Pass/fail: what the server controls (the 2 GiB reserve is never touched, the engine is not swapped).
        # Reported, not gated: with vm.swappiness 60 the kernel pays part of the sidecar's ~4 GiB transient demand
        # (FP32 tower + torch) by swapping idle pages of OTHER processes (desktop, Open WebUI) even though
        # MemAvailable stays > 6 GiB (Phase 6 saw the same bursts); a lower vm.swappiness reduces it.
        t.check("sidecar next to mtp+pld + bank: reserve kept, engine not swapped", mw.min_gib > 3.0 and eswap < 64,
                f"MemAvailable before {mem0:.2f} GiB, min {mw.min_gib:.2f} GiB; engine VmSwap {eswap:.0f} MiB")
        swappiness = Path("/proc/sys/vm/swappiness").read_text().strip()
        t.log(f"{'WARN' if mw.swin_mib >= 256 else 'INFO'} system swap during the image request: in "
              f"{mw.swin_mib:.0f} MiB, out {mw.swout_mib:.0f} MiB (other processes' pages; vm.swappiness={swappiness})")
        s = t.status()
        t.check("bank unchanged by the image request", s["prefix_bank"]["files"] >= 3, f"{s['prefix_bank']}")

        # ---------------- 4. the next text chat: full mtp+pld, restored from the bank
        r = text("What is a scan kernel? One sentence.", "off")
        tm = r["timings"]
        t.check("text after image: mtp+pld, restored from the prefix bank, decode not slowed",
                r["_code"] == 200 and tm["spec"] == "mtp+pld" and tm["cache_src"] == "bank" and tm["cache_n"] > 256
                and tm["predicted_per_second"] > 0.8 * res["off"]["timings"]["predicted_per_second"],
                f"prompt {r['usage']['prompt_tokens']} cached {tm['cache_n']} ({tm['cache_src']}), prefill "
                f"{tm['prompt_per_second']} tok/s, decode {tm['predicted_per_second']} tok/s, "
                f"{tm['spec_emitted_per_step']}/step: {(r['choices'][0]['message']['content'] or '')[:80]!r}")
        r2 = text("What is a scan kernel? One sentence.", "off")
        t.check("same text again: identical answer at T=0 (live/checkpoint reuse)",
                r2["choices"][0]["message"]["content"] == r["choices"][0]["message"]["content"]
                and r2["timings"]["cache_n"] > 0, f"cached {r2['timings']['cache_n']} ({r2['timings']['cache_src']})")

        # ---------------- 5. penalties and refusals
        r = t.chat({"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 8, "reasoning_effort": "off",
                    "presence_penalty": 0.5, "frequency_penalty": 0.3, "temperature": 0})
        t.check("penalties dropped with a warning (200 + X-Quasar-Warning)", r["_code"] == 200 and any(
            k.lower() == "x-quasar-warning" for k in r["_hdr"]), str({k: v for k, v in r["_hdr"].items()
                                                                     if k.lower().startswith("x-")}))
        n2 = t.chat({"messages": [{"role": "user", "content": "x"}], "n": 2})["_code"]
        lp = t.chat({"messages": [{"role": "user", "content": "x"}], "logprobs": True})["_code"]
        t.check("n > 1 and logprobs still 400", (n2, lp) == (400, 400), f"{n2} {lp}")
        t.j("POST", "/api/config", {"ignore_unsupported_penalties": False})
        pp = t.chat({"messages": [{"role": "user", "content": "x"}], "presence_penalty": 0.5})["_code"]
        t.j("POST", "/api/config", {"ignore_unsupported_penalties": True})
        t.check("ignore_unsupported_penalties off -> 400 (hot)", pp == 400, str(pp))

        # ---------------- 6. restart, clear bank, persistence
        rss0 = t.status()["host"]["engine_rss_gib"]
        code, _, r = t.j("POST", "/api/restart", {})
        t.check("POST /api/restart accepted", code == 202 and r.get("restarting"), str(code))
        c409 = t.j("POST", "/api/restart", {})[0]
        s, dt = t.wait_idle(restarts=2)
        t.check("engine restarted (manual)", s["state"] == "idle" and s["restarts"] == 2 and not s["last_error"],
                f"{dt:.1f} s; second restart while restarting -> {c409}; engine RSS {rss0} -> "
                f"{s['host']['engine_rss_gib']} GiB")
        r = text("What is a scan kernel? One sentence.", "off")
        t.check("after restart: bank restore + mtp+pld", r["_code"] == 200 and r["timings"]["cache_src"] == "bank"
                and r["timings"]["spec"] == "mtp+pld", f"cached {r['timings']['cache_n']}")
        code, _, r = t.j("POST", "/api/prefix_bank/clear", {})
        s, dt = t.wait_idle(restarts=3)
        bfiles = [p.name for p in bank.iterdir()] if bank.is_dir() else []
        t.check("clear prefix bank (engine restarted around it)", code == 202 and s["state"] == "idle"
                and s["prefix_bank"]["disk_gib"] == 0 and not [f for f in bfiles if f != ".lock" and f != "index.txt"],
                f"{dt:.1f} s, files now {bfiles}")
        r = text("What is a scan kernel? One sentence.", "off")
        t.check("after clearing: cold, still mtp+pld", r["_code"] == 200 and r["timings"]["cache_src"] == "cold"
                and r["timings"]["spec"] == "mtp+pld", f"cached {r['timings']['cache_n']}")
        saved = json.loads(cfg.read_text())["settings"]
        t.check("settings persisted to the UI config file", saved["prefix_bank"] is True and saved["prefix_bank_path"] == a.bank
                and saved["default_max_tokens"] == 8192 and saved["spec"] == "mtp+pld", json.dumps(saved))
        st = t.j("GET", "/stats")[2]
        t.log(f"engine STATS: {json.dumps(st)[:400]}")
    finally:
        os.killpg(srv.pid, signal.SIGINT)
        try:
            srv.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGTERM)
            srv.wait(timeout=30)
        for _ in range(60):
            if subprocess.run(["pgrep", "-x", "quasar"], capture_output=True).returncode != 0:
                break
            time.sleep(1)
        shutil.rmtree(bank, ignore_errors=True)
    for ln in open(out / "server.log"):
        if any(k in ln for k in ("[sidecar]", "[memguard]", "MemAvailable after", "warning:", "restarting", "[req ")):
            t.log("  log: " + ln.rstrip()[:300])
    t.log(f"ui e2e: {t.n - t.fails}/{t.n} OK" + (f", {t.fails} FAILED" if t.fails else ""))
    return 1 if t.fails else 0


if __name__ == "__main__":
    sys.exit(main())
