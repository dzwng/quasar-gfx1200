#!/usr/bin/env python3
"""Control-panel test without the GPU: model switching, stop / start, per-model prefix banks.

    python3 scripts/ui_control_test.py [--port 8093] [--out logs/p8/ctl]

Runs scripts/quasar_server.py with a FAKE engine binary (a Python script that speaks the line protocol of
src/serve.hpp: READY, GEN -> PRE/TOK/END, STATS, QUIT; it records its argv and $MODEL), so it can run next to a real
engine. Uses the real checkpoint directories under --models-root read-only (needs at least two). Checks:
  1. model list, the active model, served model id (/api/status, /v1/models); legacy flat bank migrated
  2. switching the model: bare name -> absolute path, engine argv --model / $MODEL / per-model --prefix-bank,
     served id follows; an unknown model -> 400 and nothing changes
  3. stop (waits for the running request), state stopped, chat/health/stats 503, start, Apply & Start while stopped
  4. Clear Prefix Bank deletes the selected model's bank only
Summary: OUT/summary.log; exit code 0 when every check passes.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

FAKE = r'''#!/usr/bin/env python3
import json, os, sys, time
log = os.environ["FAKE_ENGINE_LOG"]
with open(log, "a") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "MODEL": os.environ.get("MODEL")}) + "\n")
time.sleep(0.3)
print("READY " + json.dumps({"slots": 1, "vram_gib": 1.0, "warm_cap_mib": 0, "fake": True}), flush=True)
for line in sys.stdin:
    w = line.split()
    if not w:
        continue
    if w[0] == "QUIT":
        sys.exit(0)
    if w[0] == "STATS":
        print("STATS " + json.dumps({"fake": True}), flush=True)
    elif w[0] == "GEN":
        rid = w[1]
        print(f"PRE {rid} " + json.dumps({"prompt": 1, "cache_n": 0}), flush=True)
        try:
            time.sleep(float(open(os.environ["FAKE_GEN_FILE"]).read() or 0))
        except (OSError, ValueError):
            pass
        print(f"TOK {rid} {os.environ['FAKE_OK_IDS']} 248046", flush=True)  # "OK" <|im_end|>
        print(f"END {rid} " + json.dumps({"reason": "stop", "decode_tps": 1.0}), flush=True)
'''


class T:
    def __init__(self, port: int, out: Path):
        self.base = f"http://127.0.0.1:{port}"
        self.sum = open(out / "summary.log", "w")
        self.fails = self.n = 0

    def log(self, s: str) -> None:
        print(s, flush=True)
        self.sum.write(s + "\n")
        self.sum.flush()

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.n += 1
        self.fails += 0 if ok else 1
        self.log(f"{'OK  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""))
        return ok

    def j(self, method: str, path: str, body=None, timeout=60):
        data = json.dumps(body).encode() if body is not None else None
        r = urllib.request.Request(self.base + path, data=data, method=method,
                                   headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode() or "{}")
        except urllib.error.HTTPError as e:
            txt = e.read().decode()
            try:
                return e.code, json.loads(txt)
            except ValueError:
                return e.code, {"_text": txt[:200]}

    def status(self) -> dict:
        return self.j("GET", "/api/status")[1]

    def wait_state(self, states: tuple[str, ...], timeout: float = 60) -> dict:
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                s = self.status()
                if s.get("state") in states:
                    return s
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(0.2)
        return self.status()

    def chat(self) -> tuple[int, dict]:
        return self.j("POST", "/v1/chat/completions",
                      {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "reasoning_effort": "off"})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument("--out", default=str(ROOT / "logs/p8/ctl"))
    ap.add_argument("--models-root", default="")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    import quasar_server as qs  # noqa: E402  (module constants only; the server runs as a child process)

    root = a.models_root or qs.MODELS_ROOT
    qs.MODELS_ROOT = root
    models = qs.list_models()
    t = T(a.port, out)
    if len(models) < 2:
        t.log(f"need two checkpoints in {root}, found {[m['name'] for m in models]}")
        return 2
    default = qs.DEFAULT_MODEL
    other = next(m for m in models if m["path"] != default)
    fake = out / "fake_quasar"
    fake.write_text(FAKE)
    fake.chmod(0o755)
    flog = out / "fake_engine.jsonl"
    # a legacy (flat) bank, as written before per-model banks
    bank_rel = str((out / "bank").relative_to(ROOT))
    bank = out / "bank"
    bank.mkdir()
    for n, txt in (("index.txt", "QPBANK-INDEX 1\nseq 1\n"), ("aa.qpb", "x" * 100), ("aa.tok", "y")):
        (bank / n).write_text(txt)
    gen_file = out / "fake_gen_s"
    import qwen4_tok  # noqa: E402

    ok_ids = " ".join(map(str, qwen4_tok.Qwen4Tok(default).encode_text("OK")))
    env = dict(os.environ, FAKE_ENGINE_LOG=str(flog), FAKE_GEN_FILE=str(gen_file), FAKE_OK_IDS=ok_ids)
    cmd = [sys.executable, str(ROOT / "scripts/quasar_server.py"), "--port", str(a.port), "--binary", str(fake),
           "--models-root", root, "--ui-config", str(out / "ui_config.json"), "--engine-log", str(out / "engine.log"),
           "--no-vision", "--prefix-bank", bank_rel]
    t.log("server: " + " ".join(cmd))
    srv = subprocess.Popen(cmd, env=env, stdout=open(out / "server.log", "w"), stderr=subprocess.STDOUT, cwd=ROOT)
    try:
        s = t.wait_state(("idle", "error"), 60)
        last_argv = lambda: json.loads(flog.read_text().splitlines()[-1])  # noqa: E731
        # ---- 1
        names = [m["name"] for m in s["choices"]["models"]]
        t.check("models listed", {m["name"] for m in models} <= set(names), str(names))
        t.check("active model = default", s["active"]["model"] == default, s["active"]["model"])
        t.check("served id for default", s["served_model_name"] == qs.served_name_of(default), s["served_model_name"])
        t.check("/v1/models id", t.j("GET", "/v1/models")[1]["data"][0]["id"] == s["served_model_name"])
        dsub = bank / Path(default).name
        t.check("legacy bank migrated", (dsub / "aa.qpb").is_file() and not (bank / "aa.qpb").exists()
                and (bank / ".lock").exists() or (dsub / "index.txt").is_file(), str(sorted(os.listdir(bank))))
        la = last_argv()
        t.check("engine argv --model default", la["argv"][la["argv"].index("--model") + 1] == default
                and la["MODEL"] == default, str(la))
        t.check("engine bank = default subdir", la["argv"][la["argv"].index("--prefix-bank") + 1] == str(dsub))
        code, r = t.chat()
        t.check("chat ok", code == 200 and r["choices"][0]["message"]["content"] == "OK", f"{code} {r}")
        # ---- 2
        code, r = t.j("POST", "/api/config", {"model": "no-such-model"})
        t.check("unknown model -> 400", code == 400 and t.status()["settings"]["model"] == default, f"{code} {r}")
        code, r = t.j("POST", "/api/config", {"model": other["name"], "restart": True})
        t.check("switch model (bare name) accepted", code == 200 and r["settings"]["model"] == other["path"]
                and r["restarting"], f"{code} {r}")
        s = t.wait_state(("idle", "error"), 60)
        la = last_argv()
        t.check("active model switched", s["active"]["model"] == other["path"] and not s["pending_restart"],
                s["active"]["model"])
        t.check("engine argv/env follow", la["argv"][la["argv"].index("--model") + 1] == other["path"]
                and la["MODEL"] == other["path"], str(la))
        osub = bank / other["name"]
        t.check("engine bank = other subdir", la["argv"][la["argv"].index("--prefix-bank") + 1] == str(osub))
        t.check("served id follows", s["served_model_name"] == other["served_name"]
                and t.j("GET", "/v1/models")[1]["data"][0]["id"] == other["served_name"], s["served_model_name"])
        t.check("model persisted", json.loads((out / "ui_config.json").read_text())["settings"]["model"]
                == other["path"])
        code, r = t.chat()
        t.check("chat ok on other model", code == 200, f"{code}")
        # ---- 3 stop while a request runs
        res: dict = {}
        gen_file.write_text("3")  # the next generation takes 3 s
        th = threading.Thread(target=lambda: res.update(r=t.chat()))
        th.start()
        time.sleep(0.5)
        code, r = t.j("POST", "/api/stop", {})
        t.check("stop accepted, waits for the request", code == 202 and r.get("stopping") and r.get("waits_for_request"),
                f"{code} {r}")
        t.check("state stopping meanwhile", t.status()["state"] == "stopping")
        th.join(30)
        gen_file.write_text("0")
        t.check("running request finished", res.get("r", (0,))[0] == 200, str(res.get("r")))
        s = t.wait_state(("stopped",), 30)
        t.check("state stopped", s["state"] == "stopped" and s["stopped"] and s["host"]["engine_pid"] is None,
                s["state"])
        code, r = t.chat()
        t.check("chat while stopped -> 503", code == 503 and "stopped" in r["error"]["message"], f"{code} {r}")
        code, r = t.j("GET", "/health")
        t.check("health while stopped", code == 503 and r["status"] == "stopped", f"{code} {r}")
        t.check("stats while stopped -> 503", t.j("GET", "/stats")[0] == 503)
        code, r = t.j("POST", "/api/stop", {})
        t.check("stop again is a no-op", code == 200 and r.get("stopped"), f"{code} {r}")
        n0 = len(flog.read_text().splitlines())
        code, r = t.j("POST", "/api/start", {})
        t.check("start accepted", code == 202, f"{code} {r}")
        s = t.wait_state(("idle", "error"), 60)
        t.check("started", s["state"] == "idle" and not s["stopped"]
                and len(flog.read_text().splitlines()) == n0 + 1, s["state"])
        code, r = t.j("POST", "/api/start", {})
        t.check("start while running -> 409", code == 409, f"{code}")
        # Apply & Start while stopped: back to the default model
        t.j("POST", "/api/stop", {})
        t.wait_state(("stopped",), 30)
        code, r = t.j("POST", "/api/config", {"model": default, "restart": True})
        t.check("apply & start while stopped", code == 200 and r["restarting"], f"{code} {r}")
        s = t.wait_state(("idle", "error"), 60)
        t.check("running the default again", s["state"] == "idle" and s["active"]["model"] == default
                and last_argv()["MODEL"] == default, s["state"])
        # ---- 4 clear the selected model's bank only
        (osub / "bb.qpb").write_text("z")
        code, r = t.j("POST", "/api/prefix_bank/clear", {})
        s = t.wait_state(("idle", "error"), 60)
        t.check("clear bank (engine had it open -> restart)", code == 202 and s["state"] == "idle", f"{code} {r}")
        t.check("only the selected model's bank cleared", not (dsub / "aa.qpb").exists()
                and (osub / "bb.qpb").is_file(), f"{sorted(os.listdir(dsub))} {sorted(os.listdir(osub))}")
        t.check("no error", s["last_error"] is None, str(s["last_error"]))
    finally:
        srv.terminate()
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            srv.kill()
    t.log(f"{t.n - t.fails}/{t.n} checks passed")
    return 0 if t.fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
