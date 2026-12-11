#!/usr/bin/env python3
"""OpenAI-compatible HTTP server for quasar-gfx1200 (Phase 6).

    scripts/serve.sh [--max-ctx 262144] [--spec dflash2] [--port 8080] [--host 127.0.0.1] [--vision]

Design (inherited from inkling-gfx1200 scripts/inkling_server.py, lossy parts excluded): this process owns the
tokenizer, the chat encoding and HTTP; the GPU lives in ONE persistent child `scripts/safe_run.sh build/quasar
--serve ...` (load once, thermal governor, no timeout) driven by the line protocol of src/serve.hpp. Requests are
served one at a time (FIFO; queued streams get `: keep-alive` comments). The engine keeps the live state plus
in-memory checkpoints and reuses the longest EXACT token prefix (bit-identical to a cold run; never approximate).

Tokenisation / chat format: the model's own Qwen4 encoder (`$MODEL/encoding_qwen4.py`, tiktoken BPE;
scripts/qwen4_tok.py, verified id-for-id by scripts/check_tok.py): protocol delimiters are control tokens, message
text never is (anti-injection).

    GET  /health   GET /v1/models   GET /stats (engine STATS, waits for idle)
    POST /v1/chat/completions: messages (system|developer|user|assistant|tool; text parts; image parts with --vision),
      stream, stream_options.include_usage, temperature, top_p, top_k, seed, max_tokens | max_completion_tokens,
      stop (strings), tools, tool_choice (auto|none|required|{function}), reasoning_effort | reasoning.effort |
      chat_template_kwargs.{reasoning_effort, enable_thinking}; quasar extensions: spec (off|pld|<drafter>[+pld]),
      prefix_reuse (false = cold prefill; for TTFT comparisons)

reasoning_effort -> the model's own control (system line "Reasoning effort is set to X."):
  none | minimal | off -> off (empty think block prefilled), low -> low, medium | high -> high, xhigh -> xhigh;
  absent -> the template default (high). Output: `<think>` reasoning `</think>` content [tool calls] `<|im_end|>` is
  split into `reasoning_content`, `content` and `tool_calls` (streaming deltas too).

Refused with HTTP 400 rather than silently changed: a prompt longer than the context (context_length_exceeded),
presence/frequency/repetition penalties != neutral (not in the model card; would need their own exactness gate),
n != 1, logprobs, more than one image.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import qwen4_tok  # noqa: E402

T_IM_START, T_IM_END, T_EOS = 248045, 248046, 248044
T_THINK, T_THINK_END, T_TOOL, T_TOOL_END = 248068, 248069, 248058, 248059
T_IMAGE_PAD = 248056
STOP_IDS = [T_IM_END, T_EOS]
EFFORT_MAP = {"none": "off", "minimal": "off", "off": "off", "low": "low", "medium": "high", "high": "high",
              "xhigh": "xhigh"}


def rss_mib() -> float:
    try:
        for ln in open("/proc/self/status"):
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def mem_available_gib() -> float:
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) / 1048576.0
    return 0.0


# ---------------------------------------------------------------------------------------------------------
# Output parsing: decided token ids -> reasoning / content / tool calls
# ---------------------------------------------------------------------------------------------------------
class Utf8Detok:
    """Streaming detokenizer over raw token bytes: never emits half a UTF-8 character."""

    def __init__(self, tok):
        self.tok, self.buf = tok, b""

    def push(self, ids: list[int]) -> str:
        self.buf += self.tok.decode_bytes(ids)
        # longest prefix that is valid UTF-8 (a trailing incomplete sequence waits for the next token)
        for cut in range(len(self.buf), max(-1, len(self.buf) - 4), -1):
            try:
                s = self.buf[:cut].decode("utf-8")
            except UnicodeDecodeError:
                continue
            self.buf = self.buf[cut:]
            return s
        return ""

    def flush(self) -> str:
        s, self.buf = self.buf.decode("utf-8", "replace"), b""
        return s


class TurnParser:
    """Assistant body after the prompt's `<think>` (or `<think></think>` with effort off). Control tokens are ids,
    exactly as encoding_qwen4.parse_assistant_response_ids; the tool-call body is parsed with its regexes."""

    def __init__(self, tok, thinking: bool, tools: list | None):
        self.tok = tok
        self.state = "reasoning" if thinking else "content"
        self.det = Utf8Detok(tok)
        self.tool_ids: list[int] = []
        self.finished = False
        self.n_tools = 0
        self.schemas = {}
        for t in tools or []:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            if isinstance(fn, dict) and fn.get("name"):
                self.schemas[fn["name"]] = ((fn.get("parameters") or {}).get("properties") or {})
        self.started: dict[str, bool] = {}

    def _text(self, ids: list[int]) -> list[tuple[str, Any]]:
        s = self.det.push(ids)
        if not s:
            return []
        # leading whitespace of a block (the newlines after <think> / </think>) is not part of the text; the encoder
        # strips it too when the turn is rendered back into the history
        if not self.started.get(self.state):
            s = s.lstrip()
            if not s:
                return []
            self.started[self.state] = True
        return [("reasoning" if self.state == "reasoning" else "content", s)]

    def _flush(self) -> list[tuple[str, Any]]:
        s = self.det.flush()
        if not s or self.state not in ("reasoning", "content"):
            return []
        return [("reasoning" if self.state == "reasoning" else "content", s)]

    def _tool(self) -> list[tuple[str, Any]]:
        mod = self.tok.mod
        body = self.tok.decode(self.tool_ids)
        m = mod._TOOLCALL_RE.fullmatch("<tool_call>" + body + "</tool_call>")
        if m is None:
            name, args = "", body
            ok = False
        else:
            name = m.group("name")
            props = self.schemas.get(name, {})
            args = {}
            for p in mod._PARAMETER_RE.finditer(m.group("body")):
                k, v = p.group("key"), p.group("value")
                typ = (props.get(k) or {}).get("type")
                if typ == "string":
                    args[k] = v  # schema string: keep the raw text (README: 75001 stays a string)
                else:
                    try:
                        args[k] = json.loads(v)
                    except (json.JSONDecodeError, ValueError):
                        args[k] = v
            ok = True
        call = {"index": self.n_tools, "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False) if ok else args}}
        self.n_tools += 1
        self.tool_ids = []
        return [("tool_call", call)]

    def feed(self, ids: list[int]) -> list[tuple[str, Any]]:
        ev: list[tuple[str, Any]] = []
        run: list[int] = []

        def text():
            if run:
                if self.state == "tool":
                    self.tool_ids += run
                else:
                    ev.extend(self._text(list(run)))
                run.clear()

        for t in ids:
            if self.finished:
                break
            if t == T_THINK_END and self.state == "reasoning":
                text(); ev.extend(self._flush()); self.state = "content"
            elif t == T_TOOL and self.state in ("content", "reasoning"):
                text(); ev.extend(self._flush()); self.state = "tool"; self.tool_ids = []
            elif t == T_TOOL_END and self.state == "tool":
                text(); ev.extend(self._tool()); self.state = "content"
            elif t in (T_IM_END, T_EOS, T_IM_START):
                text(); ev.extend(self._flush()); self.finished = True
            else:
                run.append(t)
        text()
        return ev

    def close(self) -> list[tuple[str, Any]]:
        ev = []
        if self.state == "tool" and self.tool_ids:  # cut off inside a tool call: return the raw text as content
            ev.append(("content", self.tok.decode(self.tool_ids)))
            self.tool_ids = []
        ev.extend(self._flush())
        return ev


class StopFilter:
    """Cuts the content stream at the first stop string; holds back a tail that could still become one."""

    def __init__(self, stops: list[str]):
        self.stops = [s for s in stops if s]
        self.hold, self.hit = "", False

    def push(self, text: str) -> str:
        if self.hit or not self.stops:
            return "" if self.hit else text
        s = self.hold + text
        cut = min((i for i in (s.find(x) for x in self.stops) if i >= 0), default=-1)
        if cut >= 0:
            self.hit, self.hold = True, ""
            return s[:cut]
        keep = 0
        for x in self.stops:
            for k in range(min(len(x) - 1, len(s)), 0, -1):
                if s.endswith(x[:k]):
                    keep = max(keep, k)
                    break
        self.hold = s[len(s) - keep:] if keep else ""
        return s[:len(s) - keep]

    def flush(self) -> str:
        out, self.hold = ("" if self.hit else self.hold), ""
        return out


# ---------------------------------------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------------------------------------
class ReasoningMemo:
    """answer -> the reasoning it was generated with. The model's template keeps past reasoning by default
    (preserve_thinking=True); clients that drop `reasoning_content` get it re-inserted, so the model sees its
    history as it was generated."""

    def __init__(self, cap: int = 512):
        self.d: OrderedDict[str, str] = OrderedDict()
        self.cap = cap

    @staticmethod
    def key(content: Any, tool_calls: Any) -> str:
        if isinstance(content, list):
            content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        tc = []
        for c in tool_calls or []:
            fn = c.get("function", {}) if isinstance(c, dict) else {}
            a = fn.get("arguments", {})
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except Exception:  # noqa: BLE001
                    pass
            tc.append([fn.get("name"), a])
        return hashlib.sha1(json.dumps([(content or "").strip(), tc], sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def put(self, content: str, tool_calls: list, reasoning: str) -> None:
        if not reasoning:
            return
        k = self.key(content, tool_calls)
        self.d[k] = reasoning
        self.d.move_to_end(k)
        while len(self.d) > self.cap:
            self.d.popitem(last=False)

    def get(self, content: Any, tool_calls: Any) -> str | None:
        return self.d.get(self.key(content, tool_calls))


class BadRequest(ValueError):
    pass


def normalize_messages(msgs: list[dict], memo: ReasoningMemo, vision: bool) -> tuple[list[dict], list[str]]:
    out, images = [], []
    for m in msgs:
        if not isinstance(m, dict):
            raise BadRequest("every message must be an object")
        m = dict(m)
        role = m.get("role")
        if role == "developer":
            m["role"] = role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise BadRequest(f"unsupported role {role!r}")
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, str):
                    parts.append({"type": "text", "text": p})
                    continue
                typ = p.get("type") if isinstance(p, dict) else None
                if typ in ("text", "input_text"):
                    parts.append({"type": "text", "text": p.get("text") or ""})
                elif typ in ("image_url", "input_image", "image"):
                    if not vision:
                        raise BadRequest("image inputs need the server's --vision option (CPU vision sidecar; off by "
                                         "default, see README: host-RAM constraint)")
                    url = p.get("image_url")
                    url = url.get("url") if isinstance(url, dict) else (url or p.get("image") or p.get("url"))
                    images.append(url)
                    parts.append({"type": "image"})
                else:
                    raise BadRequest(f"content part type {typ!r} is not supported")
            if all(p["type"] == "text" for p in parts):
                m["content"] = "".join(p["text"] for p in parts) if len(parts) != 1 else parts[0]["text"]
            else:
                m["content"] = parts
        elif c is None:
            m["content"] = ""
        if role == "assistant":
            tcs = m.get("tool_calls") or None
            if tcs:
                fixed = []
                for call in tcs:
                    call = json.loads(json.dumps(call))
                    fn = call.setdefault("function", {})
                    a = fn.get("arguments", {})
                    if isinstance(a, str):
                        try:
                            a = json.loads(a) if a.strip() else {}
                        except Exception:  # noqa: BLE001
                            raise BadRequest("assistant tool_calls[].function.arguments must be a JSON object") from None
                    if not isinstance(a, dict):
                        raise BadRequest("assistant tool_calls[].function.arguments must be a JSON object")
                    fn["arguments"] = a
                    fixed.append(call)
                m["tool_calls"] = fixed
            else:
                m.pop("tool_calls", None)
            if m.get("reasoning_content") is None and m.get("reasoning") is not None:
                m["reasoning_content"] = m.pop("reasoning")
            if not m.get("reasoning_content"):
                r = memo.get(m.get("content"), tcs)
                if r:
                    m["reasoning_content"] = r
        if role == "tool" and not isinstance(m.get("content"), (str, list)):
            m["content"] = json.dumps(m.get("content"), ensure_ascii=False)
        out.append(m)
    return out, images


def resolve_effort(body: dict) -> str | None:
    eff = body.get("reasoning_effort")
    if eff is None and isinstance(body.get("reasoning"), dict):
        eff = body["reasoning"].get("effort")
    kw = body.get("chat_template_kwargs") or {}
    if eff is None:
        eff = kw.get("reasoning_effort")
    if eff is None and kw.get("enable_thinking") is False:
        eff = "off"
    if eff is None:
        return None
    if str(eff).lower() not in EFFORT_MAP:
        raise BadRequest(f"reasoning_effort {eff!r}: use one of {sorted(EFFORT_MAP)}")
    return EFFORT_MAP[str(eff).lower()]


def apply_tool_choice(msgs: list[dict], tools: list | None, choice: Any) -> list | None:
    """tool_choice through the model's own format only: none = tools not rendered; auto (default) = rendered;
    required / a named function = rendered plus a system instruction (the template has no forcing control)."""
    if not tools or choice in (None, "auto"):
        return tools
    if choice == "none":
        return None
    if choice == "required":
        msgs.append({"role": "system", "content": "You must call one of the provided functions now."})
        return tools
    if isinstance(choice, dict) and (choice.get("function") or {}).get("name"):
        name = choice["function"]["name"]
        sel = [t for t in tools if (t.get("function", t) or {}).get("name") == name]
        if not sel:
            raise BadRequest(f"tool_choice names unknown function {name!r}")
        msgs.append({"role": "system", "content": f"You must call the function `{name}` now."})
        return sel
    raise BadRequest("tool_choice must be none | auto | required | {type: function, function: {name}}")


class Prompt:
    def __init__(self, ids: list[int], snaps: list[int], thinking: bool, images: list[str], effort: str | None):
        self.ids, self.snaps, self.thinking, self.images, self.effort = ids, snaps, thinking, images, effort


def build_prompt(tok, body: dict, memo: ReasoningMemo, vision: bool) -> tuple[Prompt, list | None]:
    msgs, images = normalize_messages(body["messages"], memo, vision)
    tools = body.get("tools") or None
    if tools is not None and not isinstance(tools, list):
        raise BadRequest("tools must be a list")
    tools = apply_tool_choice(msgs, tools, body.get("tool_choice"))
    effort = resolve_effort(body)
    try:
        segs = tok.render_segments(msgs, tools, effort)
    except ValueError as e:
        raise BadRequest(str(e)) from None
    ids: list[int] = []
    snaps: list[int] = []
    sys_end, in_head = 0, True
    last_user = None
    for s in segs:
        t = tok.tokenize_segment(s.text, allow_special=s.allow_special)
        if s.text.startswith("<|im_start|>") and not s.tag.startswith("sys/"):
            in_head = False
        if s.tag == "user/role" and s.text.startswith("<|im_start|>"):
            last_user = len(ids)
        ids += t
        if in_head and s.tag == "sys/role" and s.text.startswith("<|im_end|>"):
            sys_end = len(ids)  # end of the leading system blocks (effort line, tools, system prompt)
    if sys_end:
        snaps.append(sys_end)  # shared by every chat with the same system prompt / tools / effort
    if last_user:
        snaps.append(last_user)  # start of the last user turn: an edited last message rewinds here
    thinking = (effort or "high") != "off"
    return Prompt(ids, sorted(set(p for p in snaps if 0 < p < len(ids))), thinking, images, effort), tools


# ---------------------------------------------------------------------------------------------------------
# Engine process
# ---------------------------------------------------------------------------------------------------------
class EngineDied(RuntimeError):
    pass


class Engine:
    def __init__(self, cmd: list[str], env: dict[str, str], log_path: Path | None):
        self.cmd, self.env, self.log_path = cmd, env, log_path
        self.proc: subprocess.Popen | None = None
        self.ready = threading.Event()
        self.info: dict[str, Any] = {}
        self.dead = False
        self.queues: dict[int, asyncio.Queue] = {}
        self.ctl: asyncio.Queue | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self._ids = 0
        self._wlock = threading.Lock()

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.ctl = asyncio.Queue()
        err = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(self.cmd, env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                     bufsize=0, cwd=ROOT)
        threading.Thread(target=self._read_out, daemon=True).start()

    def _read_out(self) -> None:
        assert self.proc and self.proc.stdout and self.loop
        for raw in iter(self.proc.stdout.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip("\n")
            if line.startswith("READY "):
                self.info = json.loads(line[6:])
                self.ready.set()
                continue
            if line.startswith(("STATS ", "OK ")):
                self.loop.call_soon_threadsafe(self.ctl.put_nowait, line)
                continue
            parts = line.split(" ", 2)
            if len(parts) < 2 or parts[0] not in ("PRE", "PROG", "TOK", "END", "ERR"):
                continue
            try:
                rid = int(parts[1])
            except ValueError:
                continue
            q = self.queues.get(rid)
            if q is not None:
                self.loop.call_soon_threadsafe(q.put_nowait, line)
            elif parts[0] == "ERR" and rid == 0:
                for q in list(self.queues.values()):
                    self.loop.call_soon_threadsafe(q.put_nowait, line)
        self.dead = True
        rc = self.proc.wait()
        print(f"[server] engine exited with code {rc}", file=sys.stderr, flush=True)
        for q in list(self.queues.values()):
            self.loop.call_soon_threadsafe(q.put_nowait, "DEAD")
        self.loop.call_soon_threadsafe(self.ctl.put_nowait, "DEAD")

    def write(self, line: str) -> None:
        if self.dead or not self.proc or not self.proc.stdin:
            raise EngineDied("engine is not running")
        with self._wlock:
            try:
                self.proc.stdin.write((line + "\n").encode())
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError) as e:
                raise EngineDied(str(e)) from e

    def new_request(self) -> tuple[int, asyncio.Queue]:
        self._ids += 1
        q: asyncio.Queue = asyncio.Queue()
        self.queues[self._ids] = q
        return self._ids, q

    def close_request(self, rid: int) -> None:
        self.queues.pop(rid, None)

    async def control(self, cmd: str, timeout: float = 120.0) -> str:
        self.write(cmd)
        m = await asyncio.wait_for(self.ctl.get(), timeout)
        if m == "DEAD":
            raise EngineDied("engine died")
        return m

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self.write("QUIT")
                self.proc.wait(timeout=60)
            except Exception:  # noqa: BLE001
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=20)
                except Exception:  # noqa: BLE001
                    self.proc.kill()


class TempGate:
    """GPU temperature (read-only rocm-smi, GPU 0) polled at most every 5 s; new requests wait while >= limit."""

    def __init__(self, limit: float):
        self.limit, self.at, self.val = limit, 0.0, 0.0

    def current(self) -> float:
        if time.time() - self.at < 5.0:
            return self.val
        self.at = time.time()
        try:
            out = subprocess.run(["rocm-smi", "-d", "0", "--showtemp", "--json"], capture_output=True, text=True,
                                 timeout=10).stdout
            temps: list[float] = []

            def walk(o):
                if isinstance(o, dict):
                    for k, v in o.items():
                        if re.search(r"Temperature.*\(C\)", str(k)):
                            try:
                                temps.append(float(v))
                            except (TypeError, ValueError):
                                pass
                        else:
                            walk(v)
            walk(json.loads(out))
            self.val = max(temps) if temps else 0.0
        except Exception:  # noqa: BLE001
            self.val = 0.0
        return self.val


# ---------------------------------------------------------------------------------------------------------
# Vision (CPU sidecar, --vision): run only while the engine is idle (the request holds the engine lock) and only
# when MemAvailable leaves the sidecar's measured peak (3.6 GiB) + the 2 GiB reserve + a margin.
# ---------------------------------------------------------------------------------------------------------
SIDECAR_NEED_GIB = 3.6 + 2.0 + 0.5


def run_sidecar(args, ids: list[int], image: str, workdir: Path) -> tuple[list[int], Path]:
    if mem_available_gib() < SIDECAR_NEED_GIB:
        raise BadRequest(f"vision sidecar refused: MemAvailable {mem_available_gib():.2f} GiB < {SIDECAR_NEED_GIB} GiB "
                         "(sidecar peak 3.6 GiB + 2 GiB reserve + margin)")
    img = workdir / "image"
    if image.startswith("data:"):
        import base64

        img.write_bytes(base64.b64decode(image.split(",", 1)[1]))
    elif image.startswith("file://") or os.path.isfile(image):
        p = image[7:] if image.startswith("file://") else image
        img.write_bytes(Path(p).read_bytes())
    else:
        raise BadRequest("image_url: only data: URLs and local file paths are supported (no network access)")
    (workdir / "in.ids").write_text(" ".join(map(str, ids)) + "\n")
    cmd = [sys.executable, str(ROOT / "scripts/vision_sidecar.py"), str(img), "", str(workdir), "--ids",
           str(workdir / "in.ids"), "--threads", str(args.vision_threads)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=ROOT)
    if r.returncode != 0:
        raise BadRequest("vision sidecar failed: " + (r.stderr or r.stdout)[-400:])
    for ln in r.stdout.splitlines():
        if ln.startswith(("[sidecar]", "[memguard]")):
            print(ln, file=sys.stderr, flush=True)
    print(f"[server] MemAvailable after the sidecar {mem_available_gib():.2f} GiB", file=sys.stderr, flush=True)
    out_ids = [int(x) for x in (workdir / "prompt.ids").read_text().split()]
    return out_ids, workdir / "mm.bin"


# ---------------------------------------------------------------------------------------------------------
# The HTTP app
# ---------------------------------------------------------------------------------------------------------
def create_app(args: argparse.Namespace):
    tok = qwen4_tok.get()
    memo = ReasoningMemo()
    temp = TempGate(args.max_temp)
    st: dict[str, Any] = {"lock": None, "engine": None, "served": 0, "busy": False, "queued": 0, "watch": None,
                          "stopping": False}

    async def _startup() -> None:
        st["lock"] = asyncio.Lock()
        env = dict(os.environ, HIP_VISIBLE_DEVICES="0", SAFE_TIMEOUT="0")  # no hard timeout; thermal governor kept
        eng = Engine(build_engine_cmd(args), env, Path(args.engine_log) if args.engine_log else None)
        eng.start(asyncio.get_running_loop())
        st["engine"] = eng
        print(f"[server] engine cmd: {' '.join(eng.cmd)}", file=sys.stderr, flush=True)

        async def watch() -> None:
            while not eng.ready.is_set():
                if eng.dead and not st["stopping"]:
                    print("[server] engine died while loading", file=sys.stderr, flush=True)
                    os._exit(1)
                await asyncio.sleep(0.5)
            print(f"[server] engine ready: {eng.info}; server RSS {rss_mib():.0f} MiB", file=sys.stderr, flush=True)
            while not eng.dead:
                await asyncio.sleep(1.0)
            if not st["stopping"]:
                os._exit(1)
        st["watch"] = asyncio.create_task(watch())

    async def _shutdown() -> None:
        st["stopping"] = True
        w = st["watch"]
        if w is not None and not w.done():
            w.cancel()
        if st["engine"]:
            st["engine"].stop()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await _startup()
        try:
            yield
        finally:
            await _shutdown()

    app = FastAPI(title="quasar-gfx1200", lifespan=lifespan)
    app.state.quasar = st

    def err(status: int, msg: str, typ: str = "invalid_request_error", code: str | None = None):
        return JSONResponse({"error": {"message": msg, "type": typ, "param": None, "code": code}}, status_code=status)

    @app.get("/health")
    async def health():
        eng: Engine | None = st["engine"]
        ok = bool(eng and eng.ready.is_set() and not eng.dead)
        body = {"status": "ok" if ok else ("error" if eng and eng.dead else "loading"), "busy": st["busy"],
                "queued": st["queued"], "served": st["served"], "gpu_temp_c": temp.val,
                "server_rss_mib": round(rss_mib(), 1), "engine": eng.info if eng else {}}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": args.served_model_name, "object": "model", "created": int(time.time()),
                                            "owned_by": "quasar-gfx1200", "context_length": args.max_ctx,
                                            "max_model_len": args.max_ctx}]}

    @app.get("/stats")
    async def stats():
        eng: Engine = st["engine"]
        if not eng.ready.is_set():
            return err(503, "model is still loading", "server_error")
        async with st["lock"]:
            line = await eng.control("STATS")
        d = json.loads(line[6:])
        d["server_rss_mib"] = round(rss_mib(), 1)
        return d

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        eng: Engine = st["engine"]
        if not eng.ready.is_set():
            return err(503, "model is still loading", "server_error")
        if eng.dead:
            return err(500, "engine process died", "server_error")
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return err(400, "invalid JSON body")
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            return err(400, "`messages` must be a non-empty list")
        if int(body.get("n") or 1) != 1:
            return err(400, "only n = 1 is supported")
        if body.get("logprobs") or body.get("top_logprobs"):
            return err(400, "logprobs are not supported")
        for k, neutral in (("presence_penalty", 0.0), ("frequency_penalty", 0.0), ("repetition_penalty", 1.0)):
            if body.get(k) is not None and float(body[k]) != neutral:
                return err(400, f"{k} is not supported (the model card recommends none); send {neutral} or omit it")
        try:
            prompt, tools = build_prompt(tok, body, memo, args.vision)
        except BadRequest as e:
            return err(400, str(e))
        except Exception as e:  # noqa: BLE001
            return err(400, f"cannot encode the conversation: {e}")
        if len(prompt.images) > 1:
            return err(400, "at most one image per request")
        n = len(prompt.ids)
        if n > args.max_ctx:
            return err(400, f"This model's maximum context length is {args.max_ctx} tokens. However, your messages "
                            f"resulted in {n} tokens.", code="context_length_exceeded")
        mt = body.get("max_completion_tokens") or body.get("max_tokens") or args.default_max_tokens
        try:
            mt = int(mt)
        except (TypeError, ValueError):
            return err(400, "max_tokens must be an integer")
        if mt < 1:
            return err(400, "max_tokens must be >= 1")
        stop = body.get("stop") or []
        stop = [stop] if isinstance(stop, str) else list(stop)
        try:
            params = dict(
                temperature=float(body["temperature"]) if body.get("temperature") is not None else args.default_temperature,
                top_p=float(body["top_p"]) if body.get("top_p") is not None else args.default_top_p,
                top_k=max(0, int(body["top_k"])) if body.get("top_k") is not None else args.default_top_k,
                seed=int(body["seed"]) & ((1 << 63) - 1) if body.get("seed") is not None else secrets.randbits(31),
                max_tokens=mt, spec=str(body.get("spec") or "default"),
                reuse=body.get("prefix_reuse", True) is not False)
        except (TypeError, ValueError) as e:
            return err(400, f"bad sampling parameter: {e}")
        if params["temperature"] < 0 or not (0 < params["top_p"] <= 1):
            return err(400, "temperature must be >= 0 and top_p in (0, 1]")
        stream = bool(body.get("stream"))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        job = Job(eng, tok, memo, prompt, tools, params, stop, args, st, temp)
        model_name = body.get("model") or args.served_model_name
        if stream:
            return StreamingResponse(job.sse(request, model_name, include_usage), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        res = await job.collect(request)
        if res is None:
            return JSONResponse({}, status_code=499)
        if res.get("error"):
            if res.get("bad_request"):
                return err(400, res["error"])
            return err(500, res["error"], "server_error")
        return JSONResponse(job.final_body(model_name))

    return app


class Job:
    """One chat completion: waits for the engine (FIFO), runs, parses the token stream, always leaves the engine idle."""

    def __init__(self, eng: Engine, tok, memo: ReasoningMemo, prompt: Prompt, tools, params: dict, stop: list[str],
                 args: argparse.Namespace, st: dict, temp: TempGate):
        self.eng, self.tok, self.memo, self.prompt, self.tools, self.params, self.stop = (
            eng, tok, memo, prompt, tools, params, stop)
        self.args, self.st, self.temp = args, st, temp
        self.id = "chatcmpl-" + uuid.uuid4().hex[:24]
        self.created = int(time.time())
        self.reasoning, self.content, self.tool_calls = "", "", []  # type: ignore[var-annotated]
        self.info: dict[str, Any] = {}
        self.finish = "stop"

    async def run(self, request) -> AsyncIterator[tuple[str, Any]]:
        lock: asyncio.Lock = self.st["lock"]
        t_req = time.time()
        # FIFO wait for the engine; keep-alive while queued
        self.st["queued"] += 1
        acq = asyncio.ensure_future(lock.acquire())
        try:
            while True:
                done, _ = await asyncio.wait({acq}, timeout=self.args.sse_keepalive)
                if done:
                    break
                if await request.is_disconnected():
                    acq.cancel()
                    self.finish = "cancelled"
                    return
                yield ("ping", None)
        except BaseException:
            acq.cancel()
            if acq.done() and not acq.cancelled():
                lock.release()
            raise
        finally:
            self.st["queued"] -= 1
        rid, done_flag = -1, False
        tmpdir = None
        try:
            while self.temp.current() >= self.args.max_temp:  # thermal gate before starting new work
                yield ("ping", None)
                await asyncio.sleep(5)
            if await request.is_disconnected():
                self.finish = "cancelled"
                return
            self.st["busy"] = True
            ids, mm = self.prompt.ids, None
            if self.prompt.images:
                tmpdir = tempfile.mkdtemp(prefix="qvision_", dir=str(ROOT / "logs"))
                try:
                    ids, mm = await asyncio.get_running_loop().run_in_executor(
                        None, run_sidecar, self.args, ids, self.prompt.images[0], Path(tmpdir))
                except BadRequest as e:
                    self.info.update(error=str(e), bad_request=True)
                    yield ("error", str(e))
                    return
                if len(ids) > self.args.max_ctx:
                    self.info.update(error=f"prompt with image is {len(ids)} tokens > context {self.args.max_ctx}",
                                     bad_request=True)
                    yield ("error", self.info["error"])
                    return
            self.info["prompt"] = len(ids)
            rid, q = self.eng.new_request()
            p = self.params
            f = [f"GEN {rid}", f"max={p['max_tokens']}", f"temp={p['temperature']}", f"top_p={p['top_p']}",
                 f"top_k={p['top_k']}", f"seed={p['seed']}", "stop=" + ",".join(map(str, STOP_IDS)), f"spec={p['spec']}",
                 "reuse=" + ("1" if p["reuse"] else "0")]
            if self.prompt.snaps and not mm:
                f.append("snap=" + ",".join(map(str, self.prompt.snaps)))
            if mm:
                f.append(f"mm={mm}")
            f.append("ids=" + ",".join(map(str, ids)))
            self.eng.write(" ".join(f))
            parser = TurnParser(self.tok, self.prompt.thinking, self.tools)
            stopper = StopFilter(self.stop)
            cancel_sent = False
            n_tok, t_first, last_tok = 0, None, None
            reason = None
            t_quiet = time.time()

            def cancel():
                nonlocal cancel_sent
                if not cancel_sent:
                    cancel_sent = True
                    try:
                        self.eng.write(f"CANCEL {rid}")
                    except EngineDied:
                        pass

            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    if not cancel_sent and await request.is_disconnected():
                        cancel()
                        reason = "client_disconnected"
                    elif 0 < self.args.sse_keepalive <= time.time() - t_quiet:
                        t_quiet = time.time()
                        yield ("ping", None)
                    continue
                if msg == "DEAD":
                    raise EngineDied("engine died")
                fs = msg.split(" ", 2)
                kind = fs[0]
                if kind == "PROG":
                    if time.time() - t_quiet >= self.args.sse_keepalive:
                        t_quiet = time.time()
                        yield ("ping", None)
                    continue
                t_quiet = time.time()
                if kind == "PRE":
                    self.info.update(pre=json.loads(fs[2]))
                elif kind == "TOK":
                    toks = [int(x) for x in msg.split()[2:]]
                    if t_first is None:
                        t_first = time.time()
                    n_tok += len(toks)
                    last_tok = toks[-1] if toks else last_tok
                    if cancel_sent:
                        continue
                    for ev in parser.feed(toks):
                        if ev[0] == "content":
                            txt = stopper.push(ev[1])
                            if txt:
                                self.content += txt
                                yield ("content", txt)
                            if stopper.hit:
                                reason = "stop_string"
                                cancel()
                                break
                        elif ev[0] == "reasoning":
                            self.reasoning += ev[1]
                            yield ev
                        else:
                            self.tool_calls.append(ev[1])
                            yield ev
                    if parser.finished and not cancel_sent and last_tok not in STOP_IDS:
                        cancel()  # `<|im_start|>` inside the answer: the turn is over
                        reason = reason or "turn_end"
                elif kind == "END":
                    done_flag = True
                    end = json.loads(fs[2])
                    if not stopper.hit and not cancel_sent:
                        for ev in parser.close():
                            if ev[0] == "content":
                                txt = stopper.push(ev[1])
                                if txt:
                                    self.content += txt
                                    yield ("content", txt)
                            elif ev[0] == "reasoning":
                                self.reasoning += ev[1]
                                yield ev
                        tail = stopper.flush()
                        if tail:
                            self.content += tail
                            yield ("content", tail)
                    self.info.update(end=end, gen_tokens=n_tok - (1 if last_tok in STOP_IDS else 0))
                    er = end.get("reason")
                    if reason == "client_disconnected":
                        self.finish = "cancelled"
                    elif reason in ("stop_string", "turn_end"):
                        self.finish = "tool_calls" if self.tool_calls else "stop"
                    elif er == "length":
                        self.finish = "length"
                    elif self.tool_calls:
                        self.finish = "tool_calls"
                    else:
                        self.finish = "stop"
                    self.info.update(ttft_s=(t_first - t_req) if t_first else None, total_s=time.time() - t_req)
                    break
                elif kind == "ERR":
                    done_flag = True
                    m = fs[2] if len(fs) > 2 else msg
                    self.info["error"] = m
                    if "context_length_exceeded" in m:
                        self.info["bad_request"] = True
                    yield ("error", m)
                    break
        except EngineDied as e:
            self.info["error"] = str(e)
            yield ("error", str(e))
        finally:
            if not done_flag and self.finish == "stop" and rid >= 0:
                self.finish = "cancelled"
            if self.reasoning and (self.content or self.tool_calls) and self.finish != "cancelled":
                self.memo.put(self.content, self.tool_calls, self.reasoning)
            self.st["served"] += 1
            self.log()
            if tmpdir:
                import shutil

                shutil.rmtree(tmpdir, ignore_errors=True)
            asyncio.get_running_loop().create_task(self._release(rid, done_flag, lock))

    async def _release(self, rid: int, done: bool, lock: asyncio.Lock) -> None:
        try:
            if rid >= 0 and not done and not self.eng.dead:
                try:
                    self.eng.write(f"CANCEL {rid}")
                    q2 = self.eng.queues.get(rid)
                    deadline = time.time() + 600
                    while q2 is not None and time.time() < deadline:
                        try:
                            m = await asyncio.wait_for(q2.get(), timeout=1.0)
                        except asyncio.TimeoutError:
                            continue
                        if m == "DEAD" or m.startswith(("END", "ERR")):
                            break
                except Exception:  # noqa: BLE001
                    pass
        finally:
            if rid >= 0:
                self.eng.close_request(rid)
            self.st["busy"] = False
            lock.release()

    def log(self) -> None:
        i = self.info
        pre, end = i.get("pre", {}), i.get("end", {})
        print(f"[req {self.id[-6:]}] prompt={i.get('prompt', len(self.prompt.ids))} reused={pre.get('start', 0)} "
              f"({pre.get('src', '?')}) prefill={pre.get('prefill_ms', 0) / 1e3:.2f}s ttft={(i.get('ttft_s') or 0):.2f}s "
              f"gen={i.get('gen_tokens', 0)} decode={end.get('decode_tps', 0):.1f} tok/s spec={end.get('spec', '?')} "
              f"finish={self.finish}" + (f" error={i['error']}" if i.get("error") else ""), file=sys.stderr, flush=True)

    def usage(self) -> dict:
        i = self.info
        n = int(i.get("prompt", len(self.prompt.ids)))
        g = int(i.get("gen_tokens", 0))
        cached = int(i.get("pre", {}).get("start", 0))
        return {"prompt_tokens": n, "completion_tokens": g, "total_tokens": n + g,
                "prompt_tokens_details": {"cached_tokens": cached},
                "completion_tokens_details": {"reasoning_tokens": len(self.tok.encode_text(self.reasoning)) if self.reasoning else 0}}

    def timings(self) -> dict:
        i = self.info
        pre, end = i.get("pre", {}), i.get("end", {})
        prompt_n = int(pre.get("prefilled", 0))
        prompt_ms = float(pre.get("prefill_ms", 0.0)) + float(pre.get("reuse_ms", 0.0))
        pred_n = max(0, int(i.get("gen_tokens", 0)))  # completion tokens (the stop token not counted)
        pred_ms = float(end.get("decode_ms", 0.0))
        return {"cache_n": int(pre.get("start", 0)), "cache_src": pre.get("src"),
                "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 3),
                "prompt_per_second": round(prompt_n * 1e3 / prompt_ms, 2) if prompt_n and prompt_ms > 0 else 0.0,
                "predicted_n": pred_n, "predicted_ms": round(pred_ms, 3),
                "predicted_per_second": round(float(end.get("decode_tps", 0.0)), 2),
                "ttft_ms": round(1e3 * i["ttft_s"], 1) if i.get("ttft_s") else None,
                "spec": end.get("spec"), "spec_emitted_per_step": end.get("emitted_per_step"),
                "max_tokens_effective": end.get("max_new")}

    async def collect(self, request) -> dict | None:
        e = None
        async for kind, val in self.run(request):
            if kind == "error":
                e = val
        if e:
            return {"error": e, "bad_request": bool(self.info.get("bad_request"))}
        if self.finish == "cancelled":
            return None
        return {}

    def final_body(self, model: str) -> dict:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content if (self.content or not self.tool_calls) else None}
        if self.reasoning:
            msg["reasoning_content"] = self.reasoning
        if self.tool_calls:
            msg["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in self.tool_calls]
        return {"id": self.id, "object": "chat.completion", "created": self.created, "model": model,
                "choices": [{"index": 0, "message": msg, "finish_reason": self.finish}], "usage": self.usage(),
                "timings": self.timings()}

    async def sse(self, request, model: str, include_usage: bool) -> AsyncIterator[str]:
        def chunk(delta: dict | None, finish: str | None = None, usage: dict | None = None, timings: dict | None = None):
            o: dict[str, Any] = {"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": model,
                                 "choices": [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage is not None:
                o["usage"] = usage
            if timings is not None:
                o["timings"] = timings
            return "data: " + json.dumps(o, ensure_ascii=False) + "\n\n"

        yield chunk({"role": "assistant", "content": ""})
        errored = False
        try:
            async for kind, val in self.run(request):
                if kind == "content":
                    yield chunk({"content": val})
                elif kind == "reasoning":
                    yield chunk({"reasoning_content": val})
                elif kind == "tool_call":
                    yield chunk({"tool_calls": [val]})
                elif kind == "ping":
                    yield ": keep-alive\n\n"
                elif kind == "error":
                    errored = True
                    yield "data: " + json.dumps({"error": {"message": val, "type": "server_error"}}) + "\n\n"
        except (asyncio.CancelledError, GeneratorExit):
            raise
        if not errored:
            yield chunk({}, self.finish, timings=self.timings())
            if include_usage:
                yield chunk(None, None, self.usage(), self.timings())
        yield "data: [DONE]\n\n"


def build_engine_cmd(a: argparse.Namespace) -> list[str]:
    cmd = [str(ROOT / "scripts/safe_run.sh"), str(ROOT / a.binary), "--serve", "--max-ctx", str(a.max_ctx),
           "--spec", a.spec, "--serve-checkpoints", str(a.checkpoints)]
    if a.prefix_bank:
        cmd += ["--prefix-bank", a.prefix_bank]
    if a.vision:
        cmd += ["--host-extra-mib", str(int(SIDECAR_NEED_GIB * 1024))]
    return cmd + list(a.engine_arg or [])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--binary", default="build/quasar")
    ap.add_argument("--served-model-name", default="qwen4-35b-a3b-uncensored-nvfp4")
    ap.add_argument("--max-ctx", type=int, default=262144, help="context limit (<= 1048576)")
    ap.add_argument("--spec", default="dflash2", help="off | pld | dflash2 | mtp | dflash2+pld | mtp+pld (server default "
                                                       "and the model drafter loaded; output is identical for all)")
    ap.add_argument("--checkpoints", type=int, default=6, help="in-memory checkpoint slots (~75 MiB pinned each)")
    ap.add_argument("--prefix-bank", default="", help="directory of the NVMe prefix bank (off when empty)")
    ap.add_argument("--vision", action="store_true", help="image inputs through the CPU vision sidecar (see README)")
    ap.add_argument("--vision-threads", type=int, default=8)
    ap.add_argument("--default-temperature", type=float, default=1.0)  # model card / generation_config.json
    ap.add_argument("--default-top-p", type=float, default=0.95)
    ap.add_argument("--default-top-k", type=int, default=20)
    ap.add_argument("--default-max-tokens", type=int, default=8192)
    ap.add_argument("--sse-keepalive", type=float, default=10.0)
    ap.add_argument("--max-temp", type=float, default=float(os.environ.get("SAFE_MAX_TEMP", "88")))
    ap.add_argument("--engine-log", default=str(ROOT / "logs/server_engine.log"))
    ap.add_argument("--engine-arg", action="append", help="extra argument for `quasar --serve` (repeatable)")
    a = ap.parse_args(argv)
    if not (1 <= a.max_ctx <= 1048576) or a.max_ctx % 4:
        ap.error("--max-ctx must be a multiple of 4 in [4, 1048576]")
    return a


def main() -> int:
    import uvicorn

    args = parse_args()
    if not (ROOT / args.binary).exists():
        print(f"{args.binary} missing: scripts/build.sh", file=sys.stderr)
        return 2
    Path(args.engine_log).parent.mkdir(parents=True, exist_ok=True)
    app = create_app(args)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", timeout_keep_alive=300)
    return 0


if __name__ == "__main__":
    sys.exit(main())
