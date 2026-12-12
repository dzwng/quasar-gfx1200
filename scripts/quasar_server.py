#!/usr/bin/env python3
"""OpenAI-compatible HTTP server for quasar-gfx1200 (Phase 6).

    scripts/serve.sh [--max-ctx 262144] [--spec mtp+pld] [--port 8080] [--host 127.0.0.1] [--no-vision]

Design (inherited from inkling-gfx1200 scripts/inkling_server.py, lossy parts excluded): this process owns the
tokenizer, the chat encoding and HTTP; the GPU lives in ONE persistent child `scripts/safe_run.sh build/quasar
--serve ...` (load once, thermal governor, no timeout) driven by the line protocol of src/serve.hpp. Requests are
served one at a time (FIFO; queued streams get `: keep-alive` comments). The engine keeps the live state plus
in-memory checkpoints and reuses the longest EXACT token prefix (bit-identical to a cold run; never approximate).

Tokenisation / chat format: the model's own Qwen4 encoder (`$MODEL/encoding_qwen4.py`, tiktoken BPE;
scripts/qwen4_tok.py, verified id-for-id by scripts/check_tok.py): protocol delimiters are control tokens, message
text never is (anti-injection).

    GET  /health   GET /v1/models   GET /stats (engine STATS, waits for idle)
    GET  /ui (control panel)   GET /api/status (telemetry, never waits for the engine)
    POST /api/config {settings..., "restart": bool}   POST /api/restart   POST /api/stop   POST /api/start
    POST /api/prefix_bank/clear
    POST /v1/chat/completions: messages (system|developer|user|assistant|tool; text parts; image parts with --vision),
      stream, stream_options.include_usage, temperature, top_p, top_k, seed, max_tokens | max_completion_tokens,
      stop (strings), tools, tool_choice (auto|none|required|{function}), reasoning_effort | reasoning.effort |
      chat_template_kwargs.{reasoning_effort, enable_thinking}; quasar extensions: spec (off|pld|<drafter>[+pld]),
      prefix_reuse (false = cold prefill; for TTFT comparisons)

reasoning_effort -> the model's own control (system line "Reasoning effort is set to X."):
  none | minimal | off -> off (empty think block prefilled), low -> low, medium | high -> high, xhigh -> xhigh;
  absent -> the server's default_effort (default high = the template default, the same tokens). Output: `<think>` reasoning `</think>` content [tool calls] `<|im_end|>` is
  split into `reasoning_content`, `content` and `tool_calls` (streaming deltas too).

Refused with HTTP 400 rather than silently changed: a prompt longer than the context (context_length_exceeded),
n != 1, logprobs, more than one image. presence/frequency/repetition penalties != neutral (not in the model card)
are dropped with a warning (log + `X-Quasar-Warning` header) while ignore_unsupported_penalties is on (default; Open
WebUI sends them), refused with 400 when it is off. Sampling is never changed by them.

Images (--vision, default on): the request alone runs with spec pld (off when its mode is off; the model drafters
assume text positions, B5.5), cold, without prefix-bank lookup or save. Text requests keep the full server mode
(e.g. mtp+pld + prefix bank); the first one after an image resets and may restore from the bank.

Settings: built-in defaults < logs/server_ui_config.json (written by /api/config) < explicit command-line flags.

Models: `model` is an engine setting (a checkpoint directory; /ui lists the Qwen4 checkpoints in --models-root, by
default the parent of $MODEL). The engine, the tokenizer and the vision sidecar follow the model the engine runs.
The prefix bank keeps one subdirectory per model (`<prefix_bank_path>/<model dir name>/`): its node headers check
the geometry only, which two fine-tunes of one architecture share, so a shared bank would restore the KV of the
wrong weights. POST /api/stop frees the GPU (the server stays up, requests get 503); /api/start or a restart
starts it again.
"""
from __future__ import annotations

import argparse
import asyncio
import ipaddress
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
UI_HTML = ROOT / "scripts/quasar_ui.html"
sys.path.insert(0, str(ROOT / "scripts"))
import qwen4_tok  # noqa: E402

DEFAULT_MODEL = str(Path(qwen4_tok.MODEL).expanduser().resolve())  # $MODEL or the built-in default
MODELS_ROOT = str(Path(DEFAULT_MODEL).parent)  # --models-root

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


def meminfo_gib() -> dict[str, float]:
    d: dict[str, float] = {}
    try:
        for ln in open("/proc/meminfo"):
            k, v = ln.split(":", 1)
            d[k] = int(v.split()[0]) / 1048576.0
    except (OSError, ValueError):
        pass
    return d


def proc_rss_gib(pid: int) -> float:
    try:
        for ln in open(f"/proc/{pid}/status"):
            if ln.startswith("VmRSS:"):
                return int(ln.split()[1]) / 1048576.0
    except OSError:
        pass
    return 0.0


def descendant_named(pid: int, name: str) -> int | None:
    """The first descendant process of `pid` whose comm is `name` (the engine runs under safe_run.sh / timeout)."""
    todo = [pid]
    seen = set()
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        try:
            if p != pid and open(f"/proc/{p}/comm").read().strip() == name:
                return p
            for t in os.listdir(f"/proc/{p}/task"):
                try:
                    todo += [int(x) for x in open(f"/proc/{p}/task/{t}/children").read().split()]
                except OSError:
                    pass
        except OSError:
            continue
    return None


class GpuSysfs:
    """GPU 0 (the RX 9060 XT: the amdgpu card with the largest VRAM) read from sysfs; read-only, no subprocess."""

    def __init__(self):
        self.dev: Path | None = None
        best = 0
        for c in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
            d = c / "device"
            try:
                if (d / "vendor").read_text().strip() != "0x1002" or "-" in c.name:
                    continue
                tot = int((d / "mem_info_vram_total").read_text())
            except (OSError, ValueError):
                continue
            if tot > best:
                best, self.dev = tot, d

    def read(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.dev is None:
            return out
        try:
            out["vram_used_mib"] = round(int((self.dev / "mem_info_vram_used").read_text()) / 1048576.0, 1)
            out["vram_total_mib"] = round(int((self.dev / "mem_info_vram_total").read_text()) / 1048576.0, 1)
        except (OSError, ValueError):
            pass
        for lab in self.dev.glob("hwmon/hwmon*/temp*_label"):
            try:
                name = lab.read_text().strip()
                out[f"{name}_c"] = int(Path(str(lab)[:-len("_label")] + "_input").read_text()) / 1000.0
            except (OSError, ValueError):
                pass
        return out


def dir_usage(path: Path) -> tuple[float, int]:
    """(GiB on disk, file count) of the files directly in `path` (the prefix bank is flat)."""
    tot, n = 0, 0
    try:
        for e in os.scandir(path):
            if e.is_file(follow_symlinks=False):
                tot += e.stat(follow_symlinks=False).st_blocks * 512
                n += 1
    except OSError:
        pass
    return tot / 1073741824.0, n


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


def build_prompt(tok, body: dict, memo: ReasoningMemo, vision: bool,
                 default_effort: str | None = None) -> tuple[Prompt, list | None]:
    msgs, images = normalize_messages(body["messages"], memo, vision)
    tools = body.get("tools") or None
    if tools is not None and not isinstance(tools, list):
        raise BadRequest("tools must be a list")
    tools = apply_tool_choice(msgs, tools, body.get("tool_choice"))
    effort = resolve_effort(body)
    if effort is None:
        effort = default_effort  # None / "high" = the template default (identical tokens)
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
        self.intentional = False  # stopped on purpose (restart / shutdown): not an error
        self.reported = False
        self.rc: int | None = None
        self.t_start = time.time()
        self._qpid: int | None = None

    def engine_pid(self) -> int | None:
        """pid of the `quasar` process itself (the child is scripts/safe_run.sh)."""
        if self._qpid and os.path.exists(f"/proc/{self._qpid}"):
            return self._qpid
        self._qpid = descendant_named(self.proc.pid, "quasar") if self.proc and self.proc.poll() is None else None
        return self._qpid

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
        rc = self.proc.wait()
        self.rc = rc
        self.dead = True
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
# when MemAvailable leaves the sidecar's peak + the engine's 2 GiB host reserve untouched.
#   SIDECAR_PEAK_GIB: measured server-path peak RSS 2.55-2.84 GiB at the 448x448 pixel cap (docs/phase6_report.md
#   §4.5, logs/p7/ui/e2e; the 3.56 GiB Phase-5 figure is the --validate path, which also runs transformers) + margin.
#   With --vision the engine's automatic warm-tier cap leaves SIDECAR_PEAK_GIB as extra headroom (--host-extra-mib):
#   the engine already keeps its own 2 GiB reserve out of the warm tier, so the reserve is not counted twice.
# ---------------------------------------------------------------------------------------------------------
SIDECAR_PEAK_GIB = 3.5
HOST_RESERVE_GIB = 2.0  # quasar --host-reserve-mib default
SIDECAR_NEED_GIB = SIDECAR_PEAK_GIB + HOST_RESERVE_GIB


def decode_image_url(image: Any) -> bytes:
    if not isinstance(image, str) or not image:
        raise BadRequest("image part without a url")
    if image.startswith("data:"):
        import base64
        import binascii
        from urllib.parse import unquote_to_bytes

        head, _, data = image.partition(",")
        try:
            raw = (base64.b64decode("".join(data.split()), validate=True) if head.endswith(";base64")
                   else unquote_to_bytes(data))
        except (binascii.Error, ValueError):
            raise BadRequest("image_url: invalid base64 data URL") from None
        if not raw:
            raise BadRequest("image_url: empty image")
        return raw
    if image.startswith("file://") or os.path.isfile(image):
        p = image[7:] if image.startswith("file://") else image
        try:
            return Path(p).read_bytes()
        except OSError as e:
            raise BadRequest(f"image_url: cannot read {p}: {e}") from None
    raise BadRequest("image_url: only data: URLs and local file paths are supported (no network access)")


def run_sidecar(args, ids: list[int], image: str, workdir: Path,
                model: str = DEFAULT_MODEL) -> tuple[list[int], Path]:
    if mem_available_gib() < SIDECAR_NEED_GIB:
        raise BadRequest(f"vision sidecar refused: MemAvailable {mem_available_gib():.2f} GiB < {SIDECAR_NEED_GIB} GiB "
                         f"(sidecar peak {SIDECAR_PEAK_GIB} GiB + the engine's {HOST_RESERVE_GIB} GiB host reserve); "
                         "close other programs or restart the engine from /ui")
    img = workdir / "image"
    img.write_bytes(decode_image_url(image))
    (workdir / "in.ids").write_text(" ".join(map(str, ids)) + "\n")
    cmd = [sys.executable, str(ROOT / "scripts/vision_sidecar.py"), str(img), "", str(workdir), "--ids",
           str(workdir / "in.ids"), "--threads", str(args.vision_threads)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=ROOT, env=dict(os.environ, MODEL=model))
    if r.returncode != 0:
        raise BadRequest("vision sidecar failed: " + (r.stderr or r.stdout)[-400:])
    for ln in r.stdout.splitlines():
        if ln.startswith(("[sidecar]", "[memguard]")):
            print(ln, file=sys.stderr, flush=True)
    print(f"[server] MemAvailable after the sidecar {mem_available_gib():.2f} GiB", file=sys.stderr, flush=True)
    out_ids = [int(x) for x in (workdir / "prompt.ids").read_text().split()]
    return out_ids, workdir / "mm.bin"


# ---------------------------------------------------------------------------------------------------------
# Runtime settings (the /ui control panel). Restart settings take effect when the engine (re)starts; hot settings
# at the next request. Precedence at launch: built-in defaults < the UI config file < explicit command-line flags.
# None of them touches numerics: every spec mode is token-identical (Lock 3), the prefix bank restores byte-exact
# states, the warm tier only moves KV blocks between tiers (Lock 2), sampling defaults are per-request parameters.
# ---------------------------------------------------------------------------------------------------------
SPEC_MODES = ("off", "pld", "mtp", "dflash2", "mtp+pld", "dflash2+pld")
UI_EFFORTS = ("off", "low", "high", "xhigh")
MAX_CTX_PRESETS = (65536, 262144, 1048576)
DEFAULT_BANK_PATH = "prefix_bank/live"
MODEL_FILES = ("config.json", "model.safetensors.index.json", "tiktoken.model", "tokenizer_config.json",
               "encoding_qwen4.py")
# setting -> (args attribute, needs an engine restart)
SETTINGS: dict[str, tuple[str, bool]] = {
    "model": ("model", True),
    "max_ctx": ("max_ctx", True),
    "spec": ("spec", True),
    "vision": ("vision", True),
    "prefix_bank": ("prefix_bank_on", True),
    "prefix_bank_path": ("prefix_bank_path", True),
    "vision_threads": ("vision_threads", False),
    "default_effort": ("default_effort", False),
    "default_max_tokens": ("default_max_tokens", False),
    "safe_max_temp": ("max_temp", False),
    "ignore_unsupported_penalties": ("ignore_penalties", False),
    "default_temperature": ("default_temperature", False),
    "default_top_p": ("default_top_p", False),
    "default_top_k": ("default_top_k", False),
}
RESTART_KEYS = tuple(k for k, (_, r) in SETTINGS.items() if r)
# argparse dest -> the settings it sets
DEST_SETTINGS = {"prefix_bank": ("prefix_bank", "prefix_bank_path"), "max_temp": ("safe_max_temp",),
                 "ignore_penalties": ("ignore_unsupported_penalties",)}


def settings_of(a: argparse.Namespace) -> dict[str, Any]:
    return {k: getattr(a, attr) for k, (attr, _) in SETTINGS.items()}


def engine_cfg_of(a: argparse.Namespace) -> dict[str, Any]:
    return {k: getattr(a, SETTINGS[k][0]) for k in RESTART_KEYS}


def bank_dir(path: str) -> Path:
    p = Path(path)
    return (p if p.is_absolute() else ROOT / p).resolve()


def model_bank_dir(path: str, model: str) -> Path:
    """The prefix bank of one model: a subdirectory per checkpoint (states of other weights never restore)."""
    return bank_dir(path) / Path(model).name


def migrate_legacy_bank(path: str) -> None:
    """Before per-model banks the nodes lived directly in `path`, written by the engine's only model then: $MODEL or
    the built-in default (= DEFAULT_MODEL). Move them into that model's subdirectory (a rename; skipped while an
    engine holds the bank lock or when the subdirectory already has an index)."""
    import fcntl

    src = bank_dir(path)
    if not (src / "index.txt").is_file():
        return
    dst = model_bank_dir(path, DEFAULT_MODEL)
    if (dst / "index.txt").exists():
        print(f"[server] legacy prefix bank files in {src} left alone: {dst} already has a bank", file=sys.stderr,
              flush=True)
        return
    try:
        fd = os.open(src / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    except OSError:
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return  # an engine has it open
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        for e in os.scandir(src):
            if e.is_file(follow_symlinks=False) and (e.name.endswith((".qpb", ".tok")) or e.name == "index.txt"):
                os.rename(e.path, dst / e.name)
                n += 1
        print(f"[server] prefix bank: moved {n} legacy files {src} -> {dst} (one bank per model)", file=sys.stderr,
              flush=True)
    finally:
        os.close(fd)


def is_model_dir(p: Path) -> bool:
    return p.is_dir() and all((p / f).is_file() for f in MODEL_FILES)


def served_name_of(model: str) -> str:
    """API model id from the checkpoint directory: <family>/<variant>--<org>--<quant> -> <family>-<variant>-<quant>
    (uncens -> uncensored, the id this server always used for the default checkpoint)."""
    p = Path(model)
    parts = p.name.split("--")
    if len(parts) == 3 and all(parts):
        variant = {"uncens": "uncensored"}.get(parts[0], parts[0])
        return f"{p.parent.name}-{variant}-{parts[2]}"
    return f"{p.parent.name}-{p.name}"


def list_models(*extra: str) -> list[dict[str, Any]]:
    """The Qwen4 checkpoints in MODELS_ROOT (plus `extra` paths, e.g. the one running), by name."""
    paths: set[Path] = set()
    try:
        paths.update(Path(e.path).resolve() for e in os.scandir(MODELS_ROOT) if e.is_dir())
    except OSError:
        pass
    paths.update(Path(x).resolve() for x in extra if x)
    out = [{"name": p.name, "path": str(p), "served_name": served_name_of(str(p)),
            "dflash2": (p / "dflash2" / "model.safetensors").is_file()} for p in paths if is_model_dir(p)]
    return sorted(out, key=lambda m: m["name"])


def resolve_model(v: Any) -> str:
    """A checkpoint directory (absolute, or a name inside MODELS_ROOT) -> its absolute path. Raises BadRequest."""
    if not isinstance(v, str) or not v.strip():
        raise BadRequest("model must be a checkpoint directory")
    p = Path(v.strip()).expanduser()
    p = (p if p.is_absolute() else Path(MODELS_ROOT) / p).resolve()
    if not is_model_dir(p):
        raise BadRequest(f"model {v!r} is not a Qwen4 checkpoint directory (needs {', '.join(MODEL_FILES)})")
    return str(p)


def validate_settings(d: dict, cur: dict[str, Any]) -> dict[str, Any]:
    """Checked, normalised copy of `d` (any subset of SETTINGS). Raises BadRequest."""
    if not isinstance(d, dict):
        raise BadRequest("settings must be a JSON object")
    out: dict[str, Any] = {}

    def num(k, v, typ, lo, hi):
        if isinstance(v, bool) or not isinstance(v, (int, float, str)):
            raise BadRequest(f"{k} must be a number")
        try:
            x = typ(v)
            if typ is int and float(v) != x:
                raise ValueError
        except (TypeError, ValueError):
            raise BadRequest(f"{k} must be {'an integer' if typ is int else 'a number'}") from None
        if not (lo <= x <= hi):
            raise BadRequest(f"{k} must be in [{lo}, {hi}]")
        return x

    def flag(k, v):
        if isinstance(v, bool):
            return v
        if v in (0, 1):
            return bool(v)
        raise BadRequest(f"{k} must be true or false")

    for k, v in d.items():
        if k not in SETTINGS:
            raise BadRequest(f"unknown setting {k!r}; settings: {', '.join(SETTINGS)}")
        if k == "model":
            out[k] = resolve_model(v)
        elif k == "max_ctx":
            x = num(k, v, int, 4096, 1048576)
            if x % 4:
                raise BadRequest("max_ctx must be a multiple of 4")
            out[k] = x
        elif k == "spec":
            if v not in SPEC_MODES:
                raise BadRequest(f"spec must be one of {', '.join(SPEC_MODES)}")
            out[k] = v
        elif k in ("vision", "prefix_bank", "ignore_unsupported_penalties"):
            out[k] = flag(k, v)
        elif k == "prefix_bank_path":
            if not isinstance(v, str) or not v.strip():
                raise BadRequest("prefix_bank_path must be a non-empty path")
            v = v.strip()
            p = bank_dir(v)
            if v != cur.get("prefix_bank_path") and (p == ROOT or ROOT not in p.parents):
                raise BadRequest(f"prefix_bank_path must be a directory inside {ROOT}")
            if p.exists() and not p.is_dir():
                raise BadRequest(f"prefix_bank_path {v} exists and is not a directory")
            out[k] = v
        elif k == "vision_threads":
            out[k] = num(k, v, int, 1, os.cpu_count() or 1)
        elif k == "default_effort":
            e = EFFORT_MAP.get(str(v).lower())
            if e is None:
                raise BadRequest(f"default_effort must be one of {', '.join(UI_EFFORTS)}")
            out[k] = e
        elif k == "default_max_tokens":
            out[k] = num(k, v, int, 1, 1048576)
        elif k == "safe_max_temp":
            out[k] = num(k, v, float, 40.0, 90.0)  # the governor pauses the engine at 90 C regardless
        elif k == "default_temperature":
            out[k] = num(k, v, float, 0.0, 2.0)
        elif k == "default_top_p":
            out[k] = num(k, v, float, 0.0, 1.0)
            if out[k] <= 0:
                raise BadRequest("default_top_p must be in (0, 1]")
        elif k == "default_top_k":
            out[k] = num(k, v, int, 0, 1000)
    return out


def apply_settings(a: argparse.Namespace, d: dict[str, Any]) -> None:
    for k, v in d.items():
        setattr(a, SETTINGS[k][0], v)


def load_ui_config(path: str) -> dict[str, Any]:
    """The saved settings, each one checked on its own (a bad or stale entry is skipped with a warning)."""
    if not path or not os.path.isfile(path):
        return {}
    try:
        raw = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        print(f"[server] ignoring {path}: {e}", file=sys.stderr, flush=True)
        return {}
    out: dict[str, Any] = {}
    for k, v in (raw.get("settings", raw) if isinstance(raw, dict) else {}).items():
        try:
            out.update(validate_settings({k: v}, {"prefix_bank_path": v if k == "prefix_bank_path" else None}))
        except BadRequest as e:
            print(f"[server] {path}: skipping {k}: {e}", file=sys.stderr, flush=True)
    return out


def save_ui_config(path: str, a: argparse.Namespace) -> None:
    if not path:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = path + ".tmp"
    Path(tmp).write_text(json.dumps({"version": 1, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                     "settings": settings_of(a)}, indent=2) + "\n")
    os.replace(tmp, path)


def clear_bank_files(path: Path) -> dict[str, Any]:
    """Delete the prefix bank's own files (nodes, token files, index, temporaries) in `path`; nothing else.
    Only called while no engine has the bank open."""
    if path == ROOT or ROOT not in path.parents:
        raise BadRequest(f"refusing to clear {path}: not inside {ROOT}")
    n, b = 0, 0
    if path.is_dir():
        for e in os.scandir(path):
            if e.is_file(follow_symlinks=False) and (e.name.endswith((".qpb", ".tok", ".tmp"))
                                                     or e.name == "index.txt"):
                b += e.stat(follow_symlinks=False).st_size
                os.unlink(e.path)
                n += 1
    return {"files": n, "gib": round(b / 1073741824.0, 3)}


def log_tail(path: str | None, n: int = 8) -> str:
    if not path:
        return ""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 8192))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    key = [ln for ln in lines if re.search(r"fail|error|refus|abort|exceed|cannot", ln, re.I)]
    return " | ".join((key or lines)[-n:])[-1200:]


# ---------------------------------------------------------------------------------------------------------
# The HTTP app
# ---------------------------------------------------------------------------------------------------------
def create_app(args: argparse.Namespace):
    from fastapi.responses import HTMLResponse, RedirectResponse

    migrate_legacy_bank(args.prefix_bank_path)
    memo = ReasoningMemo()
    temp = TempGate(args.max_temp)
    gpu = GpuSysfs()
    # "restarting" = an engine transition is running ("transition": restarting | starting | stopping); "stopped" =
    # stopped from /ui on purpose (the server stays up); "stopping" = the server itself is shutting down
    st: dict[str, Any] = {"lock": None, "engine": None, "engine_cfg": engine_cfg_of(args), "served": 0, "busy": False,
                          "queued": 0, "watch": None, "boot": None, "stopping": False, "restarting": False,
                          "transition": "restarting", "stopped": False, "restarts": 0, "last_error": None,
                          "last": None, "t0": time.time(), "bank_usage": (0.0, None),
                          "tok": qwen4_tok.Qwen4Tok(args.model), "tok_model": args.model}
    log_path = args.engine_log or None

    def served_name() -> str:
        return args.served_model_name or served_name_of(st["engine_cfg"]["model"])

    async def start_engine() -> "Engine":
        """Start `quasar --serve` with the current settings and wait for READY (raises EngineDied)."""
        env = dict(os.environ, HIP_VISIBLE_DEVICES="0", SAFE_TIMEOUT="0",  # no hard timeout; thermal governor kept
                   SAFE_MAX_TEMP=str(int(args.max_temp)))
        env["MODEL"] = args.model
        if st["tok_model"] != args.model:  # the tokenizer + chat encoder of the model the engine will run
            st["tok"] = await asyncio.get_running_loop().run_in_executor(None, qwen4_tok.Qwen4Tok, args.model)
            st["tok_model"] = args.model
        if args.prefix_bank_on:
            migrate_legacy_bank(args.prefix_bank_path)
            model_bank_dir(args.prefix_bank_path, args.model).mkdir(parents=True, exist_ok=True)
        eng = Engine(build_engine_cmd(args), env, Path(log_path) if log_path else None)
        st["engine"], st["engine_cfg"] = eng, engine_cfg_of(args)
        eng.start(asyncio.get_running_loop())
        print(f"[server] engine cmd: {' '.join(eng.cmd)}", file=sys.stderr, flush=True)
        while not eng.ready.is_set():
            if eng.dead:
                raise EngineDied(f"engine exited while loading (code {eng.rc}): {log_tail(log_path)}")
            await asyncio.sleep(0.25)
        print(f"[server] engine ready: {eng.info}; MemAvailable {mem_available_gib():.2f} GiB; server RSS "
              f"{rss_mib():.0f} MiB", file=sys.stderr, flush=True)
        return eng

    async def stop_engine(eng: "Engine") -> None:
        eng.intentional = True
        qpid = eng.engine_pid()
        await asyncio.get_running_loop().run_in_executor(None, eng.stop)
        # one GPU process at a time: the next engine starts only after this one is gone
        for _ in range(240):
            if not qpid or not os.path.exists(f"/proc/{qpid}"):
                return
            await asyncio.sleep(0.25)
        print(f"[server] engine pid {qpid} still alive 60 s after QUIT: SIGKILL", file=sys.stderr, flush=True)
        try:
            os.kill(qpid, 9)
        except OSError:
            pass
        await asyncio.sleep(2.0)

    async def restart(reason: str, prev: dict[str, Any], pre=None) -> None:
        """Waits for the running request (FIFO on the engine lock), stops the engine, runs `pre` (e.g. clearing the
        bank), starts it with the current settings. If that fails, reverts the restart settings to `prev`."""
        lock: asyncio.Lock = st["lock"]
        await lock.acquire()
        try:
            print(f"[server] restarting the engine ({reason})", file=sys.stderr, flush=True)
            if st["engine"] is not None:
                await stop_engine(st["engine"])
            if pre is not None:
                await asyncio.get_running_loop().run_in_executor(None, pre)
            st["stopped"] = False
            st["restarts"] += 1
            try:
                await start_engine()
                st["last_error"] = None
            except EngineDied as e:
                msg = str(e)
                print(f"[server] restart failed: {msg}", file=sys.stderr, flush=True)
                if prev != engine_cfg_of(args):
                    apply_settings(args, prev)
                    save_ui_config(args.ui_config, args)
                    msg += " -> reverted the engine settings to the previous ones"
                    try:
                        await start_engine()
                    except EngineDied as e2:
                        msg += f"; those failed too: {e2}"
                st["last_error"] = msg
        except Exception as e:  # noqa: BLE001
            st["last_error"] = f"restart failed: {e}"
            print(f"[server] {st['last_error']}", file=sys.stderr, flush=True)
        finally:
            st["restarting"] = False
            lock.release()

    def schedule_restart(reason: str, pre=None, kind: str = "restarting") -> bool:
        if st["restarting"]:
            return False
        st["restarting"], st["transition"] = True, kind
        st["restart_task"] = asyncio.get_running_loop().create_task(restart(reason, dict(st["engine_cfg"]), pre))
        return True

    async def stop_task() -> None:
        """Waits for the running request (FIFO on the engine lock), then stops the engine: the GPU is free, the
        server stays up (requests get 503 until /api/start or a restart)."""
        lock: asyncio.Lock = st["lock"]
        await lock.acquire()
        try:
            eng = st["engine"]
            if eng is not None:
                await stop_engine(eng)
            st["engine"], st["stopped"], st["last_error"] = None, True, None
            print("[server] engine stopped from the control panel (GPU free; start it from /ui)", file=sys.stderr,
                  flush=True)
        except Exception as e:  # noqa: BLE001
            st["last_error"] = f"stop failed: {e}"
            print(f"[server] {st['last_error']}", file=sys.stderr, flush=True)
        finally:
            st["restarting"] = False
            lock.release()

    async def _startup() -> None:
        st["lock"] = asyncio.Lock()

        async def boot() -> None:
            # under the engine lock: a stop / restart asked for while loading waits until the load is done
            async with st["lock"]:
                try:
                    await start_engine()
                except EngineDied as e:
                    if not st["stopping"]:
                        print(f"[server] {e}", file=sys.stderr, flush=True)
                        os._exit(1)

        async def watch() -> None:
            # an engine that dies on its own (not a restart) leaves the server up in state "error": requests get
            # HTTP 500, /ui shows the log tail and can restart it
            while True:
                await asyncio.sleep(1.0)
                eng = st["engine"]
                if (eng is not None and eng.dead and eng.ready.is_set() and not eng.intentional and not eng.reported
                        and not st["stopping"]):
                    eng.reported = True
                    st["last_error"] = f"engine exited unexpectedly (code {eng.rc}): {log_tail(log_path)}"
                    print(f"[server] {st['last_error']}", file=sys.stderr, flush=True)

        st["boot"] = asyncio.create_task(boot())
        st["watch"] = asyncio.create_task(watch())

    async def _shutdown() -> None:
        st["stopping"] = True
        for k in ("watch", "boot"):
            t = st[k]
            if t is not None and not t.done():
                t.cancel()
        if st["engine"]:
            st["engine"].intentional = True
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

    def state_name() -> str:
        eng: Engine | None = st["engine"]
        if st["restarting"]:
            return st["transition"]
        if st["stopped"]:
            return "stopped"
        if eng is None or (not eng.ready.is_set() and not eng.dead):
            return "loading"
        if eng.dead:
            return "error"
        return "busy" if st["busy"] else "idle"

    def control_guard(request: Request):
        """The control API changes what the GPU runs: JSON only (a cross-site form cannot send it without a CORS
        preflight, which this server never grants), same-origin, and loopback clients unless --ui-token is set."""
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return err(415, "Content-Type must be application/json")
        origin = request.headers.get("origin")
        if origin and origin != "null":
            from urllib.parse import urlparse

            if urlparse(origin).netloc != request.headers.get("host"):
                return err(403, "cross-origin control requests are refused")
        if args.ui_token:
            if not secrets.compare_digest(request.headers.get("x-quasar-token", ""), args.ui_token):
                return err(401, "missing or wrong X-Quasar-Token")
        else:
            host = request.client.host if request.client else ""
            try:
                loop_ok = ipaddress.ip_address(host).is_loopback
            except ValueError:
                loop_ok = host in ("localhost", "testclient")
            if not loop_ok:
                return err(403, "the control API is loopback-only; start the server with --ui-token to allow "
                                "remote control")
        return None

    @app.get("/health")
    async def health():
        eng: Engine | None = st["engine"]
        ok = bool(eng and eng.ready.is_set() and not eng.dead)
        state = state_name()
        body = {"status": "ok" if ok else ("error" if state == "error" else state), "state": state,
                "busy": st["busy"], "queued": st["queued"], "served": st["served"], "gpu_temp_c": temp.val,
                "server_rss_mib": round(rss_mib(), 1), "engine": eng.info if eng else {}}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/v1/models")
    async def models():
        n = st["engine_cfg"]["max_ctx"]
        return {"object": "list", "data": [{"id": served_name(), "object": "model", "created": int(time.time()),
                                            "owned_by": "quasar-gfx1200", "context_length": n, "max_model_len": n}]}

    @app.get("/stats")
    async def stats():
        eng: Engine = st["engine"]
        if st["stopped"]:
            return err(503, "the engine is stopped (start it from /ui)", "server_error")
        if eng is None or not eng.ready.is_set():
            return err(503, "model is still loading", "server_error")
        async with st["lock"]:
            eng = st["engine"]
            if eng is None or eng.dead:
                return err(500, "engine process died", "server_error")
            line = await eng.control("STATS")
        d = json.loads(line[6:])
        d["server_rss_mib"] = round(rss_mib(), 1)
        return d

    @app.get("/")
    async def root():
        return RedirectResponse("/ui")

    @app.get("/ui")
    async def ui():
        try:
            return HTMLResponse(UI_HTML.read_text(), headers={"Cache-Control": "no-store"})
        except OSError as e:
            return err(500, f"cannot read {UI_HTML}: {e}", "server_error")

    @app.get("/api/status")
    async def api_status():
        eng: Engine | None = st["engine"]
        mi = meminfo_gib()
        avail = mi.get("MemAvailable", 0.0)
        qpid = eng.engine_pid() if eng is not None and not eng.dead else None
        cur = settings_of(args)
        ecfg = st["engine_cfg"]
        bpath = model_bank_dir(cur["prefix_bank_path"], cur["model"])
        t_bank, use = st["bank_usage"]
        if use is None or use[0] != bpath or time.time() - t_bank > 10.0:
            use = (bpath, *dir_usage(bpath))
            st["bank_usage"] = (time.time(), use)
        return {
            "state": state_name(), "stopped": st["stopped"], "queued": st["queued"], "served": st["served"],
            "restarts": st["restarts"], "served_model_name": served_name(),
            "uptime_s": round(time.time() - st["t0"], 1),
            "engine_uptime_s": round(time.time() - eng.t_start, 1) if eng is not None and not eng.dead else None,
            "active": {**ecfg, **{k: v for k, v in cur.items() if k not in RESTART_KEYS}},
            "settings": cur,
            "pending_restart": [k for k in RESTART_KEYS if cur[k] != ecfg.get(k)],
            "explicit_cli": sorted(args.explicit), "ui_config": args.ui_config or None,
            "choices": {"max_ctx": MAX_CTX_PRESETS, "spec": SPEC_MODES, "default_effort": UI_EFFORTS,
                        "default_max_tokens": (8192, 16384, 32768), "cpu_count": os.cpu_count(),
                        "models": list_models(cur["model"], ecfg["model"]), "models_root": MODELS_ROOT},
            "gpu": {**gpu.read(), "gate_temp_c": temp.val},
            "host": {"mem_available_gib": round(avail, 2), "mem_total_gib": round(mi.get("MemTotal", 0.0), 2),
                     "swap_used_gib": round(mi.get("SwapTotal", 0.0) - mi.get("SwapFree", 0.0), 2),
                     "engine_rss_gib": round(proc_rss_gib(qpid), 2) if qpid else None, "engine_pid": qpid,
                     "server_rss_mib": round(rss_mib(), 1)},
            "vision": {"enabled": ecfg["vision"], "sidecar_need_gib": SIDECAR_NEED_GIB,
                       "headroom_reserved_gib": SIDECAR_PEAK_GIB if ecfg["vision"] else 0.0,
                       "fits_now": avail >= SIDECAR_NEED_GIB},
            "prefix_bank": {"enabled": ecfg["prefix_bank"], "path": cur["prefix_bank_path"], "model_dir": str(bpath),
                            "engine_path": str(model_bank_dir(ecfg["prefix_bank_path"], ecfg["model"]))
                            if ecfg["prefix_bank"] else None,
                            "disk_gib": round(use[1], 3), "files": use[2]},
            "last_request": st["last"],
            "engine": eng.info if eng is not None else {},
            "last_error": st["last_error"],
        }

    @app.post("/api/config")
    async def api_config(request: Request):
        g = control_guard(request)
        if g is not None:
            return g
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return err(400, "invalid JSON body")
        if not isinstance(body, dict):
            return err(400, "body must be a JSON object")
        body = dict(body)
        want_restart = body.pop("restart", False) is True
        if isinstance(body.get("settings"), dict) and len(body) == 1:
            body = dict(body["settings"])
        try:
            new = validate_settings(body, settings_of(args))
        except BadRequest as e:
            return err(400, str(e))
        if st["restarting"] and any(k in RESTART_KEYS for k in new):
            return err(409, "the engine is restarting; change engine settings when it is back")
        before = settings_of(args)
        apply_settings(args, new)
        temp.limit = args.max_temp
        save_ui_config(args.ui_config, args)
        changed = sorted(k for k in new if new[k] != before[k])
        pending = [k for k in RESTART_KEYS if getattr(args, SETTINGS[k][0]) != st["engine_cfg"].get(k)]
        started = schedule_restart("settings: " + ", ".join(pending or ["manual"]),
                                   kind="starting" if st["stopped"] else "restarting") if want_restart else False
        if changed:
            print(f"[server] settings changed: {', '.join(f'{k}={new[k]}' for k in changed)}"
                  + (" (engine restart pending)" if pending and not started else ""), file=sys.stderr, flush=True)
        return {"ok": True, "changed": changed, "hot_applied": [k for k in changed if k not in RESTART_KEYS],
                "pending_restart": pending, "restarting": st["restarting"],
                "restart_refused": bool(want_restart and not started), "settings": settings_of(args)}

    @app.post("/api/restart")
    async def api_restart(request: Request):
        g = control_guard(request)
        if g is not None:
            return g
        if not schedule_restart("manual (clears the ROCm host-heap growth)",
                                kind="starting" if st["stopped"] else "restarting"):
            return err(409, "a restart is already in progress")
        return JSONResponse({"ok": True, "restarting": True}, status_code=202)

    @app.post("/api/stop")
    async def api_stop(request: Request):
        g = control_guard(request)
        if g is not None:
            return g
        if st["restarting"]:
            return err(409, f"the engine is {st['transition']}; try again when it is done")
        if st["stopped"]:
            return {"ok": True, "stopped": True}
        st["restarting"], st["transition"] = True, "stopping"
        st["restart_task"] = asyncio.get_running_loop().create_task(stop_task())
        return JSONResponse({"ok": True, "stopping": True, "waits_for_request": st["busy"]}, status_code=202)

    @app.post("/api/start")
    async def api_start(request: Request):
        g = control_guard(request)
        if g is not None:
            return g
        eng = st["engine"]
        if not st["stopped"] and eng is not None and not eng.dead:
            return err(409, "the engine is already running (use restart)")
        if not schedule_restart("start", kind="starting"):
            return err(409, f"the engine is {st['transition']}; try again when it is done")
        return JSONResponse({"ok": True, "starting": True}, status_code=202)

    @app.post("/api/prefix_bank/clear")
    async def api_bank_clear(request: Request):
        g = control_guard(request)
        if g is not None:
            return g
        path = model_bank_dir(args.prefix_bank_path, args.model)
        ecfg = st["engine_cfg"]
        res: dict[str, Any] = {}

        def pre() -> None:
            res.update(clear_bank_files(path))
            print(f"[server] prefix bank {path} cleared: {res}", file=sys.stderr, flush=True)

        st["bank_usage"] = (0.0, None)
        eng = st["engine"]
        if (ecfg["prefix_bank"] and model_bank_dir(ecfg["prefix_bank_path"], ecfg["model"]) == path
                and eng is not None and not eng.dead):
            # the engine has this bank open (index in memory, flock): clear it between stop and start
            if not schedule_restart("clear the prefix bank", pre):
                return err(409, "a restart is already in progress")
            return JSONResponse({"ok": True, "restarting": True, "path": str(path)}, status_code=202)
        try:
            pre()
        except BadRequest as e:
            return err(400, str(e))
        return {"ok": True, "restarting": False, "path": str(path), **res}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        eng: Engine = st["engine"]
        if st["stopped"] or (st["restarting"] and st["transition"] == "stopping"):
            return err(503, "the engine is stopped (start it from /ui)", "server_error")
        if not st["restarting"]:  # during a restart the request queues on the engine lock
            if eng is None or not eng.ready.is_set():
                return err(503, "model is still loading", "server_error")
            if eng.dead:
                return err(500, "engine process died (restart it from /ui)", "server_error")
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
        warnings: list[str] = []
        for k, neutral in (("presence_penalty", 0.0), ("frequency_penalty", 0.0), ("repetition_penalty", 1.0)):
            try:
                bad = body.get(k) is not None and float(body[k]) != neutral
            except (TypeError, ValueError):
                return err(400, f"{k} must be a number")
            if bad:
                if not args.ignore_penalties:
                    return err(400, f"{k} is not supported (the model card recommends none); send {neutral} or omit it")
                warnings.append(f"{k}={body[k]} ignored (not supported; sampling unchanged)")
        if warnings:
            print(f"[server] warning: {'; '.join(warnings)}", file=sys.stderr, flush=True)
        ecfg = st["engine_cfg"]
        try:
            tok = st["tok"]  # during a model switch: the old model's (identical for one family's fine-tunes)
            prompt, tools = build_prompt(tok, body, memo, ecfg["vision"], args.default_effort)
        except BadRequest as e:
            return err(400, str(e))
        except Exception as e:  # noqa: BLE001
            return err(400, f"cannot encode the conversation: {e}")
        if len(prompt.images) > 1:
            return err(400, f"at most one image per request ({len(prompt.images)} found; clients such as Open WebUI "
                            "resend earlier images of the chat: start a new chat for another image)")
        n = len(prompt.ids)
        if n > ecfg["max_ctx"]:
            return err(400, f"This model's maximum context length is {ecfg['max_ctx']} tokens. However, your messages "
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
        if prompt.images:
            # this request alone: PLD (position-free) or off, cold, no prefix bank; text requests keep the server mode
            mode = ecfg["spec"] if params["spec"] == "default" else params["spec"]
            params.update(spec="off" if mode == "off" else "pld", reuse=False)
        stream = bool(body.get("stream"))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        job = Job(eng, tok, memo, prompt, tools, params, stop, args, st, temp)
        model_name = body.get("model") or served_name()
        hdr = {"X-Quasar-Warning": "; ".join(warnings)} if warnings else {}
        if stream:
            return StreamingResponse(job.sse(request, model_name, include_usage), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", **hdr})
        res = await job.collect(request)
        if res is None:
            return JSONResponse({}, status_code=499)
        if res.get("error"):
            if res.get("bad_request"):
                return err(400, res["error"])
            return err(500, res["error"], "server_error")
        return JSONResponse(job.final_body(model_name), headers=hdr)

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
            self.eng = self.st["engine"]  # the engine may have been restarted while this request was queued
            if self.eng is None or self.eng.dead or not self.eng.ready.is_set():
                raise EngineDied("the engine is stopped (start it from /ui)" if self.st["stopped"] else
                                 "engine is not running (see /ui: last error, Restart Engine)")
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
                        None, run_sidecar, self.args, ids, self.prompt.images[0], Path(tmpdir),
                        self.st["engine_cfg"]["model"])
                except BadRequest as e:
                    self.info.update(error=str(e), bad_request=True)
                    yield ("error", str(e))
                    return
                max_ctx = self.st["engine_cfg"]["max_ctx"]
                if len(ids) > max_ctx:
                    self.info.update(error=f"prompt with image is {len(ids)} tokens > context {max_ctx}",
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
                f += [f"mm={mm}", "save=0"]  # image prompt: cold, no prefix-bank save (the engine enforces both)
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
        if pre or i.get("error"):
            tm = self.timings()
            self.st["last"] = {
                "at": time.strftime("%H:%M:%S"), "id": self.id, "image": bool(self.prompt.images),
                "effort": self.prompt.effort or "high", "prompt_tokens": i.get("prompt", len(self.prompt.ids)),
                "cached_tokens": tm["cache_n"], "cache_src": tm["cache_src"], "gen_tokens": i.get("gen_tokens", 0),
                "prefill_tps": tm["prompt_per_second"], "decode_tps": tm["predicted_per_second"],
                "spec": tm["spec"] or pre.get("spec"), "spec_emitted_per_step": tm["spec_emitted_per_step"],
                "ttft_s": round(i["ttft_s"], 3) if i.get("ttft_s") else None,
                "total_s": round(i["total_s"], 2) if i.get("total_s") else None,
                "finish": self.finish, "error": i.get("error")}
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
    cmd = [str(ROOT / "scripts/safe_run.sh"), str(ROOT / a.binary), "--serve", "--model", a.model,
           "--max-ctx", str(a.max_ctx), "--spec", a.spec, "--serve-checkpoints", str(a.checkpoints)]
    if a.prefix_bank_on:
        cmd += ["--prefix-bank", str(model_bank_dir(a.prefix_bank_path, a.model))]
    if a.vision:
        # the automatic warm-tier cap keeps the sidecar's peak free (the engine's own 2 GiB reserve is separate)
        cmd += ["--host-extra-mib", str(int(SIDECAR_PEAK_GIB * 1024))]
    return cmd + list(a.engine_arg or [])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    bo = argparse.BooleanOptionalAction
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--binary", default="build/quasar")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="checkpoint directory (default $MODEL or the built-in one; /ui can switch it)")
    ap.add_argument("--models-root", default=MODELS_ROOT,
                    help="directory whose Qwen4 checkpoint subdirectories /ui offers (default: the parent of $MODEL)")
    ap.add_argument("--served-model-name", default="",
                    help="API model id (default: from the checkpoint directory, e.g. qwen4-35b-a3b-uncensored-nvfp4)")
    ap.add_argument("--max-ctx", type=int, default=262144, help="context limit (<= 1048576)")
    ap.add_argument("--spec", default="mtp+pld", choices=SPEC_MODES,
                    help="server default mode and the model drafter loaded; output is identical for all (Lock 3)")
    ap.add_argument("--checkpoints", type=int, default=6, help="in-memory checkpoint slots (~75 MiB pinned each)")
    ap.add_argument("--prefix-bank", default="", help="directory of the NVMe prefix bank ('' = off)")
    ap.add_argument("--vision", action=bo, default=True,
                    help="image inputs through the CPU vision sidecar (default on; --no-vision to disable)")
    ap.add_argument("--vision-threads", type=int, default=8)
    ap.add_argument("--default-effort", default="high", choices=UI_EFFORTS,
                    help="reasoning effort when the request has none (high = the template default)")
    ap.add_argument("--default-temperature", type=float, default=1.0)  # model card / generation_config.json
    ap.add_argument("--default-top-p", type=float, default=0.95)
    ap.add_argument("--default-top-k", type=int, default=20)
    ap.add_argument("--default-max-tokens", type=int, default=8192)
    ap.add_argument("--ignore-unsupported-penalties", dest="ignore_penalties", action=bo, default=True,
                    help="drop non-neutral presence/frequency/repetition penalties with a warning instead of HTTP 400")
    ap.add_argument("--sse-keepalive", type=float, default=10.0)
    ap.add_argument("--max-temp", type=float, default=float(os.environ.get("SAFE_MAX_TEMP", "88")),
                    help="new requests wait while the GPU is at or above this temperature (C)")
    ap.add_argument("--engine-log", default=str(ROOT / "logs/server_engine.log"))
    ap.add_argument("--engine-arg", action="append", help="extra argument for `quasar --serve` (repeatable)")
    ap.add_argument("--ui-config", default=str(ROOT / "logs/server_ui_config.json"),
                    help="settings saved by /ui (read at launch, written on change; '' = neither)")
    ap.add_argument("--ui-token", default=os.environ.get("QUASAR_UI_TOKEN", ""),
                    help="require this X-Quasar-Token on the control API (needed for non-loopback clients)")
    return ap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = build_parser()
    a = ap.parse_args(argv)
    # which settings were given explicitly on the command line (they override the saved UI config)
    probe = build_parser()
    for act in probe._actions:  # noqa: SLF001
        act.default = argparse.SUPPRESS
    given = set(vars(probe.parse_args(argv)))
    a.explicit = {k for d in given for k in DEST_SETTINGS.get(d, (d,)) if k in SETTINGS}
    global MODELS_ROOT
    MODELS_ROOT = str(Path(a.models_root).expanduser().resolve())
    try:
        a.model = resolve_model(a.model)
    except BadRequest as e:
        ap.error(f"--model: {e}")
    if "SAFE_MAX_TEMP" in os.environ and "safe_max_temp" not in a.explicit and os.environ["SAFE_MAX_TEMP"] != "88":
        a.explicit.add("safe_max_temp")  # a non-default SAFE_MAX_TEMP from the environment counts as explicit
    a.prefix_bank_on = bool(a.prefix_bank)
    a.prefix_bank_path = a.prefix_bank or DEFAULT_BANK_PATH
    if a.ui_config:
        saved = {k: v for k, v in load_ui_config(a.ui_config).items() if k not in a.explicit}
        apply_settings(a, saved)
        if saved:
            print(f"[server] settings from {a.ui_config}: {saved}" + (f"; command line overrides: "
                  f"{sorted(a.explicit)}" if a.explicit else ""), file=sys.stderr, flush=True)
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
