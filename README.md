# quasar-gfx1200

A standalone C++/HIP inference engine and an OpenAI-compatible server for
[`dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`](#model) on one AMD Radeon RX 9060 XT 16 GB (`gfx1200`, RDNA4).
It has one goal: run the checkpoint **exactly as published**, with no lossy shortcut, at the full 1,048,576-token
context, on a 16 GB card with 30 GB of host RAM.

- **Native precision only.** BF16 dense weights. NVFP4 routed experts dequantised on the fly with FP32 accumulation.
  Exact FP8 PLE/Engram. BF16 KV and indexer keys. FP32 GDN state. No requantisation, no KV quantisation, no token
  eviction.
- **Lossless speedups only.**
  - Speculative decoding: DFlash2 block drafter, the native MTP head, prompt lookup, and hybrids. Output is token-for-token
    and state-for-state identical to plain decoding, at any temperature, with the same seed.
  - Three-tier paged KV (VRAM / pinned RAM / NVMe), bit-identical to all-in-VRAM.
  - Exact prefix reuse: in-memory checkpoints and an NVMe prefix bank; a restored run is byte-identical to a fresh one.
- **1M context** on 16 GB VRAM: VRAM use is flat (~15.5 GiB) from 4K to 1M. Results of the full 1M run are in
  `docs/phase6_report.md`.

The quality locks are in `ARCHITECTURE_LOCK.md`. Each one is verified by a gate script (see [Verification](#verification)).

## Hardware and software requirements

| | Required / tested |
|---|---|
| GPU | AMD RX 9060 XT 16 GB (`gfx1200`). Other RDNA4 cards may work with `-DQUASAR_GPU_ARCH=...`; untested. The engine uses device 0 (`HIP_VISIBLE_DEVICES=0`). |
| Host RAM | ≥ 30 GB. The engine pins a 16.9 GiB expert arena; host RSS is 21.5–26.1 GiB (more with long contexts and drafters). |
| Disk | The model (47 GB). For 1M contexts: ~21 GiB for the cold KV tier, plus ~21 GiB per 1M-token prefix-bank node (optional). NVMe recommended. |
| Software | Linux, ROCm 7.1 (`hipcc` 7.1, `libamdhip64.so.7`), CMake ≥ 3.21, Ninja or Make. Python 3.10+ with `tiktoken`, `fastapi`, `uvicorn` for the server. `torch`/`transformers`/`PIL` only for the optional vision sidecar and the reference gates. `jq`, `curl`, `bc` for the e2e script. |
| Not needed | `liburing` (raw io_uring syscalls), root, any `/sys` or `rocm-smi --set*` change. |

## Model

`dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4` (Qwen4-35B-A3B MoE: 40 layers, hybrid GDN + QSA sparse attention,
256 routed experts/layer top-8, PLE/Engram, native MTP head, DFlash2 draft model, vision tower). Default path:
`/home/zwng/Documents/Models/qwen4-35b-a3b/uncens--dealignai--nvfp4` (override with `--model DIR`). The engine only
reads the directory. Model-card sampling defaults: temperature 1.0, top_p 0.95, top_k 20, no penalties.

## Build

```bash
scripts/build.sh                    # Release, hipcc, gfx1200 -> build/quasar (+ kernel_tests, select_test, ...)
BUILD_DIR=build_dev scripts/build.sh   # a second tree (e.g. while a gate runs build/quasar)
```

The build log goes to `logs/build_<dir>.log`. Only the tail is printed.

## Command line (`build/quasar`)

Every GPU run goes through `scripts/safe_run.sh`. It sets `HIP_VISIBLE_DEVICES=0`, applies a hard timeout
(`SAFE_TIMEOUT`, default 600 s; 0 = none) and runs a thermal governor that pauses the process at ≥ 90 °C.

```bash
python3 scripts/tok.py chat "Explain the CAP theorem." --out /tmp/p.ids    # prompt -> token ids
scripts/safe_run.sh build/quasar --tokens /tmp/p.ids --gen 512 --spec mtp+pld --temperature 1.0 --seed 7 \
    --out-tokens /tmp/out.ids
python3 scripts/tok.py decode /tmp/out.ids
```

Main flags (the full list is in `build/quasar --help`):

| Flag | Meaning |
|---|---|
| `--tokens FILE` / `--gen N` / `--max-ctx N` | prompt ids, tokens to generate, context size (≤ 1,048,576; buffers are sized for it) |
| `--temperature T --top-k K --top-p P --seed S` | sampler (T = 0 greedy). One seeded draw per emitted token, so spec on == off |
| `--spec off\|dflash2\|mtp\|pld\|dflash2+pld\|mtp+pld` | lossless speculative decoding (default off in the CLI) |
| `--prefix-bank DIR` (`--prefix-save`, `--prefix-readonly`, `--prefix-bank-cap-gib`) | NVMe prefix bank: restore the longest stored prefix byte-exactly, prefill only the rest |
| `--kv-cold-dir DIR` / `--kv-warm-mib N` / `--kv-hot-mib N` | KV tiers. The warm tier is sized automatically (see below); `--kv-warm-mib` overrides it |
| `--page-cache-mib N (3072)` / `--host-extra-mib N` | headroom terms of the automatic warm-tier rule |
| `--mm FILE` | image embeddings from `scripts/vision_sidecar.py` (spec off or pld only) |
| `--serve` (`--serve-checkpoints N`) | long-lived engine for the HTTP server (line protocol, `src/serve.hpp`) |
| `--no-stop`, `--dump-logits`, `--dump-state`, `--record-decisions` | test outputs used by the gates |

**Automatic warm-tier sizing.** The warm tier holds pinned host RAM for KV. Its cap is
`min(6 GiB, max(256 MiB, MemAvailable₀ − arena − 2 GiB reserve − 256 MiB engine pinned − page cache 3 GiB −
drafter (DFlash2 790 MiB / MTP 1670 MiB) − extras (prefix bank 512 MiB, server checkpoints, vision)))`.
This replaced the Phase-5 rule, which thrashed swap at 256K with a drafter loaded (BLOCKERS B5.6). KV blocks that do
not fit in the warm tier go to the NVMe cold tier. Every block is kept; only its location changes.

## OpenAI-compatible server

```bash
scripts/serve.sh                                       # 127.0.0.1:8080, --max-ctx 262144, --spec mtp+pld, --vision
scripts/serve.sh --max-ctx 1048576 --spec dflash2+pld  # full context
scripts/serve.sh --port 9000 --prefix-bank prefix_bank/live  # + NVMe prefix bank (long shared prompts survive restarts)
scripts/serve.sh --no-vision                           # no image inputs (no sidecar RAM headroom kept)
```

The Python process (`scripts/quasar_server.py`, FastAPI + uvicorn, ~160 MiB RSS) holds the tokenizer and the chat
encoding. The GPU lives in one persistent child, `safe_run.sh build/quasar --serve` (`SAFE_TIMEOUT=0`: no hard timeout,
the thermal governor still applies). The model loads once (~11–15 s). Requests are served one at a time; the others
wait in FIFO order and receive SSE keep-alive comments. New requests also wait while the GPU is ≥ 88 °C. Ctrl-C stops
the server cleanly. The engine log is `logs/server_engine.log`.

**Control panel: `http://127.0.0.1:8080/ui`.** It is one self-contained page with no external resources. It
refreshes every 3 s and shows:
- the engine state (idle / busy / restarting / loading / starting / stopping / stopped / error), the model it runs
  and the active config;
- GPU VRAM and the edge / junction / memory temperatures (sysfs);
- MemAvailable, swap, and the engine and server RSS;
- the prefix bank's disk use;
- the last request's prefill and decode tok/s and spec tokens per step.

It changes every runtime setting:
- engine settings, applied by **Apply & Restart Engine** (~11 s; longer for a model whose weights are not in the page
  cache yet): `model` (the Qwen4 checkpoints in `--models-root`, by default the parent of `$MODEL`, e.g.
  `uncens--dealignai--nvfp4` and `base--radixark--nvfp4`), `max_ctx` 64K/256K/1M, `spec` off/pld/mtp+pld/dflash2+pld,
  `vision` (default on), and the `prefix_bank` toggle and path;
- request defaults, applied live by **Apply**: `default_effort` (used when a request sends none; `high` is the
  template default), `default_max_tokens`, `safe_max_temp`, `vision_threads`, `ignore_unsupported_penalties`, and the
  sampling defaults.

**Restart Engine** also clears the ROCm host-heap growth. **Stop Engine** waits for the running request, then frees the
GPU; the server stays up, chat requests get HTTP 503, and the button becomes **Start Engine**. The engine, the tokenizer
and the vision sidecar follow the selected model; the API model id follows it too (`qwen4-35b-a3b-uncensored-nvfp4`,
`qwen4-35b-a3b-base-nvfp4`) unless `--served-model-name` is given. The prefix bank keeps one subdirectory per model
(`prefix_bank/live/<model dir>/`): node headers check the geometry only, which both checkpoints share, so a shared
bank would restore KV computed with other weights; a bank written before this layout is moved into the default
model's subdirectory at launch. **Clear Prefix Bank** clears the selected model's bank and restarts the engine if it
has that bank open. Settings are saved to `logs/server_ui_config.json`. At launch the precedence is built-in defaults < that
file < flags given on the command line, so `serve.sh` passes no `--max-ctx/--spec/--vision` of its own. The control
API is described below.

Endpoints:

- `GET /ui`, `GET /api/status` (telemetry; never waits for the engine), `POST /api/config` (`{setting: value, …,
  "restart": true|false}`; hot settings apply at once, engine settings at the next restart), `POST /api/restart`,
  `POST /api/stop`, `POST /api/start`, `POST /api/prefix_bank/clear`. Every `POST /api/*` call:
  - must have `Content-Type: application/json`;
  - must come from the same origin;
  - comes only from loopback clients unless the server runs with `--ui-token` (`X-Quasar-Token` header; the page
    takes `?token=`).
- `GET /health` (status, busy/queued, server RSS, engine info), `GET /v1/models`, `GET /stats` (engine RSS, heap,
  MemAvailable, VRAM, checkpoints).
- `POST /v1/chat/completions`, streaming (SSE) and non-streaming:
  - **messages:** `system | developer | user | assistant | tool`. Text parts. Image parts (`image_url` with a
    `data:image/...;base64,` URL, as Open WebUI sends them, or a local path) while vision is on; one image per request.
  - **sampling:** `temperature`, `top_p`, `top_k`, `seed`, `max_tokens | max_completion_tokens`, `stop` (strings).
  - **streaming:** `stream_options.include_usage`.
  - **tools:** `tools`, `tool_choice` (`auto | none | required | {function}`).
  - **reasoning:** `reasoning_effort` (or `reasoning.effort`, or `chat_template_kwargs.reasoning_effort` /
    `enable_thinking`).
  - **extensions:** `spec` (per-request drafter mode) and `prefix_reuse: false` (forces a cold prefill).
- **Reasoning effort** maps onto the model's own control, the system line `Reasoning effort is set to X.`:
  - `none | minimal | off` → `off` (an empty think block is prefilled);
  - `low` → `low`;
  - `medium | high` → `high`;
  - `xhigh` → `xhigh`;
  - absent → the server's `default_effort` (`high` by default, which gives the same tokens as the template default).

  The reasoning is returned in `reasoning_content`, separate from `content`.
- **Tool calls**: tools are rendered by the model's own encoder (`$MODEL/encoding_qwen4.py`, the `<tools>` block and
  `<tool_call><function=…><parameter=…>` format). The model's output is parsed into OpenAI `tool_calls`, including
  streamed deltas, with parameter values typed by the tool's JSON schema. `role: tool` results are accepted.
- **Tokenisation** is the model's own Qwen4 tiktoken BPE and chat encoder. `scripts/check_tok.py` verifies it
  id-for-id against the model's `Qwen4Tokenizer` and the README example. Message text never becomes control tokens
  (anti-injection).
- **usage**: `prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens` (the reused prefix), and
  `reasoning_tokens`. A llama.cpp-style `timings` object adds prompt/predicted counts, ms and tok/s, TTFT, the cache
  source and spec statistics.
- **Exact prefix reuse.** Each request starts from the longest *exact* token prefix of its prompt that is
  available, in this order:
  1. the live state (previous prompt + answer, i.e. a follow-up turn);
  2. one of 6 in-memory checkpoints: end of the system/tools block, start of the last user turn, end of each prompt
     (an identical prompt regenerates with no forward pass);
  3. the prefix bank;
  4. a cold prefill.

  A reused prefix gives bit-identical output to a cold prefill (`scripts/serve_gate.py` checks this).
- **Refused, never silently changed** (HTTP 400):
  - prompts longer than `--max-ctx` (`context_length_exceeded`). `max_tokens` is clamped to the remaining context,
    and the clamp is reported (`finish_reason: length`, `timings.max_tokens_effective`);
  - `n > 1`, `logprobs`.
- **Penalties.** Non-neutral `presence/frequency/repetition_penalty` are not in the model card and not implemented.
  With `ignore_unsupported_penalties` on (the default; Open WebUI sends them), they are dropped with a warning: a
  log line and an `X-Quasar-Warning` header. Sampling does not change. With the setting off they get HTTP 400.
- **Vision** (`--vision`, on by default; `--no-vision`). The CPU sidecar (`scripts/vision_sidecar.py`, FP32 vision
  tower, 0 VRAM) runs only while the engine is idle. Its peak RSS in the server path is 2.55–2.84 GiB at the
  448×448 pixel cap.
  - **RAM gate.** The sidecar runs only if MemAvailable ≥ 5.5 GiB (a 3.5 GiB peak budget + the engine's 2 GiB reserve).
    Otherwise the request gets HTTP 400.
  - **Warm tier.** With vision on, the automatic warm-tier cap keeps 3.5 GiB free for it (`--host-extra-mib 3584`).
    The reserve is not counted twice.
  - **Per-request mode.** An image request alone runs with spec `pld` (`off` if its mode is off), cold, with no
    prefix-bank lookup or save. Text requests keep the full server mode, e.g. `mtp+pld` + prefix bank. The first text
    request after an image resets the image state and can restore from the bank (`scripts/serve_gate.py` case
    `v2_text_after_image_bank`).
  - Measured numbers are in `docs/phase6_report.md`.

```bash
curl -s 127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Write a haiku about GPUs."}],
  "reasoning_effort": "low", "temperature": 1.0, "seed": 1, "stream": true}'
```

## Verification

| Lock | How it is verified (script → log) |
|---|---|
| Kernel exactness (multi-row == single-row, new kernels == reference kernels) | `scripts/run_kernel_tests.sh` → `logs/p2/kernel_tests.log` |
| Parity with the Python FP32 reference: logits cos > 0.9999, KLD < 0.001, layer residual cos, decision audit | `scripts/run_replay_parity.sh` (part of `scripts/run_all_gates.sh`) → `logs/p2/run_replay_parity.out` |
| Paged KV (VRAM/RAM/NVMe) == contiguous, bitwise | `scripts/run_paged.sh` (in `run_all_gates.sh`) |
| Chunked prefill == token by token | `scripts/run_chunked_prefill.sh` (in `run_all_gates.sh`) |
| Phase-3 engine == Phase-2 engine (expert cache, prefetch, tiles) | `scripts/run_p3_identity.sh` → `logs/p3/identity/summary.log` |
| Speculation == spec off (tokens AND full final state), every drafter, 256 tokens, T = 0 and T = 0.7 | `scripts/run_spec_gate.sh`, `scripts/run_spec_stress.sh` |
| Prefix-bank restore == fresh run | `scripts/run_prefix_gate.sh`, `scripts/run_needle.sh` (256K) |
| Server reuse/cancel/spec == fresh CLI run (tokens + final state) | `scripts/serve_gate.py` |
| Server API behaviour | `scripts/e2e_server.sh`, `tests/test_server_cpu.py`, `scripts/check_tok.py` |
| Everything above, plus benches, 256K/1M runs, refusal check, soak | `scripts/run_final_suite.sh` → `logs/p6/final/summary.log`; `scripts/run_1m_p6.sh` |

## Performance (final binary, Phase 6)

Measured numbers (short prompts, 64K, 256K and 1M; spec off and the best drafter; VRAM and RSS) are in
`docs/phase6_report.md` §5. In short (final binary, T = 0, every drafter output identical to spec off):

| | spec off | best lossless drafter | prefill |
|---|---:|---:|---:|
| short prompts (prose / code / security) | 41–43 tok/s | 63.2 / 75.9 / 68.2 tok/s | – |
| 64K context | 39.3 tok/s | 72.3 tok/s (mtp+pld) | 350 tok/s |
| 256K context (after a prefix-bank restore) | 36.0 tok/s | 49.5 tok/s (mtp+pld) | 285 tok/s |
| 1M context (after a prefix-bank restore) | 28.7 tok/s | 40.7 tok/s (mtp+pld) | 170–200 tok/s average (88–103 min) |

VRAM peak 14.83 GiB (spec off) / 15.49 GiB (drafters).

## Known limits

- **Speed.** Decode is bound by expert bandwidth (BLOCKERS B5.4). ≥ 60 tok/s is reached at 64K with mtp+pld on the test prompt, not at ≥ 256K. A 1M
  prompt takes 1.5–1.7 h to prefill; use the prefix bank to pay that once.
- **One request at a time.** There is no batching.
- **Host RAM.** It is tight by design (pinned 16.9 GiB arena). Do not run other large processes next to the engine.
  Never run two engines at once.
- **Vision.** With an image, only spec `off`/`pld` (model drafters assume text positions, B5.5), no prefix bank, no
  reuse; one image per request. Open WebUI resends earlier images, so a chat can hold only one image: start a new
  chat for another image.
- **Penalties.** `presence/frequency/repetition_penalty` are not implemented (dropped with a warning, or refused).
- **tool_choice.** `required` and named functions are expressed as an extra system instruction; the model's template
  has no forcing control.
- **Host heap.** The ROCm 7.1 runtime keeps a little host memory per synchronisation call. With the Phase 6
  `GpuSignal` fences the engine grows ~1.4 KiB per generated token (was 66.5 KiB; BLOCKERS B6.1), i.e. ~28 MiB per
  20k tokens. For a server that runs for weeks, restart it now and then.
- **Sampling with `top_k = 0`.** The full-vocabulary sort makes decode slow (11–26 tok/s, B6.4); the default top_k
  20 is not affected.
- **Python reference decision audit.** One long-prompt case keeps 3 / 90,690 routing decisions with a relative gap
  ≥ 1e-3 (adjudicated by provenance, ARCHITECTURE_LOCK §8.2). This is unchanged since Phase 2.

## Layout

`src/` engine (C++/HIP), `scripts/` build/run/gate/server scripts, `tests/` kernel and host tests,
`docs/phase{1..6}_report.md` phase reports, `ARCHITECTURE_LOCK.md` locked design, `PROGRESS.md`, `BLOCKERS.md`.
