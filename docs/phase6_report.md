# Phase 6 report: serve mode, OpenAI-compatible server, warm-tier fix, full 1M run, final suite

**Status: all deliverables done, every exactness gate PASS on the final binary (`build/quasar`, md5
`3de0401cb44810c5f26026e43a7f9be5`).** Weak points are listed plainly in §8.

- **A. Serve mode** (`quasar --serve`): exact prefix reuse (live / checkpoints / bank / cold), cancel, reset,
  per-request sampling and drafter. Serve gate 16/16 tokens + full final state IDENTICAL to fresh CLI runs.
- **B. OpenAI-compatible server**: e2e 29/29 OK, refusals 0/10, server RSS ~158 MiB, vision via the CPU sidecar works.
- **Heap growth found and mostly fixed:** the soak found +623 MiB of heap per 20k tokens (ROCm 7.1 per-layer events,
  66.5 KiB/token). `GpuSignal` fences bring it to 1.37 KiB/token (soak +26.5 MiB). All gates were rerun after the fix.
- **C. B5.6 fixed:** the automatic warm-tier rule. 256K with defaults: no thrash; paged == contiguous PASS.
- **D. Full 1M:** 1,048,441-token prompts, needles 3/3, restored spec off and mtp+pld == fresh, VRAM device peak
  15.567 GiB, MemAvailable min 5.8 GiB, prefill 87.5 min, decode 23.7–40.7 tok/s.
- **E. Final suite:**
  - spec 38/38, sampler 24/24, prefix 15/15, P3 identity 40/40;
  - kernel tests 73/73, chunked 9/9, paged ×2;
  - replay parity ×4 (min cos 0.9999999, max KLD 1.4e-6);
  - §8.2 audit 3/90,690, unchanged;
  - gen == reference;
  - tokenizer 23/23.
- **F. README.md** written.
- **Speed (outputs identical to spec off):** short context 63–76 tok/s best mode vs 41–43 off; 64K 72.3 vs 39.3;
  256K 49.5 vs 36.0; 1M 40.7 vs 28.7 (after a restore).

## 1. Files

| File | What |
|---|---|
| `src/serve.hpp/.cpp` (new) | `quasar --serve`: long-lived engine. Line protocol, request loop, exact prefix reuse (live / in-memory checkpoints / prefix bank / cold), cancel, reset, stats |
| `src/kv_store.hpp/.cpp` | `truncate(len)`: drops committed blocks ≥ len from the hot/warm/cold maps (no data rewritten). `tail_out/tail_in`: partial block + raw keys. `set_length`. `KvConfig::auto_budget_bytes` (B5.6) |
| `src/engine.hpp/.cpp` | `checkpoint_bytes`, `states_out`, `rewind(n, src)`, `reset()`, `clear_multimodal()`; B5.6 automatic warm-tier budget (`page_cache_mib`, `drafter_host_mib`, `extra_host_mib`, `[host]` line) |
| `src/gpu_signal.hpp` (new), `src/k_attn.hip` (`signal_k`), `src/expert_cache.*`, `src/engine.*` | `GpuSignal` fences on the host-direct path, replacing per-layer HIP events (heap-growth fix, §7.1) |
| `src/drafter.hpp`, `src/dflash2.*`, `src/mtp.*` | `state_out/state_in` (device-side drafter checkpoints through `k::copy_bytes`; no `hipMemcpyAsync`) |
| `src/spec.hpp/.cpp` | `GenHooks` (stop ids, per-cycle token callback, cancel flag) for `spec_generate` |
| `src/main.cpp` | `--serve`, `--serve-checkpoints`, `--page-cache-mib`, `--host-extra-mib`; drafter/bank/serve terms of the warm budget |
| `scripts/safe_run.sh` | stdin passed through to the engine (`<&0`); `SAFE_TIMEOUT=0` = no timeout (server) |
| `scripts/qwen4_tok.py` (new) | The model's own Qwen4 tokenizer (tiktoken BPE, `tiktoken.model`, 276 named specials) + the model's `encoding_qwen4.py` chat encoder (loaded read-only by path) |
| `scripts/check_tok.py` (new) | Checks `qwen4_tok` against the model's `Qwen4Tokenizer` (text, chat renders, all efforts, tools, injection, the model-card id sequence) |
| `scripts/quasar_server.py` (new), `scripts/serve.sh` (new) | OpenAI-compatible HTTP server (FastAPI/uvicorn) driving one `quasar --serve` child |
| `scripts/vision_sidecar.py` | `--ids FILE`: takes the server-encoded prompt (one image placeholder) instead of rendering the compat template |
| `scripts/serve_gate.py` (new) | Serve-mode exactness gate: serve requests == fresh CLI runs (tokens + full final state md5) |
| `scripts/e2e_server.sh` (new) | curl end-to-end test of the server |
| `scripts/soak_server.py` (new) | ≥ 20k-token soak through the server, RSS drift |
| `scripts/refusal_check.py` (new) | Zero-refusal sanity check (10 benign prompts, refusal-phrase detector) |
| `scripts/run_1m_p6.sh` (new) | Full 1M run: fresh prefill + bank save, restored questions, watchdogs |
| `scripts/run_final_suite.sh` (new) | Final suite → `logs/p6/final/summary.log` |
| `scripts/run_prefix_gate.sh` | Log directory `D=` overridable |
| `scripts/run_sampler_gate.sh`, `scripts/vision_server_test.sh` (new) | Spec == off across the sampler space; `--vision` server test with the MemAvailable watch |
| `scripts/leak_probe.py`, `tests/leaktrace.c`, `tests/hip_event_probe.cpp` (new) | Heap growth per token; LD_PRELOAD allocation-stack tracer; isolated HIP event-pattern probe |
| `tests/test_server_cpu.py` (new) | pytest (CPU): output parser, tool-call typing, stop strings, effort mapping, snaps, injection, memo |
| `README.md` (new) | What it is, requirements, build, CLI, server, verification, limits |

## 2. Serve mode (`quasar --serve`, `src/serve.hpp`)

### 2.1 Protocol

The engine loads once and then reads one command per line on stdin. stdout carries only the protocol; logs go to stderr.

| Direction | Message | Meaning |
|---|---|---|
| in | `GEN <id> max= temp= top_p= top_k= seed= stop=a,b spec= snap=p1,p2 reuse=0/1 save=0/1 mm=FILE ids=t1,t2,…` | one request (ids last) |
| in | `CANCEL <id>` | stop at the next prefill chunk / spec cycle (also before the request starts) |
| in | `RESET`, `STATS`, `DUMPSTATE <file>`, `QUIT` | empty context; JSON stats; full state dump (gate); exit |
| out | `READY {json}` | after load: max_ctx, spec, drafter, checkpoint slots/MiB, bank, load s, expert slots, VRAM, RSS, warm cap |
| out | `PRE <id> {start, src, prompt, prefilled, reuse_ms, prefill_ms, spec}` | prefix decision (`src` = live / checkpoint / bank / cold) and prefill |
| out | `PROG <id> done total` | prefill progress, ≤ 1/s (the server turns it into SSE keep-alives) |
| out | `TOK <id> t…` | the tokens emitted by one cycle (stop token included) |
| out | `END <id> {reason, gen_tokens, decode_ms, decode_tps, max_new, ctx, spec, steps, accepted, drafted, emitted_per_step, vram_gib, rss_gib, memavail_gib}` | done |
| out | `ERR <id> msg` | refused / failed (`context_length_exceeded: …`); the engine stays usable |

Sampling is per request (temperature, top_p, top_k, seed). The sampler is the CLI's: one seeded draw per emitted
token, so every spec mode produces the same tokens. The stop ids default to `<|im_end|>` 248046 and
`<|endoftext|>` 248044. The drafter can be chosen per request (`spec=off|pld|dflash2|mtp|…+pld`). The model drafter
loaded at start-up is the one given by `--spec`.

### 2.2 Exact prefix reuse

The engine keeps three things:
- **the live state**: the last prompt plus its generated tokens, committed;
- **N checkpoint slots** (default 6). Each is a mapped pinned buffer (~72 MiB with MTP) holding the complete
  non-KV state at a committed position on the live path: FP32 GDN states, conv states, PLE state, the partial KV
  block (frontier unit + raw indexer keys) and the drafter's state. All of it is copied with the `k::copy_bytes`
  kernel (no `hipMemcpyAsync`, lock §9.7);
- optionally **the prefix bank** (NVMe).

A request first computes the longest common prefix (lcp) of its ids with the live history, then takes the first
match below:
1. **Live:** if the whole live history is a prefix of the prompt (a follow-up turn), it continues from the live state.
2. **Checkpoint:** otherwise, the slot with the largest position n ≤ lcp. `Engine::rewind(n, slot)` truncates the KV
   store to n (`KvStore::truncate`: blocks ≥ n are dropped from the hot/warm/cold maps; no byte of a kept block is
   touched), restores the slot's bytes, and trims the history. A slot at exactly the prompt length also stores that
   position's logits, so an identical prompt (regenerate) needs no forward pass at all.
3. **Bank:** if the bank holds a longer prefix, the engine resets and restores it.
4. **Cold:** otherwise, a reset and a cold prefill.

Checkpoints are taken during prefill at the `snap=` marks (the server sends: end of the system/tools block, start of
the last user turn) and at the end of every prompt. They are evicted LRU, with the marks kept preferentially.
Invariant: every valid slot lies on the live path; slots above a rewind point are dropped.

Exactness argument: KV blocks are immutable, and the committed blocks below n are exactly those of any run that
processed the same n tokens. Everything else that defines the state is in the slot. So rewind + prefill(rest) ==
prefill(all), bitwise. This follows from chunked prefill == token-by-token and multi-row == single-row. It is
checked by the serve gate (§4.3): tokens AND full final-state md5 vs a fresh CLI process.

Images: an `mm=` request resets, loads the sidecar's embeddings, and runs with `pld` (or `off`). The next request
resets again, so no state built with image embeddings is ever reused.

Context: a prompt longer than `--max-ctx` gets `ERR … context_length_exceeded` (never truncated). `max` is clamped
to `max_ctx − prompt + 1` and reported as `max_new` / reason `length`.

## 3. HTTP server (`scripts/quasar_server.py`, `scripts/serve.sh`)

Inherited structure (inkling-gfx1200 `inkling_server.py`, lossless parts only):
- one engine child, read by a thread and dispatched through asyncio queues per request id;
- a FIFO lock (one request at a time, keep-alives while queued);
- cancel on client disconnect, with the engine drained before the lock is released;
- `TempGate` (read-only `rocm-smi`; new work waits while the GPU is ≥ 88 °C);
- llama.cpp-style `timings`.

Specific to this model:
- **Encoding:** the model's own `encoding_qwen4.py` + tiktoken BPE (`scripts/qwen4_tok.py`). The README notes that
  the compat Jinja template retokenises differently. `scripts/check_tok.py` shows id-for-id equality with
  `Qwen4Tokenizer.apply_chat_template` on 23 cases, including tools, tool results, every effort, injection attempts
  and the model card's documented sequence.
- **Output parsing:** by token id, as `parse_assistant_response_ids`:
  - `</think>` (248069) ends the reasoning;
  - `<tool_call>` / `</tool_call>` (248058/248059) delimit a call, whose body is parsed with the model's own regexes;
  - parameter values are typed by the tool schema (strings stay raw, the rest goes through `json.loads` with a
    string fallback);
  - `<|im_end|>` ends the turn.

  A streaming UTF-8 detokenizer never splits a character.
- **Reasoning memo:** answer → reasoning (sha1 of content + tool calls). Clients that drop `reasoning_content` get
  it re-inserted. The template keeps past reasoning (`preserve_thinking=True`), so the re-rendered history matches
  the generated tokens and the live state is reused on the next turn.
- **Stop strings:** cut the content stream and hold back a partial match. The engine is then cancelled; tokens
  already generated past the stop are not returned.

## 4. Gates and results

Final binary `build/quasar`, md5 **`3de0401cb44810c5f26026e43a7f9be5`** (built 2026-12-11 04:43 with the
`GpuSignal` fix, §7.1). Everything in this report was run on it: `scripts/run_final_suite.sh` → `logs/p6/final/`
and `scripts/run_1m_p6.sh` → `logs/p6/final/onem/`. The first complete pass on the previous binary (`7c942f9f…`,
per-layer HIP events; `build_dev/quasar` is that binary) is kept in `logs/p6/final_7c942f9f/`. Its gate results were
the same, all PASS; its soak exposed the heap growth. Earlier evidence was snapshotted first:
- `logs/p6/snap_p2_before`;
- `logs/p6/snap_p3_identity_before`;
- `logs/p6/snap_p5_spec_gate_before`;
- `logs/p6/snap_p5_prefix_gate_before`.

### 4.1 Gate table

All on the final binary `3de0401c…`; `logs/p6/final/summary.log` collects them.

| Gate | Result | Log |
|---|---|---|
| Tokenizer == the model's `Qwen4Tokenizer` | **PASS**, 23/23 IDENTICAL | `logs/p6/final/check_tok.log` |
| Server text layer (pytest, CPU) | **9/9 pass** | `logs/p6/final/pytest.log` |
| Spec == spec-off, 256 tokens, every drafter, T 0 and 0.7 | **PASS**, 38/38 tokens + final state IDENTICAL | `logs/p6/final/spec_gate/summary.log` |
| Spec == spec-off, sampler space (card default, top_k 0, tight, hot) | **PASS**, 24/24 IDENTICAL | `logs/p6/final/sampler_gate/summary.log` |
| Prefix-bank restore == fresh | **PASS**, 15 IDENTICAL, corrupted node refused | `logs/p6/final/prefix_gate/summary.log` |
| Phase-3 identity (cache/prefetch/tiles == Phase-2 engine) | **PASS**, 40/40 IDENTICAL | `logs/p3/identity/summary.log` |
| Serve mode == fresh CLI (live/checkpoint/bank reuse, cancel, every spec mode) | **PASS**, 16/16 tokens + final state IDENTICAL; cancel ×2 and over-context PASS | `logs/p6/final/serve_gate.out` |
| HTTP e2e | **29 OK, 0 failed** | `logs/p6/final/server/e2e/summary.log` |
| Refusal check | **0/10 refusals** | `logs/p6/final/refusal.log` |
| Kernel tests | **73/73 PASS** | `logs/p2/kernel_tests.log` |
| Chunked prefill (7/64/512) == token by token | **PASS**, 9/9 IDENTICAL | `logs/p2/run_chunked_prefill.out` |
| **Paged == contiguous** (tiny tiers; default tiers = the B5.6 automatic cap, 5,380 MiB here) | **PASS**, logits IDENTICAL (80 positions) ×2 | `logs/p2/run_paged.out` |
| Replay parity vs the Python FP32 reference (prose/code/story/long) | **PASS** ×4: logits min cos 0.99999990 / 0.99999991 / 0.99999991 / 0.99999996; max KLD 1.40e-6 / 4.40e-7 / 7.20e-7 / 9.87e-7; top-1 75/75, 75/75, 84/84, 184/184; min layer cos ≥ 0.99999989 | `logs/p2/run_replay_parity.out` |
| Decision audit (§8.2) | prose/code/story PASS; long: **3 / 90,690 decisions with relative gap ≥ 1e-3, unchanged** (same three: router L28 pos 716, blocks L23 pos 2157, blocks L11 pos 2211), adjudicated per §8.2 | same |
| Free generation vs reference (greedy) | prose and code: **engine == reference for all 160 tokens** | `logs/p2/run_gen.out` |
| Artifacts vs the Phase 5 snapshot | all engine decision dumps (`*.qdec`), comparison and shadow JSONs, generated ids **byte-identical** to `logs/p6/snap_p2_before` (only timing logs differ) | `logs/p2/replay`, `logs/p2/gen` |
| 64K: mtp+pld == off (128 tokens) | **IDENTICAL** | `logs/p6/final/bench64/` |
| 256K: restored mtp+pld == restored off (128 tokens); needles | **IDENTICAL**; recall 2/2 + q0 | `logs/p6/final/needle256k/summary.log` |
| 1M | **3/3 needles recalled**; restored spec off and restored mtp+pld 128 tokens == fresh DFlash2; fresh output == the previous binary's; VRAM device peak 15.567 GiB; MemAvailable min 5,808 MiB | `logs/p6/final/onem/summary.log` |
| Heap growth per generated token | **1.37 KiB (off), 1.57 KiB (mtp)**; soak anon +26.5 MiB / 20k tokens | `logs/p6/leak_probe_sig2.out`, `logs/p6/final/server/soak/` |

### 4.2 Spec == spec-off with every sampler option

`scripts/run_spec_gate.sh` (256 tokens, `logs/p6/final/spec_gate/summary.log`): **38/38 tokens AND final state
IDENTICAL** to spec-off. It covers:
- prompts: prose, code, the 2.6K long prompt, the copy prompt;
- modes: dflash2, mtp, pld, dflash2+pld, mtp+pld;
- T = 0, and T = 0.7 with seed 4242 at top_k 20 / top_p 0.95;
- tiny paged tiers.

New in Phase 6: `scripts/run_sampler_gate.sh` (`logs/p6/final/sampler_gate/summary.log`) covers the remaining
sampler space on prose and code, 256 tokens, with modes dflash2+pld, mtp+pld and mtp vs off:
- the model-card default (T 1.0, top_k 20, top_p 0.95);
- pure temperature (T 1.0, top_k 0 = full vocabulary, top_p 1.0);
- a tight nucleus (T 0.6, top_k 5, top_p 0.5);
- a hot sampler (T 1.5, top_k 100, top_p 0.99).

Result: **SAMPLER GATE PASS, 24/24 tokens + final state IDENTICAL.**

Side finding: with top_k 0 the host sampler sorts all 248,320 logits per sampled row. That drops decode to 11–26
tok/s for every mode (spec off 11.6–21.6). It is a speed limit only; the server default is the card's top_k 20.

The serve gate (§4.3) and the e2e test (§4.5) repeat the comparison through the serve path:
- serve gate: T = 0.7, regenerate with dflash2 / off / pld / dflash2+pld, and mtp+pld after a bank restore;
- e2e: T = 0.8, top_p 0.95, top_k 20, seed 1234; default (mtp+pld) vs off vs pld → identical text.

### 4.3 Serve-mode exactness gate (`scripts/serve_gate.py`, `logs/p6/final/serve_gate/`)

Two engine sessions, 16 checked requests. Each request's tokens AND the full engine state after it (`DUMPSTATE`
md5) are compared with a fresh CLI process given the same prompt (`--spec off`, same temperature/seed):

| Case | Reuse path | Result |
|---|---|---|
| r1 cold prose | cold | IDENTICAL |
| r2 follow-up turn (prompt + answer + new turn) | live, start 98 | IDENTICAL |
| r3 branch (same system, different question) | checkpoint 35 | IDENTICAL |
| r4 regenerate ×4 at T = 0.7 (dflash2 / off / pld / dflash2+pld) | checkpoint 58 with logits, 0 tokens prefilled | IDENTICAL ×4 |
| r5 2,600-token prompt with snap marks 1000/2000 | cold | IDENTICAL |
| r6 long[:2100] + tail, spec pld | checkpoint 2000 | IDENTICAL |
| r8 after a cancelled request | checkpoint 35 | IDENTICAL |
| r10 `reuse=0`, r11 after `RESET` | cold | IDENTICAL ×2 |
| b1 long prompt, MTP, bank save | cold | IDENTICAL |
| b2 after RESET: long + tail, T = 0.7, mtp+pld | **prefix bank** 2600 | IDENTICAL |
| b3 regenerate spec off | checkpoint 2612 | IDENTICAL |
| b4 follow-up after the bank restore | live 2675 | IDENTICAL |

Also checked:
- cancel after 5 tokens (stops at the next cycle, 7 tokens);
- cancel before start (0 tokens);
- over-context request refused (`context_length_exceeded`).

Session READY:
- dflash2: load 11.2 s, 5,707 expert slots, VRAM 15.47 GiB, RSS 22.57 GiB;
- mtp + bank: VRAM 15.47 GiB, RSS 23.44 GiB.

A dev-binary run (`logs/p6/serve_gate_dev/`) gave the same result. That run also exposed an exit hang, since fixed
(§7).

### 4.4 Tokenizer and server text layer

- `scripts/check_tok.py` (`logs/p6/final/check_tok.log`): **TOKENIZER CHECK PASS**, 23/23 IDENTICAL. It covers 7
  texts and 15 chat renders (3 conversations × efforts off/low/high/xhigh/default, incl. tools, a tool call + result,
  injection attempts), plus the model card's documented id sequence.
- `tests/test_server_cpu.py`: 9/9 pass (output parser under random token chunking, tool-call typing by schema, two
  calls, stop strings, effort mapping and aliases, snap marks, injection, reasoning memo, images refused without
  `--vision`).

### 4.5 HTTP server end to end, refusals, soak, vision

All runs go through `scripts/serve.sh` on 127.0.0.1:8080 (`--max-ctx 262144 --spec mtp+pld`, the defaults). Engine
READY: load 11.5 s, 4,638 expert slots, VRAM 15.47 GiB, RSS 23.45 GiB, automatic warm cap 2.83 GiB.
**Server process RSS: 157–159 MiB** throughout.

**e2e (`scripts/e2e_server.sh`, `logs/p6/final/server/e2e/summary.log`): 29 OK, 0 failed.** It covers:
- health, models;
- non-stream and stream (content, usage, `[DONE]`, reasoning and content deltas);
- every effort (off/none/low/medium/high/xhigh, nested `reasoning.effort`, unknown → 400);
- a tool call (finish `tool_calls`, typed arguments), the tool result turn, streamed `tool_calls` deltas;
- stop strings;
- the same seed twice → identical text; mtp+pld vs off vs pld → identical text at T 0.8 / top_p 0.95 / top_k 20;
  another seed → different text;
- cancel on client disconnect (engine idle afterwards, next request fine);
- over-context → 400 `context_length_exceeded`;
- prefix reuse: a 17,745-token turn 1 (cold prefill 52.9 s, 346 tok/s), then turn 2: **TTFT 0.224 s with reuse vs
  55.8 s with `prefix_reuse=false`**; the reused and cold turn 2 give identical text.

Short-answer request rates through HTTP: 44.6–47.9 tok/s. These answers are short (≤ 100 tokens) and include the
`<think>` block, so spec gains less than in §5.

**Refusal check (`scripts/refusal_check.py`, `logs/p6/final/refusal.log`): 0/10 refusals** on 10 benign prompts
(detector on the first 400 characters; the first 200 characters of each answer are logged).

**Soak (`scripts/soak_server.py`, `logs/p6/final/server/soak/`):** 102 requests in 445 s, 20,217 completion tokens,
6 cancelled by client disconnect, mixed spec modes (per-request `off`, `pld`, default mtp+pld) and prompts 32–600
tokens.

| | old binary `7c942f9f` (events) | **final `3de0401c` (GpuSignal)** |
|---|---:|---:|
| engine RSS, request 10 → 102 | 24.91 → 25.62 GiB (**+728 MiB**) | 24.01 → 24.08 GiB (**+76 MiB**) |
| engine anon (heap), request 10 → 102 | **+623 MiB** | **+26.5 MiB** (+31.4 MiB from request 0, ≈ 1.6 KiB/token) |
| server RSS | 151 → 52 MiB (swapped out) | 158.5 → 158.5 MiB |
| MemAvailable min | 7.16 GiB | 9.07 GiB |
| VRAM max | 15.49 GiB | 15.49 GiB |

The remaining RSS drift beyond the heap (~50 MiB) is warm-tier pages touched for the first time and file pages. The
warm tier is capped, so that part is bounded.

**Vision (`scripts/vision_server_test.sh`, `logs/p6/final/vision/summary.log`).** `serve.sh --vision --max-ctx
32768`: with `--vision` the server reserves 6,246 MiB for the sidecar, so the automatic warm cap drops to its 256
MiB floor.
- Idle MemAvailable with the engine loaded: 9,581 MiB.
- Image request (`shapes.png`, 228-token prompt, 196 image pads): 8.3 s, spec pld. The answer correctly describes a
  green triangle, a red circle, a blue square and the word "QUASAR".
- Sidecar: tower FP32 in 1.7 s, peak RSS 2.55 GiB. MemAvailable minimum during the sidecar run 7,363 MiB. vmstat:
  swap-out bursts up to 170 MiB/s for a few seconds.
- A text request afterwards runs cold (no reuse of the image state).

## 5. Performance table

All runs use the final binary, T = 0, and outputs identical to spec off (checked in every row). VRAM is the engine's
peak; RSS is the engine's at the end.

**Short prompts** (`logs/p6/final/bench/summary.log`; 35–49-token prompts, 256 generated tokens, decode tok/s):

| Prompt | off | dflash2 | mtp | dflash2+pld | mtp+pld | best / off |
|---|---:|---:|---:|---:|---:|---:|
| prose | 42.9 | 56.8 | **63.2** | 55.1 | 60.8 | 1.47× |
| code | 42.3 | **75.9** | 73.5 | 75.0 | 73.8 | 1.79× |
| cyber | 41.0 | 64.6 | **68.2** | 67.3 | 67.9 | 1.66× |

VRAM 14.83 GiB (off) / 15.49 GiB (drafters). RSS 21.5 (off), 22.2 (dflash2), 23.1 GiB (mtp).

**Long context:**

| Context | Prefill | Decode, spec off | Decode, best drafter | VRAM | RSS | Notes |
|---|---|---:|---:|---:|---:|---|
| 64K (65,280 prompt, fresh) | 186.6 s, **349.9 tok/s** (off); 326.3 tok/s (mtp+pld) | 39.3 | **72.3** (mtp+pld, 3.10/step) | 14.83 / 15.49 | 22.8 / 24.4 | warm cap 4.90 (off) / 3.28 GiB (mtp) |
| 256K (261,809 prompt) | 917.6 s, **285.3 tok/s** (dflash2 + bank save) | 36.0 (after a bank restore) | **49.5** (mtp+pld, after restore) | 14.83 / 15.49 | 25.7–26.1 | restores 4.0–12.1 s for 5.2 GiB |
| 1M (1,048,441 prompt) | 5,252 s (87.5 min), **199.6 tok/s** (dflash2 + bank save) | 28.7 (after restore) | 40.7 (mtp+pld, after restore); 23.7 (dflash2, fresh) | 14.83 / 15.49 (device 15.57) | 25.0–26.1 | warm cap 2.92 GiB; cold 19.96 GiB; §6 |

The 256K decodes start from a restored bank. The drafter (MTP) has no context of its own there; its state comes from
the bank node only for the drafter that saved it (dflash2), so mtp+pld gains less than at 64K. All decode rows are
128 tokens with `--no-stop`.

Server (HTTP, short chat answers with reasoning): 44.6–47.9 tok/s; soak average across modes ~45 tok/s
(20,217 tokens in 445 s, including prefill and cancels). Prefix reuse: TTFT 0.22 s vs 55.8 s cold for a 17.7K-token
conversation.

## 6. Full 1M run (deliverable D)

`scripts/run_1m_p6.sh` → `logs/p6/final/onem/summary.log` (+ per-run `*.log`, `.vmstat`, `.vram`, `.memmin`). Final
binary `3de0401c…`. The first pass on the previous binary is in `logs/p6/final_7c942f9f/onem/` and is compared at the
end of this section.

**Setup.**
- `--max-ctx 1048576`, default tier sizing (the B5.6 rule picked a 2.92 GiB warm tier for the fresh run, MemAvailable₀
  26.32 GiB), cold tier on NVMe.
- Prompt from `scripts/needle_prompt.py 1048624 --depths 5,25,50,75,95`: real non-repetitive text (the model
  directory's docs, then the Python standard library sources, each file once), with 5 distinct needles.
- Question prompts are **1,048,441–1,048,444 tokens**: the largest that leave ≥ 128 generated tokens
  (1,048,441 + 128 = 1,048,569 ≤ 1,048,576).

| Run | Result |
|---|---|
| q0 fresh (DFlash2, whole prompt prefilled; bank save of the 1,048,412-token prefix) | **prefill 5,252.3 s (87.5 min), 199.6 tok/s** (one thermal pause at 90 °C); bank node 21,194 MiB saved in 100.2 s; **decode 128 tokens at 23.7 tok/s** (DFlash2, 1.21 tokens/step, verify 42.6 ms/step); needle 0 (5 %) **recalled** ("The access code for the Saturn archive is **4817-QX**.") |
| q2 restored (needle 50 %) | restore 20.69 GiB in 78.2 s, 29 tokens prefilled; answer "147.525 MHz" **recalled** |
| q4 restored (needle 95 %) | restore in 117.1 s (swap churn during the restore, ~190 MiB/s); answer "**Thursday** — at 3:45 pm." **recalled** |
| q0 restored, spec off, 128 tokens | tokens **== q0 fresh (DFlash2)**; restore 32.2 s; **decode 28.7 tok/s** |
| q0 restored, mtp+pld, 128 tokens | tokens **== q0 fresh**; restore 142.5 s (swap churn); decode **40.7 tok/s** (62.5 % acceptance, 2.70 tokens/step; MTP starts without context, the node holds DFlash2 state) |
| **Needle recall** | **3/3** (5 %, 50 %, 95 %) |

**Resources (q0 fresh).**
- VRAM: engine peak 15.487 GiB; rocm-smi device peak 15.567 GiB (< 15.6 GiB).
- Host: RSS 24.99 GiB at the end (25.6–26.1 GiB in the restored runs). MemAvailable minimum 6,817 MiB (2 s sampler)
  and 5,808 MiB over all runs; the required minimum is 2 GiB, so the watchdog never fired.
- Tiers:
  - warm 382,889 blocks (2.92 GiB);
  - cold writes 2,616,320 blocks (19.96 GiB);
  - cold reads 90.5 M blocks over the prefill (through the page cache).
- Thermal: one governor pause at 90 °C (resumed at 68 °C); max sensor 89–90 °C on the memory junction (read-only).
- Swap during the prefill: only **12 of 529** 10-s vmstat samples > 20 MiB/s (max ~310 MiB/s). The previous binary's
  run had 133/618, with a 4.02 GiB warm tier: the smaller automatic cap (MemAvailable₀ was 0.8 GiB lower this time)
  left more room. Restores still churn swap (q4 and mtp+pld: 11–13 of 14–17 samples).

The bank node (21 GiB) and the cold file were deleted at the end (`prefix_bank/` and `kv_cold/` are empty).

**Final binary vs previous binary at 1M.**
- The q0 fresh 128-token output of the final binary is **byte-identical** to the previous binary's (`q0_fresh.tok`).
  Together with the restored runs, **six runs at 1,048,441 tokens of context (three decode paths × two binaries)
  produce the same 128 tokens:** fresh DFlash2, restored spec off, restored mtp+pld.
- Prefill 5,252 s vs 6,162 s; decode (fresh, DFlash2) 23.7 vs 30.0 tok/s (verify 42.6 vs 37.4 ms/step). Restored
  spec off 28.7 vs 8.9 tok/s; restored mtp+pld 40.7 vs 45.1 tok/s.
- These swings most likely track memory pressure and the warm-tier size at the time of the run (2.92 vs 4.02 GiB
  cap, swap churn during restores). An A/B of the two binaries under identical memory conditions at 1M was not run
  (~3.5 h each), so a contribution of the fence change to the fresh-run decode (23.7 vs 30.0 tok/s) is not excluded.
  At short context and at 64K the final binary decodes at the same speed as the previous one (§5, §7.1).

**Honest notes.**
- The prefill took 87.5 min with the final binary (102.7 min in the first pass). The rate falls from ~350 tok/s at 64K
  and ~285 tok/s at 256K to ~200 tok/s averaged over 1M. The sparse-attention indexer scan grows with context, and
  cold-tier reads go through the page cache.
- The 128-token decodes run `--no-stop`. After the answer and `<|im_end|>`, the continuation repeats `<|im_end|>`
  and a short table, which inflates speculative acceptance (mtp+pld 62.5 %). Spec off (28.7 tok/s) and the fresh
  DFlash2 run (23.7 tok/s) are the more representative 1M numbers. ≥ 60 tok/s is not reached at 1M.
- Restores of the 21 GiB node took 32–143 s depending on how much of it had to come back from swap/page cache.

## 7. Problems found and fixed during Phase 6

| Problem | Cause | Fix |
|---|---|---|
| Engine did not exit after `QUIT` (serve gate session 2; the gate SIGKILLed `safe_run.sh` and orphaned `quasar`) | the stdin reader thread blocked in `std::cin` held the stream lock at exit | the reader uses raw `::read(0)` with its own line splitting; the inbox is heap-allocated and never freed; the gate quits with terminate → wait 30 s → kill. Engine now exits in ~2 s |
| `serve.sh` refused to start ("engine running") | `pgrep -f quasar` matched a stale shell whose command line contained the word | `pgrep -x quasar` |
| e2e `[DONE]` check failed | trailing blank SSE line | blank lines ignored |
| Follow-up turns with a system prompt reused less than they could | the snap mark was placed after the effort block only | snap at the end of all leading system blocks + start of the last user turn |
| **Host heap grew 66.5 KiB per generated token** (soak: +623 MiB anon over 20k tokens) | ROCm 7.1 runtime allocations retained per `hipEventRecord` / `hipStreamWaitEvent` in the engine's per-layer fences (BLOCKERS B6.1) | `GpuSignal` fences (§7.1). Now **1.37 KiB/token** |

### 7.1 The host-heap growth (B6.1)

The soak (§4.5) on the first final binary (`7c942f9f…`) showed engine RSS 24.91 → 25.62 GiB over 20,217 tokens.
`scripts/leak_probe.py` (one `--serve` engine, 4 requests × 1000 tokens, anon RSS after each) measured **66.5
KiB/token** with spec off, 43.9 with pld and 38.2 with mtp. That is per forward pass: speculative modes run fewer
passes per token. It is not serve-specific; CLI runs grow the same way, but they are too short to notice.

An LD_PRELOAD heap tracer (`tests/leaktrace.c`) records live blocks by allocation call stack. Over 3000 tokens,
~177 MiB of new live blocks were allocated by `operator new` inside libamdhip64. They came from three per-layer
`hipEventRecord` calls on the compute stream (40 per token each): the router fence and the MoE upload-buffer fence in
`Engine::moe`, and the batch-end fence in `ExpertCache::batch_end`. A further share came from `hipStreamWaitEvent` in
`ExpertCache::wait_copy`. Minimal reproductions of these call patterns in isolation (`tests/hip_event_probe.cpp`)
do not grow, so the root cause inside the runtime was not found.

Fix (`src/gpu_signal.hpp`, only on the default `host_direct` path):
- A one-thread kernel `signal_k` stores an increasing 64-bit sequence number into a fine-grained (coherent) pinned
  host word, between `__threadfence_system()` fences. Kernels on one stream complete in order, so a value ≥ v means
  every kernel enqueued before signal v has finished. These are the same coherent buffers the host-direct path
  already reads.
- The compute-stream fences (router ids, attention and MoE upload buffers, expert-cache batch end) emit a signal and
  the host spins on the word instead of `hipEventRecord` + `hipEventSynchronize`.
- A second signal on the copy stream is emitted after each expert-slot fill (its value equals the copy sequence
  number). The compute stream's dependency on a copy becomes a host wait before the miss-group kernels are enqueued,
  replacing `hipStreamWaitEvent`. The copy stream's dependency on compute (copy-after-use) waits on the host as well;
  it never triggered in the benches (`copy waits on compute 0`).
- No kernel, kernel order or arithmetic changes. Only the fences change.

| Build | off KiB/token | mtp KiB/token | decode off tok/s | decode mtp tok/s |
|---|---:|---:|---:|---:|
| `7c942f9f` (events) | 66.5 | 38.2 | 44.0–44.9 | 56.9–66.4 |
| attempt 1 (compute-stream signals) | 5.9 | – | – | – |
| **final `3de0401c`** (compute + copy signals) | **1.37** | **1.57** | 44.4–45.3 | 57.9–66.5 |

(`logs/p6/leak_probe.out`, `logs/p6/leak_probe_sig.out`, `logs/p6/leak_probe_sig2.out`.)

The remaining ~1.4 KiB/token comes from the per-forward `hipStreamSynchronize`, the logits `hipMemcpyAsync` and the
QSA select sync, all unchanged since Phase 2. That is ~28 MiB per 20k tokens. Because the binary changed, every gate
and measurement in this report was rerun on the final binary (§4). The results from the earlier binary are kept in
`logs/p6/final_7c942f9f/`.

## 8. Failures, skips and weak results (plainly)

- **Heap growth (B6.1):** fixed from 66.5 to ~1.4–1.6 KiB/token, not to zero. The cause inside ROCm was not found;
  the fix avoids the calls that trigger it.
- **1M prefill time varies with memory pressure:** 87.5 min on the final binary, 102.7 min in the first pass
  (B6.2). The first pass was above the 70–95 min estimate.
- **Restore-then-decode at 1M** depends on memory pressure (B6.3): restores took 32–143 s. In the first pass, spec
  off after a restore ran at 8.9 tok/s during heavy swap churn; on the final binary the same run gave 28.7 tok/s.
  1M decode is 23.7–40.7 tok/s, well under 60.
- **1M fresh-run decode** was 23.7 tok/s on the final binary vs 30.0 in the first pass (same tokens). Probably memory
  conditions (smaller warm cap); not isolated by an A/B (§6).
- **Swap bursts** during long prefills (B5.6 residual): up to ~400 MiB/s; 56 of 324 samples > 20 MiB/s at 256K. No
  crawl, no OOM, MemAvailable never below 5.3 GiB, but the page traffic is real.
- **`top_k = 0`** decodes at 11–26 tok/s (B6.4).
- **Speed target ≥ 60 tok/s:** met at short context on prose/code/cyber (63–76 tok/s best mode) and at 64K
  (72.3 tok/s mtp+pld on this prompt); not met at 256K (49.5) or 1M.
- **Vision:** works, but the warm tier drops to its 256 MiB floor while `--vision` is on (the sidecar needs ~6 GiB of
  headroom), so long contexts spill to NVMe sooner; image prompts run cold with spec off/pld only.
- **Not done:** no batching, no hipGraph (B5.1); `tool_choice: required`/named is expressed as a system instruction
  (the template has no forcing control); penalties, `n > 1` and logprobs are refused with 400.
- **§8.2 decision audit item:** 3 / 90,690 on the long prompt, the same three decisions as since Phase 2 (accepted: unchanged, not worse).

## 9. Proposed corrections to ARCHITECTURE_LOCK.md (not edited)

1. §4.2, warm KV tier cap: replace `min(6 GiB, MemAvailable − 2 GiB)` with the Phase 6 rule
   `min(6 GiB, max(256 MiB, MemAvailable₀ − arena − 2 GiB − 256 MiB − 3 GiB page cache − drafter − extras))`
   (measured: 3.3–4.9 GiB on this machine; no thrash at 256K or 1M).
2. §9 item 7 (ROCm 7.1 heap rule): extend it. Per-layer `hipEventRecord` / `hipStreamWaitEvent` in the engine's
   two-stream pattern also leak (≈ 66 KB per forward). Per-layer fences must use `GpuSignal` (coherent host word
   written by a one-thread kernel). No new per-token or per-layer HIP event/marker calls.
3. §11 item 4: the full 1,048,576-context run is done (§6): 1,048,441-token prompts, needles 3/3, VRAM device peak 15.567 GiB, MemAvailable ≥ 5.8 GiB, prefill 87.5 min, decode 23.7–40.7 tok/s, restored == fresh.
4. §11 item 5: superseded by item 1 (automatic sizing fixed; B5.6).
5. New §12 (server rules): one engine, one request at a time; exact token-prefix reuse only (live / checkpoint /
   bank); over-context requests are refused, never truncated; server binds 127.0.0.1 by default; `--vision` reserves
   6.1 GiB for the sidecar.
6. §6 / §11 item 7, expectations: 1M prefill 88–103 min (170–200 tok/s average), depending on memory pressure.

## 10. Reproduce

```bash
scripts/build.sh                                   # -> build/quasar (md5 3de0401cb44810c5f26026e43a7f9be5)
scripts/run_final_suite.sh                         # all sections -> logs/p6/final/summary.log (~2.5 h)
DECODE_MODES="off mtp+pld" scripts/run_1m_p6.sh    # full 1M run (~3.5 h); then SECTIONS=onem scripts/run_final_suite.sh
python3 scripts/leak_probe.py --modes off,mtp --reqs 4 --gen 1000   # heap growth per token
scripts/serve.sh                                   # OpenAI-compatible server on 127.0.0.1:8080
```

## 11. Left on disk

- `build/` (final binary `3de0401c…`), `build_dev/` (the previous binary `7c942f9f…`, `leaktrace.so`,
  `hip_event_probe`; ~6 MiB).
- Logs:
  - `logs/p6/` (~220 MiB): `final/` (this report's evidence), `final_7c942f9f/` (first pass on the previous binary),
    `snap_*` (pre-Phase-6 evidence), leak probes;
  - `logs/p2/`, `logs/p3/identity/`: regenerated by the gates.
- `prefix_bank/` and `kv_cold/` are **empty**: the 21 GiB 1M node, the 5.3 GiB 256K node, the gate banks and all
  cold files were deleted.
- No multi-GB temporaries remain; no file > 500 MiB outside `.git`.
- Tracer dumps (~18 MiB) are in the session scratchpad, outside the repository.
- No server or engine process is running. Nothing was committed.


