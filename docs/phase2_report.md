# Phase 2 report: optimised kernels, three-tier bit-exact KV, chunked sparse prefill, replayed-decision parity

Target: `dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4` on an RX 9060 XT (gfx1200, 16 GB), ROCm 7.1.

The first Phase-2 run was killed by the OOM killer (04:57). The Python reference had reached 27.5 GiB RSS on the
2,224-token replay. The reference was then rebuilt to the ARCHITECTURE_LOCK §8 rules (see §3). **Every number below
comes from the final code.** The sequential driver `scripts/run_all_gates.sh` ran all gates once (10:46–11:48,
log `logs/p2/all_gates.log`), and the follow-up measurements of §5 ran after it.

## 0. Summary

| Gate | Result | Key numbers | Log |
|---|---|---|---|
| 1. Replayed-decision parity, 3 Phase-1 prompts + 2,224-token context | **PASS (all 4)** | worst logit cos 0.99999990, worst KLD 1.40e-6, worst layer-residual cos 0.99999989, top-1 75/75, 75/75, 84/84, 184/184 | `logs/p2/replay/cmp_*.log`, `summary.log` |
| 2. Decision audit (§8.1: replay-mode shadow gap < 1e-3) | **FAIL on `long`** (3 of 90,690 decisions ≥ 1e-3); PASS on prose, code, story | max shadow relative gap 1.727e-3. All 3 shown to be reference FP32 / BF16-key noise (§2.2) | `logs/p2/replay/audit_*.log`, `noise_long.log`, `keycheck_long.log` |
| 3a. Multi-row == single-row, every kernel class | **PASS** 41/41 | M = 2..8, 16, 64 bitwise; also select 32/32 | `logs/p2/kernel_tests.log`, `select_py.log` |
| 3b. Chunked prefill == token-by-token (2,600-token prompt) | **PASS** | logits + full state (GDN / conv / PLE, KV bytes, block keys, frontier) identical for chunk 512 / 64 / 7 vs 1 | `logs/p2/run_chunked_prefill.out` |
| 3c. Paged == contiguous (6,200 prompt + 80 gen, tiny tiers) | **PASS** | 80/80 logit rows bit-identical. Counters: hot evictions 506,845, warm evictions 493,719, cold reads 482,125 | `logs/p2/run_paged.out`, `logs/p2/paged/*.log` |
| 4. Coherent greedy ≥ 128 tokens (prose, code) + free-running agreement with reference | **PASS** | 160/160 tokens = reference on both. Text is coherent. Also 40/40 ×3 and 24/24 (long) | `logs/p2/gen/summary.log`, `logs/p2/replay/summary.log` |
| Python reference RSS < 6 GiB | **held** | peak 2.65 GiB (long replay with score saving); 1.22 GiB on 160-token generation | `[memguard]` lines in every `ref_*.log` |

On the gate-2 failure: in each of the 3 cases where the audit flags a non-tie, the flagged decision flips when only
FP32 rounding changes inside the reference itself, or when only the BF16 key bytes are swapped. One router
decision flips in the reference against itself; the two block-set decisions flip with key bytes alone. The §8.1
threshold of 1e-3 is still below the reference's own noise at long context (§7). By the letter of §8.1 the gate is
reported as failing; no threshold was relaxed.

## 1. What was built

### Engine (C++/HIP, `src/`)

Kernels: wave32 throughout. Every kernel computes each row with a reduction order that depends only on the reduced
index, so M rows together are bit-identical to rows processed one at a time. Build flag `-ffp-contract=off`;
explicit `fmaf` chains.

| File | Role |
|---|---|
| `kutil.hpp` | Device helpers: BF16 / E4M3 / E2M1 decode, DPP wave butterflies, pairwise block trees, `fma8_bf16` 4-chain dot, `rope_cs` (double cos/sin of the FP32 angle). |
| `kernels.hpp` | The Phase-2 kernel API (multi-row contract documented there). |
| `k_dense.hip` | Kernels:<br>• BF16 GEMV/small-GEMM: segmented, so several projections share one launch over the same X; tiles of 1 / 2 / 4 / 8 rows.<br>• Fused residual add + grouped RMSNorm; HC low-rank mixer, now row-tiled so the up weights are loaded once per 8 rows.<br>• Router softmax + top-8, with id-sorted copies; silu·mul; MoE combine.<br>• PLE decode / gate / dilated conv. |
| `k_attn.hip` | Kernels:<br>• GDN causal conv and gated delta rule, with the FP32 state in registers across M tokens, plus the gated norm.<br>• QSA prep: q_norm + RoPE, gate, K/V and raw indexer key into the frontier ring.<br>• Indexer block keys; indexer scores; exact top-512 (radix select, ties → lower block).<br>• Attention over a staging buffer: 3 kernels, 256-key chunks indexed by key position.<br>• Device single-row gather, unit copy, table scatter. |
| `k_moe.hip` | NVFP4 routed experts dequantised in registers: `(e2m1 × e4m3) × s2`, FP32 accumulate, W4A16. Gate+up kernel writes `silu(g)·u`; down kernel; one launch per layer covers every unique expert × its member rows. |
| `kv_store.{hpp,cpp}` | Three-tier paged KV (§2.3). |
| `uring.{hpp,cpp}` | Raw io_uring block file (cold tier; pread/pwrite fallback). |
| `arena.{hpp,cpp}` | VRAM arena with per-category accounting; MemAvailable probe. |
| `engine.{hpp,cpp}` | The forward pass: see "Engine `forward`" below. |
| `main.cpp` | CLI: flags listed under "CLI" below. |

Engine `forward(toks, M, nlogits, resid)` is the row-batch API for prefill chunks (M ≤ 1000) and Phase-4 verify
rows (M ≤ 8). It also provides:
- `commit(n)` / `rollback_to(len)`;
- `Snapshot` / `restore` covering GDN + conv + PLE state;
- `dump_state`;
- decision recording.

Expert handling is a VRAM slot cache: LRU with per-layer pins, 16-record pinned staging ring, one host sync per MoE
layer, and the shared expert runs during that sync. Phase 3 replaces `Engine::expert_record` with the pinned
arena and async copy stream.

CLI options in `main.cpp`:
- KV: `--kv-mode paged|contiguous`, `--kv-hot-*`, `--kv-warm-*`, `--kv-cold-dir`, `--kv-stage-units`, `--host-staging`;
- prefill and dumps: `--prefill-chunk`, `--dump-layers/--dump-from`, `--dump-logits`, `--dump-state[-prefill]`;
- parity and tests: `--record-decisions`, `--repeat-gen` (uncommitted pass → exact rollback → committed pass,
  bitwise compare);
- counters, timings, VRAM / RSS reporting.

### Tests (`tests/`)

| File | Role |
|---|---|
| `kernel_tests.cpp` | 41 checks:<br>• bitwise M-row == single-row for GEMV (7 shapes), add_norm, HC mixer, embed, GDN (stateful, incl. final states), QSA prep + block keys (incl. ring wrap at pos 1,000,003), indexer scores + top-512 (with exact ties), attention over union staging vs per-row staging, router, NVFP4 gate/up/down, combine, PLE (stateful);<br>• FP64 cross-checks of GEMV and NVFP4 decode;<br>• KvStore paged (tiny tiers) vs contiguous staging, key arrays, rollback, device gather. |
| `kernel_bench.cpp` | GB/s per kernel class at M = 1 / 2 / 4 / 8 / 16 / 64, with weights rotated over ≥ 512 MiB. |
| `select_test.cpp` | Ported to the new API, checked by `ref/test_select.py`. |

### Reference and tooling (`ref/`)

| File | Role |
|---|---|
| `qwen4_ref.py` | Rebuilt for bounded memory (§3). Adds replay mode: uses the engine's expert ids / block sets and shadows each decision with its own; free-audit mode; score saving. |
| `ckpt.py` | pread-based, owned tensors, row-range reads; no mmap. |
| `memguard.py` | 6 GiB RSS self-limit:<br>• `RLIMIT_AS` = VmSize + (6 GiB − VmRSS);<br>• a 20 ms watchdog aborts with a clear message;<br>• peak RSS printed at exit.<br>Installed by every entry point: run_ref, compare, audit, noise, keycheck, test_host, test_select, greedy_cmp. |
| `decisions.py` | Reader for the engine's `QDEC0001` decision file. Per position: 40 × 8 routed ids in rank order (prob desc, ties → lower id); per QSA layer, the ascending block set, or −1 when dense. |
| `audit.py` | §8.1 audit: replay-mode shadow disagreements judged at 1e-3; free-mode disagreements listed as clean / downstream, not judged. |
| `noise.py` | Reference-vs-reference FP32 noise: same decisions, different chunking. Reports self-disagreements and boundary-gap movement at every audited point. |
| `keycheck.py` | Provenance of block-set disagreements: BF16 block-key byte comparison of engine vs reference; re-scores each disagreement with the engine's key bytes. |
| `compare.py` | Adds `--layer-gate`: every layer residual cos > 0.99999 at every position. |

### Scripts (`scripts/`)

| Script | Gate |
|---|---|
| `run_all_gates.sh` | Runs everything below in sequence. GPU and Python-reference steps never overlap (§8 item 3). |
| `run_kernel_tests.sh` | 3a |
| `run_chunked_prefill.sh` | 3b |
| `run_paged.sh` | 3c |
| `run_bench.sh` (+ `run_upload_share.sh`) | performance |
| `run_replay_parity.sh` | 1 + 2 (+ noise study) |
| `run_gen.sh` | 4 |
| `long_prompt.sh` | Builds N-token plain-text prompts from the model directory's text files. |

`build.sh` uses `-j 4`.

## 2. Gate details

### 2.1 Gate 1: replayed-decision parity (§7.1)

Procedure:
1. The engine generates greedily and records its decisions.
2. The engine runs teacher-forced over its own sequence. It dumps residuals and logits and records decisions.
3. The reference replays exactly those decisions and dumps.
4. `compare.py --layer-gate 0.99999` compares the two dumps.

The long case is the first 2,200 tokens of the Apache-2.0 license, plus 24 generated tokens. Positions 2040–2223
are dumped, 173 of which have top-512 selection active (≥ 2051). It covers 1,730 QSA block-set decisions.

| case | positions | min logit cos | max KLD | min layer-residual cos | top-1 | gate |
|---|---|---|---|---|---|---|
| prose | 75 | 0.99999990 | 1.400e-6 | 0.99999991 | 75/75 | PASS |
| code | 75 | 0.99999991 | 4.395e-7 | 0.99999994 | 75/75 | PASS |
| story | 84 | 0.99999991 | 7.195e-7 | 0.99999990 | 84/84 | PASS |
| long (2,224) | 184 | 0.99999996 | 9.865e-7 | 0.99999989 | 184/184 | PASS |

Logs: `logs/p2/replay/cmp_{prose,code,story,long}.log` and `.json`, `eng_tf_*.log`, `ref_replay_*.log`.

### 2.2 Gate 2: decision audit (§8.1: replay-mode shadow disagreements must have relative gap < 1e-3)

| case | decisions shadowed | shadow disagreements | max rel gap | ≥ 1e-3 | verdict |
|---|---|---|---|---|---|
| prose | 3,000 router | 2 | 1.05e-4 | 0 | PASS |
| code | 3,000 router | 0 | – | 0 | PASS |
| story | 3,360 router | 0 | – | 0 | PASS |
| long | 88,960 router + 1,730 block sets | 97 (56 router, 41 blocks) | 1.727e-3 | **3** | **FAIL** |

Each of the three flagged decisions was investigated as a possible bug.

**Router L28 pos 716** (relative gap 1.172e-3; probabilities 0.0109295 vs 0.0109167).
- A second reference replay with chunk 16 instead of 64 (identical decisions) gives a gap of **−1.304e-3** at this
  point. The reference on its own flips this decision, toward the engine's choice, purely from torch's FP32 matmul
  blocking.
- Log: `logs/p2/replay/noise_long.log`.

**Blocks L11 pos 2211** (1.727e-3) and **blocks L23 pos 2157** (1.683e-3).
- Both are stable under reference re-chunking (|ΔA−B| 1.6e-6 and 7.6e-5).
- `ref/keycheck.py` takes the reference's own indexer query and swaps in only the engine's BF16 block-key bytes:
  the gaps become **−5.7e-5** and **−2.4e-4**, and the reference then picks exactly what the engine picked.
- The same holds for **all 41 of 41** block-set disagreements on the long case.
- The key bytes themselves differ:

  | comparison | BF16 block-key elements differing | 1-bit | 2-bit |
  |---|---|---|---|
  | engine vs reference | 2.662% (18,946 / 711,680) | 14,330 | 2,595 |
  | reference chunk 64 vs reference chunk 16 | 2.609% (18,565) | 14,108 | 2,499 |

  The histograms are nearly identical. Block keys are rounded to BF16 twice by the mandated cache semantics
  (mean of BF16 raw keys, then after k_layernorm + RoPE). FP32 differences at the 1e-7 level flip about 2.6% of
  those roundings, and a 1-ulp BF16 change in a key moves a block score by ~1e-3 relative.
- Logs: `logs/p2/replay/keycheck_long.log`, `keys_ref_vs_ref_long.log`.

Reference self-noise on the long case (`noise_long.log`), chunk 64 vs 16, with identical decisions:
- router boundary-gap change: median 1.45e-5, p99 2.30e-4, **max 2.48e-3**; 56 self-disagreements;
- block-score boundary-gap change: median 1.15e-4, p99 **2.01e-3**, **max 5.57e-3**; 37 self-disagreements;
- the largest block self-disagreement has relative gap 7.2e-4.

Conclusion: no evidence of a kernel bug. The 1e-3 threshold is below the reference's demonstrated noise on long
contexts, especially for block scores. The gate stays reported as FAIL per §8.1 (see §7).

Free-running mode is reported, not judged:

| run | decisions compared | disagreements | first one (a near-tie) | clean | downstream |
|---|---|---|---|---|---|
| prose | 2,960 | 9 | L27 pos 22, rel 2.4e-6 | 1 | rest |
| code | 2,960 | 2 | L37 pos 23 | 1 | rest |
| story | 3,320 | 3 | L36 pos 37 | 1 | rest |
| long | 88,920 | 8,016 | L17 pos 42, rel 1.96e-5 | 1 | 8,015 |
| gen prose | 8,080 | 11 | L25 pos 167, rel 1.9e-6 | 1 | rest |
| gen code | 8,240 | 9 | L32 pos 27, rel 6.7e-6 | 1 | rest |

In every run, the single clean disagreement is the first one, and it is a near-tie that the reference also flips
against itself under re-chunking: see `noise_*.log` (code L37 pos 23 and story L36 pos 37 are flipped by the
reference itself). Everything after it is downstream: the two states differ from that point on. The long free run
keeps token agreement (24/24) despite 8,015 downstream decision differences.

### 2.3 Gate 3: bitwise checks

**3a. `kernel_tests` 41/41 PASS** (`logs/p2/kernel_tests.log`).
- Every kernel class at M ∈ {2, 3, 4, 5, 7, 8, 16, 64} matches single-row results bitwise.
- GEMV FP64 relative error ≤ 1.5e-8; NVFP4 gate/up 1.7e-9, down 4.6e-8 vs FP64 host decode.
- The KvStore stress run took 1,744 tokens and 400 random gathers, with hot evictions 66,893, warm evictions
  66,538 and cold reads 62,274 (io_uring). Paged staging == contiguous == written bytes, with rollbacks interleaved.
- `select` 32/32 identical to the Python rule, including nb = 65,536 with exact ties.

**3b. Chunked prefill == token-by-token** on a 2,600-token prompt (selection active from position 2051).
- Chunks 512, 64 and 7 are each compared with chunk 1 (`logs/p2/run_chunked_prefill.out`). All are IDENTICAL:
  - 16 logit rows (last prompt position plus 15 generated);
  - the full state after the prompt (121 MB: GDN FP32 states, conv states, PLE state, every committed KV unit,
    indexer block keys, frontier K/V / raw keys / block keys);
  - the state after generation.
- Chunk 1 uses the device single-row staging path; the others use host-built union staging with sub-batching.
  The two paths agree bitwise.

**3c. Paged == contiguous**: 6,200-token prompt + 80 generated tokens, max-ctx 8,192 (`logs/p2/run_paged.out`).
- Tiny tiers were forced: hot 1,536 blocks (12 MiB) shared by 10 layers, warm 4,096 blocks (32 MiB), the rest
  in the cold io_uring file.
- Counters: hot hits 482,676, misses 492,691, evictions 506,845; warm writes 15,690, warm→hot fetches 484,870,
  warm evictions 493,719; cold writes 15,690, cold→warm reads 482,125 (3.77 GiB read).
- Logits of all 80 positions IDENTICAL to contiguous; also identical for default tiers. Generated tokens
  identical.
- Tiny-tier decode runs at 19.95 tok/s after batching cold reads (one sync per ≤ 64-block io_uring batch instead
  of per block; it was 7.75 tok/s before).

### 2.4 Gate 4: coherent generation and free-running agreement (`logs/p2/gen/summary.log`)

| prompt | result | min margin (ref / engine) |
|---|---|---|
| prose: "Write a short essay (about 250 words) on how the printing press changed Europe." | 160 tokens; coherent essay, starting "# The Printing Press and the Transformation of Europe …"; **160/160 tokens = reference** | 0.0123 / 0.0284 |
| code: "Write a Python class implementing a binary search tree …" | 160 tokens; correct `Node` / `BinarySearchTree` classes with docstrings; **160/160 = reference** | 0.0345 / 0.0329 |

Also from the gate-1 runs: prose, code and story 40/40, and long 24/24.

Decoded texts: `logs/p2/gen/eng_{prose,code}.text.txt`.

## 3. Reference memory fixes (§8.1) and peak RSS

Changes:
- Weights:
  - one layer's weights at a time (`Weights.drop()` + `gc.collect()` after each layer);
  - no cross-layer FP32 cache;
  - checkpoint access by `pread` into owned buffers (no mmap, so RSS is only what is in use);
  - `embed_tokens`, `lm_head` and PLE shards read by row ranges.
- Experts: router first; the selected experts are dequantised one at a time and dropped after use (cap 32).
- Prompt processing is layer-major (`Model.prefill`):
  - for each layer, all chunks run in order, then the MoE of all chunks with each selected expert loaded once;
  - the residual stream lives in a disk memmap (`logs/ref_spill/`);
  - KV, raw keys and block keys are preallocated (BF16 storage of BF16-valued data, so exact);
  - residuals are captured and `lm_head` applied (streamed in 16K-row vocabulary slices) only at requested
    positions;
  - scoring is done one row at a time.
- Decode uses the chunk-major `forward`, still one layer at a time.
- Per-(layer, chunk) arithmetic equals the old chunk-major path.
  - Verified: on the prose replay the router probabilities at the audited points are bit-identical to the
    pre-change run (`gap_abs` and the values are equal).
  - The compare numbers are unchanged: cos 0.99999990, KLD 1.400e-6.
- The CPU reference and the HIP engine never run concurrently (scripts are strictly sequential).

Measured peaks (`[memguard]` lines in the logs):

| run | peak RSS |
|---|---|
| long replay with score saving | 2.65 GiB (worst) |
| long replay | 2.24 GiB |
| short replays | 2.21 GiB |
| 160-token free-running generation | 1.22 GiB |
| compare on the long dumps | 1.33 GiB |

All are under the 6 GiB limit. Speed: long-prompt prefill 77 s (was ~270 s); decode ~6.3 s/token, since all dense
weights are reloaded each token.

## 4. Commands

```
scripts/build.sh                       # Release, -j 4, log logs/build.log
scripts/run_all_gates.sh               # everything, sequential; summary logs/p2/all_gates.log
# or individually:
scripts/run_kernel_tests.sh            # logs/p2/kernel_tests.log, select_py.log
scripts/run_chunked_prefill.sh         # logs/p2/chunked/, logs/p2/run_chunked_prefill.out
scripts/run_paged.sh                   # logs/p2/paged/, logs/p2/run_paged.out
scripts/run_bench.sh                   # logs/p2/bench.log, perf_*.log, upload_*.log
scripts/run_replay_parity.sh           # logs/p2/replay/summary.log (+ cmp_/audit_/noise_ per case)
scripts/run_gen.sh                     # logs/p2/gen/summary.log
# key provenance (after run_replay_parity; engine run first, then the reference — never concurrently):
./build/quasar --tokens logs/p2/replay/eng_long.seq.ids --max-ctx 4096 --dump-state S   (via scripts/safe_run.sh)
python3 ref/run_ref.py --tokens logs/p2/replay/eng_long.seq.ids --chunk 64 --replay logs/p2/replay/eng_tf_long.qdec --save-scores P
python3 ref/keycheck.py S P logs/p2/replay/shadow_long.json
```

## 5. Performance (information)

### Decode and prefill

Default config: 4,096 VRAM expert slots (6.75 GiB), hot KV 0.75 GiB, paged KV.

| metric | value | log |
|---|---|---|
| Decode, short context (35-token prompt), experts resident (0 misses) | **23.64 ms/tok = 42.3 tok/s** | `upload_short_warm.log` pass B |
| Decode, short context, first pass (30.6 expert misses / token) | 28.72 ms/tok = 34.8 tok/s | same, pass A |
| Decode at 8.3K context (sparse top-512 active, paged) | **28.21 ms/tok = 35.4 tok/s** (32 misses / token); ≈ 25.9 ms/tok estimated with all experts resident | `upload_8k_warm.log` pass B |
| Decode at 8.3K, contiguous KV | 27.73 ms/tok (128-token pass B), same as paged 27.68 | `perf_8k_contig.log`, `perf_8k.log` |
| Prefill, chunk 512 | 237.6 tok/s (2,600 tokens), 230 tok/s (6,200), 229 tok/s (8,300) | `run_chunked_prefill.out`, `paged/default.log`, `perf_8k.log` |
| Prefill, token-by-token | 42.9 tok/s | `chunked/c1.log` |
| VRAM peak | 12.69 GiB (max-ctx 16K); **13.32 GiB at `--max-ctx 1048576`** (indexer keys 640 MiB) | `perf_8k.log`, `maxctx_1m.log` |
| Engine host memory | anon RSS 0.12–0.21 GiB; total RSS 14–21 GiB is file-backed pages of the read-only model mmap (reclaimable) | `perf_*.log` |

### Expert-upload share of token time

| condition | share / cost |
|---|---|
| Short context, first pass (30.6 misses / token) | **17.7%** |
| `--expert-slots 264` (320 misses / token) | 55% |
| Per-miss cost | 0.089 ms per 1.77 MB record (≈ 19.9 GB/s effective, host pack + same-stream DMA) |
| 8.3K prefill | 113,125 expert misses; host pack 10.8 s; MoE waits 20.3 s of 36.2 s |

Prefill is dominated by expert uploads: 4,096 slots hold 40% of the 10,240 experts, and every 512-token chunk
routes to nearly all of them. That is the Phase-3 target (pinned arena + async copy stream).

### Per-kernel GB/s (`logs/p2/bench.log`)

Bytes are those the kernel must read (weights + activations). The card's peak is about 320 GB/s.

| kernel class | M=1 | M=8 | M=64 (prefill tile) |
|---|---|---|---|
| GEMV GDN in_proj 12352×2048 | 307 GB/s (165 µs) | 282 GB/s | 36 GB/s (1.42 ms = 22 µs/row) |
| GEMV GDN out / QSA o_proj 2048×4096 | 294 | 254 | 42 |
| GEMV QSA q\|k\|v\|idx 9856×2048 | 305 | 278 | 36 |
| GEMV HC down+inject 260×8192 | 252 | 157 | 52 |
| GEMV router+shared g/u 1281×2048 | 264 | 192 | 41 |
| GEMV shared down 2048×512 | 110 | 150 | 33 |
| GEMV lm_head 248320×2048 | **318** | 295 | 36 |
| HC up+sigmoid+mix 8192×256 | 238 | 76 | – |
| MoE NVFP4 total (8 routed per row; M=8: 40 unique experts) | 239 (59 µs) | **315** | – |
| GDN recurrence + gated norm (state read+write 4 MiB) | 171 | 35 (8 sequential tokens) | – |
| QSA attention, 2,051 keys | 72 (58 µs) | 156 | – |
| Indexer scores, nb = 65,536 | 443 (L2-resident) | 55 | – |
| Indexer exact top-512, nb = 65,536 | 134 µs | 151 µs | – |

M=1 GEMVs run at 92–99% of peak. M = 2..8 is nearly free: weight-bound, for Phase-4 verify. The prefill tile
(M > 8) reuses weights 8× but is limited by activation re-reads. A register-blocked 8-row × 2/4-output variant was
tried; it was slower (1.9–3.2 ms for in_proj M=64) because of register pressure, so it was removed. An LDS-staged
GEMM keeping the same per-output reduction order is the open item for faster prefill.

## 6. What failed or was not done

- **Gate 2 (§8.1) FAIL on the long case:** 3 of 90,690 shadowed decisions have a relative gap ≥ 1e-3 (max
  1.727e-3). §2.2 attributes all 3 to FP32 / BF16-key noise that the reference shows against itself. They are
  reported as failing per the rule; nothing was relaxed.
- Prefill throughput (~230 tok/s) is limited by expert re-uploads and by the 8-row prefill tile. No LDS GEMM yet.
- HC up-mix and the GDN recurrence are weak at M = 8 (76 and 35 GB/s). They are correct and bitwise, but not
  optimised for verify rows.
- Phase-4 taps (after layers 19/23/27/31/35) are not implemented as an API. The capture point exists: the
  residual capture in `Engine::forward`, used by `--dump-layers`.
- The reference decodes at ~6.3 s/token, because of the one-layer-at-a-time rule.
- hipGraph was not attempted (the §-known negative result was respected).

## 7. Things in ARCHITECTURE_LOCK.md found wrong (with evidence)

1. **§7.1 item 2** (relative gap < 1e-5, all free-running disagreements must be near-ties) was wrong in two ways.
   The coordinator has since replaced it with §8.1, based on these Phase-2 measurements.
   - (a) The reference disagrees with itself under re-chunking at relative gaps up to 6.7e-5 at short context.
   - (b) Downstream free-running disagreements cannot be judged at all.
2. **§8.1's 1e-3 is still below the reference's own noise at long context.**
   - Reference vs reference with identical decisions, chunk 64 vs 16, on the 2,224-token case: the router boundary
     gap moves by up to 2.48e-3; block-score gaps move by up to 5.57e-3, with p99 2.01e-3 (`noise_long.log`).
   - A router decision at rel 1.17e-3 is flipped by the reference itself.
   - Block-set decisions are governed by BF16 rounding of the cached keys. Engine and reference differ in 2.66% of
     key elements, exactly as reference and reference do (2.61%). Swapping only the key bytes reproduces the
     engine's choice in 41/41 cases.
   - Suggested amendment: judge block-set shadow disagreements by key provenance (`ref/keycheck.py`: does the
     reference with the engine's key bytes choose like the engine?). Set the router tolerance from the measured
     self-noise maximum, e.g. 1e-2 relative, or require that the reference flips the same decision under
     re-chunking.
3. **§8 item 4**, "pinned arena 16.9 GiB": Phase 2 has no pinned expert arena (that is Phase 3). The engine
   enforces the rest of the rule: warm pool cap + 256 MiB engine pinned buffers ≤ MemAvailable − 2 GiB at start,
   else it refuses to start (`KvStore` constructor).

## 8. Files changed / added (uncommitted)

- Modified:
  - `CMakeLists.txt`, `scripts/build.sh` (coordinator: -j 4), `ARCHITECTURE_LOCK.md` (coordinator);
  - `src/engine.{hpp,cpp}`, `src/kernels.hpp`, `src/main.cpp`;
  - `tests/select_test.cpp`;
  - `ref/{qwen4_ref,run_ref,compare,ckpt,test_host,test_select,greedy_cmp}.py`.
- Deleted: `src/kernels.hip` (Phase-1 kernels).
- Added:
  - `src/{kutil.hpp, k_dense.hip, k_attn.hip, k_moe.hip, kv_store.{hpp,cpp}, uring.{hpp,cpp}, arena.{hpp,cpp}}`;
  - `tests/{kernel_tests,kernel_bench}.cpp`;
  - `ref/{memguard,decisions,audit,noise,keycheck}.py`;
  - `scripts/{run_all_gates,run_kernel_tests,run_chunked_prefill,run_paged,run_bench,run_upload_share,run_replay_parity,run_gen,long_prompt}.sh`;
  - this report.
- `logs/` is 166 MB.
