# Phase 3 report: pinned expert arena, VRAM slot cache with async misses, hot-expert profile, PLE prefetch, lossless prefill speed-up

Target: `dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4` on an RX 9060 XT (gfx1200, 16 GB), ROCm 7.1. Phase-2 baseline is commit
`bc7f21e` (built into `build/p2/quasar` from `git archive`). **Every number below comes from the final Phase-3 code**
(`build/quasar`, frozen copy `build/p3final/quasar`), unless a line says otherwise.

## 0. Summary

| Gate | Result | Key numbers | Log |
|---|---|---|---|
| 1. Bit-identity vs Phase 2 | **PASS** 40/40 | Every position (prompt + 64 generated) of 2 prompts (35 and 2,600 tokens): 40 layer residuals + logits identical. 512-row-chunk runs: logits, state after prompt, state at end identical. 8 configs: tiny16, auto, profile, LFU, LFU+profile, no prefetch, prefetch every forward, pageable arena | `logs/p3/identity/summary.log` |
| 2. `run_all_gates.sh` | **PASS** except the documented §8.2 audit item, **unchanged** (not worse) | 6/6 scripts rc=0 (14:16–15:25):<br>• kernel tests 56/56 + select 32/32;<br>• chunked prefill identical;<br>• paged == contiguous (tiny + default tiers);<br>• replay parity PASS ×4;<br>• greedy 160/160 == reference (prose, code).<br>Long-case audit: 3 of 90,690 decisions ≥ 1e-3, max 1.727e-3, byte-identical `audit_long.log` to Phase 2 | `logs/p3/all_gates.log`, `logs/p2/*.out` |
| 3. Kernel tests, multi-row kernels touched | **PASS** 56/56 (Phase 2: 41) | New prefill GEMM tile == Phase-2 8-row tiles == single row for M up to 200 on all 7 GEMV shapes; HC prefill path; KV gather with direct tier-2 reads | `logs/p3/kernel_tests.log` |
| 4. Benchmark table | done (4K / 64K / 256K) | prefill 396 / 372 / 263 tok/s, decode 37.4 / 37.1 / 35.6 tok/s, VRAM peak 14.91–14.92 GiB, 256K run 17 min | `logs/p3/bench/summary.log` |
| 5. Start-up time and host memory | done | load 9.6–9.8 s (13.5 s first run, cold page cache), arena 4.9–5.9 s; RSS 21.5 GiB, MemAvailable 26.6 → 9.5 GiB | `logs/p3/startup/*.log`, `logs/p3/smoke1.log` |

Headline numbers:
- **Prefill** (512-row chunks):
  - 406 tok/s on the 2,600-token prompt (gate-1 `auto big`). Phase 2 measured 237.6 tok/s on the same prompt (+71 %).
  - 396 tok/s at 4K, 372 at 64K, 263 at 256K.
- **Plain decode, all experts resident** (repeat-gen pass B, `logs/p2/run_bench.out` from gate 2):
  - 23.63 ms/token = **42.3 tok/s** short, identical to Phase 2's 23.64 ms;
  - 24.56 ms/token = **40.7 tok/s** at 8.3K (Phase 2: 28.21 ms with 32 misses/token).
- **Plain decode with real misses** (fresh cache, profile preloaded): 37.4 / 37.1 / 35.6 tok/s at 4K / 64K / 256K. 8.3K prefill is 392 tok/s (Phase 2: 229).
- **Decode hit rates** are 92.6–95.1 % at auto slots (5,396 experts, 8.89 GiB), 16–24 misses/token.
- **VRAM** is flat: 14.836 GiB engine / 14.91–14.92 GiB device-level from 4K to 256K, and 14.836 GiB at 1M `--max-ctx`, with 800 MiB left for DFlash2.
- **Found and fixed:** a host-heap leak in the ROCm 7.1 runtime (~0.3–2.6 KB per `hipMemcpyAsync`/event). It pushed the first 256K run into swap. Expert fills are now kernel copies (§4.1).
- **PLE layer-1 host wait** in decode is 0.15 ms (4K), 0.24 ms (64K) and 0.0001 ms (256K). It is not 0 at short context (§5).

## 1. What was built

### 1.1 Files

| File | Role |
|---|---|
| `src/host_arena.{hpp,cpp}` (new) | Deliverable A. `HostArena` holds all 10,240 expert records (1,769,728 B each, 16.877 GiB) in host memory, in VRAM-slot layout.<br>• Pinning: `hipHostMalloc` in 40 per-layer chunks of 256 records (`ulimit -l` is 8 MiB, so nothing else can pin). A chunk that cannot be pinned falls back to pageable memory; the copies from it then go through a pinned double buffer. `--arena-pageable-layers N` forces this for tests.<br>• Refuses to start, with a message, unless MemAvailable ≥ arena + reserve.<br>• Fill: 122,880 tensor pieces sorted by (shard, offset), read in 32 MiB windows by 4 threads with O_DIRECT, then scattered by memcpy. Records are byte copies of the checkpoint. If O_DIRECT is refused, falls back to buffered reads + `posix_fadvise(DONTNEED)`.<br>• `verify(n)` byte-compares records against `pack_expert` (`--arena-verify N`); `checksum()` (FNV-1a). |
| `src/expert_cache.{hpp,cpp}` (new) | Deliverables B, C (host side), D.<br>• `ExpertCache`: VRAM slots in the device arena. O(1) lookup via `slot_of_[layer*256+e]`. LRU is an intrusive list; LFU is an ordered set of (count, tick, slot).<br>• Pinning: a slot used by the batch in flight carries `pin_epoch == epoch` and is never a victim.<br>• One copy stream with per-copy events (ring of 1,024). Records are copied by `k::copy_bytes`, a 16-block copy kernel that reads pinned host memory; it replaces `hipMemcpyAsync` (§4.1). Cross-stream rules: use-after-copy via `hipStreamWaitEvent`; copy-after-use via the slot's last-use event, waited on only when that use is not yet known complete.<br>• `prefetch()`.<br>• Profile file `QXPROF01` (per-(layer, expert) use counts): load, `preload_hottest` in profile order, save on clean exit (tmp + rename).<br>• Statistics are split by phase. |
| `src/engine.{hpp,cpp}` | • Start-up order: MemAvailable → arena → warm-KV budget → dense upload (page cache dropped per tensor) → KV store → slot cache, sized **last**.<br>• New `moe()`: router (+ predicted router of L+1) → one host sync for the ids while the GPU runs the shared expert → per sub-batch of ≤ slots experts: acquire, launch hits, launch misses in groups of 4 after their copy events → prefetch → combine in fixed id order.<br>• PLE reads submitted before layer 0, reaped at layer 1.<br>• Per-category GPU event timing (`--timing`, `--timing-sample N`).<br>• Taps API for layers 19/23/27/31/35. |
| `src/k_dense.hip`, `src/kernels.hpp` | Deliverable F. New `gemm_tile_k` for M > 8 (prefill): 8 rows × 32 outputs per block, X staged in LDS (double buffered), each weight value loaded once per 8 rows. Same per-lane `fma8_bf16` 4-chain / `sum4` / wave butterfly order as `gemv_k` (§2.3). HC mixer prefill path: `silu(d/4)` computed once per row (`hc_act_k`) instead of once per output column. `kMaxSegs` 4 → 5 (predicted router segment). |
| `src/kv_store.{hpp,cpp}` | • `host_budget_bytes` caps the warm tier from the engine's start-up budget.<br>• `warm_direct` (default on): a host gather reads tier-2 blocks straight from pinned host memory with the batched copy kernel. Phase 2 issued one 8 KiB `hipMemcpyAsync` into tier 1 per block. The warm pool is allocated `hipHostMallocCoherent`. Copies before an io_uring refill are flushed first, so no launched copy can read a recycled slot.<br>• In the same mode, commit-time tier-2 writes are batched into one copy kernel per layer instead of one 8 KiB `hipMemcpyAsync` per block. Before an eviction, a pending batch is launched first (§4.1). |
| `src/ple.{hpp,cpp}` | Deliverable E: async `submit()` / `wait()` on the io_uring ring (4,096 entries, fallback 64). |
| `src/safetensors.{hpp,cpp}` | `drop_pages()`: `madvise(DONTNEED)` + `posix_fadvise(DONTNEED)` after upload, so the 4.3 GiB of dense weights do not stay in the page cache. |
| `src/main.cpp` | New flags (§6). Reports: `[arena]`, `[cache]`, `[timing]`, and a machine-readable `[stats] key=value …` line. |
| `tests/kernel_tests.cpp`, `tests/kernel_bench.cpp` | 56 checks (§2.3); tile benchmark vs Phase-2 tiles. |
| `tests/hip_leak_probe.cpp` (new, not in CMake) | ROCm runtime host-heap leak probe (§4.1). |
| `scripts/run_p3_identity.sh` | Gate 1. |
| `scripts/qdump_hash.py` | Hashes every position of a `--dump-layers` stream read through a FIFO, so no multi-GB dump is written. |
| `scripts/build_profile.sh OUT [GEN]` | Deliverable D helper: runs 4 chat prompts + a 3,000-token text prompt with `--expert-profile OUT`. |
| `scripts/run_cache_policy.sh` | LRU / LFU / profile / slot count / prefetch / miss-group comparison. |
| `scripts/run_bench_ctx.sh` | Deliverable H. |
| `scripts/long_text_prompt.py`, `scripts/long_prompt.sh` | Prompts over 12K tokens: model-dir documents + Python stdlib sources, distinct files, no repetition. |
| `.gitignore` | `profiles/`. |

### 1.2 Design decisions with evidence

- **Slot auto-sizing** is computed last, from the device-level used VRAM: `slots = floor((min(ceiling 15.6 GiB, total − 150 MiB) − used − reserve 800 MiB) / 1,769,728 B)`.
  - 4K context: 5,396 slots (8.894 GiB); 1M `--max-ctx`: 5,017 slots (8.269 GiB). The difference is the 640 MiB indexer key array (§4).
  - The copy stream costs **2.0 MiB**, measured by device used before/after its first copy.
- **Policy: LRU is the default.** LFU at best ties LRU on decode (short prompt, no profile: 38.75 vs 38.59 tok/s) and is up to 27 % slower everywhere else (§3.2). Counts accumulated over prefill rows, or loaded from a profile, keep stale experts resident while newly hot ones are evicted. LFU's only gain is +3–4 % prefill at auto slots.
- **Prefetch: on for prefill forwards only** (`--prefetch prefill`, the default; `router` = every forward, `none`).
  - Next-layer prediction (layer L+1's router applied to layer L's input) cuts prefill misses from 10.4 to 2.55 per token and gains ~4 % prefill.
  - In decode it *costs* 3–11 % tok/s, because wrong predictions queue on the single FIFO copy stream ahead of the next layer's demand misses (§3.2). The spec said keep it only where it helps.
- **Miss group 4** (misses launched in groups of 4 as their copies land): 1 → 404 tok/s prefill, 4 → 421, 16 → 423. 4 is kept.
- **No prebuilt arena file.** Start-up is acceptable: the arena takes 4.9–5.9 s at 5.6–6.4 GB/s from NVMe (O_DIRECT).

## 2. Gates

### 2.1 Gate 1: bit-identity vs Phase 2 (`scripts/run_p3_identity.sh`, log `logs/p3/identity/summary.log`)

- Inputs: `short` = 35-token chat prompt (`logs/parity/prose.prompt.ids`); `long` = 2,600 tokens of plain text, so the top-512 block selection is active (context > 2,048).
- Each config ran 3 times:
  - **dump runs**: 8-row forwards, 64 generated tokens, `--no-stop`. The 40 layer residuals + logits of **every** position were md5-hashed from the FIFO stream: 98 positions (short) and 2,663 (long).
  - **big runs**: 512-row chunks, where all 256 experts of a layer are active. Last-prompt + generated logits, the full state after the prompt and the full state at the end (GDN/conv/PLE states, KV units, indexer keys) were compared byte for byte.
- The profile for `prof` was built from **other** prompts (`build_profile.sh`).

| Config vs Phase 2 | short (98 pos.) | long (2,663 pos.) | chunk-512 logits | state after prompt | state at end | decode tok/s (long dump) |
|---|---|---|---|---|---|---|
| tiny16 (`--expert-slots 16`) | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | 21.4 |
| auto (5,396 slots) | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | 35.0 |
| prof (auto + profile preloaded) | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | 34.9 |
| lfu | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | 32.5 |
| lfu_prof | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | 33.3 |
| nopref | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | 35.0 |
| pfall (prefetch every forward) | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | 33.5 |
| page (8 pageable arena layers, 400 slots) | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | 24.3 |

Three earlier full runs of this gate also passed, on intermediate binaries:
- before the prefill tile and the HC change: `logs/p3/identity_pretile/` (35/35);
- before the `prefill` prefetch mode: `logs/p3/identity_prev/` (35/35);
- before the copy-kernel leak fix of §4.1: `logs/p3/identity_prev2/` (40/40).

### 2.2 Gate 2: `scripts/run_all_gates.sh`

`scripts/run_all_gates.sh` ran once on the final binary, 14:16–15:25 (`logs/p3/all_gates.log`). All six scripts returned rc=0.

| Step | Result | Log |
|---|---|---|
| run_kernel_tests | 56/56 PASS; indexer selection 32/32 identical to the Python rule | `logs/p2/kernel_tests.log`, `select_py.log` |
| run_chunked_prefill | chunk 512 / 64 / 7 == token-by-token (logits, state after prompt, full state): **PASS** | `logs/p2/run_chunked_prefill.out` |
| run_paged | paged (tiny tiers and default) == contiguous, 80 logit rows; generated tokens identical: **PASS** | `logs/p2/run_paged.out` |
| run_bench | short pass B 23.63 ms/tok, 0 misses (P2 23.64); 8.3K pass B 24.56 ms/tok (P2 28.21); 8.3K prefill 392 tok/s (P2 229); rollback bit-exact | `logs/p2/run_bench.out` |
| run_replay_parity | prose / code / story / long **GATE PASS** (same cos / KLD as Phase 2, e.g. prose min cos 0.99999990, max KLD 1.400e-6) | `logs/p2/replay/summary.log` |
| §8.2 decision audit | prose / code / story **PASS**; long: **3 of 90,690 replay-mode decisions ≥ 1e-3 (max 1.727e-3) → FAIL by number, as in Phase 2** | `logs/p2/replay/audit_long.log` |
| run_gen | greedy 160/160 == reference for prose and code; text coherent | `logs/p2/gen/summary.log` |

Not worse: the Phase-2 logs were snapshotted to `logs/p2_phase2_snapshot/` before this run. Compared with it, ignoring the memguard RSS lines:
- `audit_long.log`, `audit_prose.log` and `cmp_{prose,code,story,long}.log` are byte-identical;
- the engine token sequences of all four replay cases and both 160-token generations are identical.

This follows from gate 1: the engine output is bit-identical to Phase 2.

### 2.3 Gate 3: kernel tests (`build/kernel_tests`, log `logs/p3/kernel_tests.log`): 56 passed, 0 failed

New or extended for the kernels touched in Phase 3:
- **GEMV / prefill GEMM tile, 7 weight shapes** (GDN in_proj, QSA q|k|v|idx, out/o_proj, HC down+inject, router+shared, shared down, PLE key|value):
  - M ∈ {2..9, 16, 64, 100, 137, 200} == single row, bitwise;
  - "prefill tile (M=200) == Phase-2 8-row tiles", bitwise, with the Phase-2 path forced by `set_gemm_tile(false)`;
  - FP64 relative error ≤ 1.4e-8.
- **HC mixer prefill path** (precomputed `silu(d/4)`, M = 16/64/100): mixed and inject == single row.
- **KV gather in both modes** (direct tier-2 reads, and the Phase-2 tier-1 fill), tiny tiers, cold file, rollbacks:
  - staging == contiguous == written bytes;
  - hot / warm eviction and cold reads all exercised (warm-direct units > 0 only in the new mode).

Why the tile is bit-identical:
- each lane owns k = 8·lane + 256·i;
- per output it runs the same 4 `fmaf` chains in ascending i, then `sum4`, then the same xor-16/8/4/2/1 butterfly;
- only *where* X comes from (LDS instead of global) and *how many* outputs a wave handles change. The arithmetic per (row, output) is unchanged.

The MoE path needs no new kernel test:
- per-(row, expert) outputs of `moe_gateup` / `moe_down` do not depend on which other experts share the launch;
- `moe_combine` sums in id-sorted order.

Splitting into hits, misses, groups and sub-batches is therefore placement only. Gate 1's tiny16 (constant sub-batching) and page configs prove it end to end.

Kernel benchmark (`logs/p3/kernel_bench.log`, µs per call):

| Shape | M=64 new | M=64 P2 tile | M=512 new | M=512 P2 tile | speed-up @512 |
|---|---:|---:|---:|---:|---:|
| GDN in_proj 12352×2048 | 694 | 1,394 | 5,418 | 11,292 | 2.08× |
| QSA q\|k\|v\|idx 9856×2048 | 555 | 1,105 | 4,349 | 9,024 | 2.07× |
| out_proj / o_proj 2048×4096 | 230 | 468 | 1,683 | 3,826 | 2.27× |
| HC down+inject 260×8192 | 90 | 123 | 601 | 958 | 1.59× |
| router+shared 1281×2048 | 88 | 145 | 616 | 1,061 | 1.72× |

M ≤ 8 (decode / verify) still uses the Phase-2 `gemv_k` unchanged.

## 3. Benchmarks

### 3.1 Context sweep (`scripts/run_bench_ctx.sh`, `logs/p3/bench/`)

Setup:
- paged KV, default tiers;
- `--max-ctx` sized per context;
- auto slots, LRU, default prefetch, profile `profiles/bench.qprof` (built by `build_profile.sh`, not modified);
- 128 greedy tokens, `--no-stop`;
- prompts: real distinct text.

Timing: every prefill chunk and every 8th decode forward is GPU-event timed. Device VRAM is the rocm-smi peak sampled every 2 s.

| Context (prompt tokens, `--max-ctx`) | 4K (3,968, 4,096) | 64K (65,280, 65,536) | 256K (261,888, 262,144) |
|---|---:|---:|---:|
| Wall time of the run (incl. ~10 s load) | 26 s | 190 s | 1,016 s (17 min) |
| **Prefill tok/s** (512-row chunks) | **395.7** | **372.2** | **262.7** (996.9 s) |
| **Decode tok/s** (128 tokens, greedy) | **37.39** | **37.08** | **35.62** |
| Decode GPU ms/token, total | 26.39 | 27.17 | 28.23 |
| GDN | 8.01 | 8.00 | 8.01 |
| HC | 3.50 | 3.49 | 3.53 |
| QSA (incl. KV gather) | 3.28 | 4.08 | 5.10 |
| lm_head | 3.31 | 3.31 | 3.31 |
| experts hit / miss | 2.66 / 0.50 | 2.57 / 0.32 | 2.60 / 0.33 |
| router / shared / MoE sync | 1.71 / 1.33 / 0.82 | 1.67 / 1.24 / 0.72 | 1.67 / 1.25 / 1.23 |
| DMA wait / combine / PLE | 0.62 / 0.41 / 0.17 | 0.41 / 0.41 / 0.93 | 0.51 / 0.52 / 0.17 |
| Prefill GPU ms/token, total | 2.51 | 2.66 | 3.64 |
| Largest prefill items | GDN 0.85, experts 0.62 + 0.17, HC 0.32, QSA 0.28, DMA wait 0.13 | GDN 0.88, experts 0.66 + 0.16, QSA 0.40, HC 0.32, DMA wait 0.12 | QSA 0.94, GDN 0.90, experts 0.73 + 0.11, DMA wait 0.45, HC 0.34 |
| Decode hit rate / misses per token | 92.6 % / 23.8 | 95.1 % / 15.6 | 95.0 % / 16.1 |
| Prefill hit rate / misses per token | 81.6 % / 2.39 | 79.7 % / 2.84 | 79.3 % / 2.91 |
| Expert bytes over PCIe | 103 GiB | 1,690 GiB | 6,767 GiB |
| PLE host wait at layer 1, decode / prefill chunk | 0.147 / 8.0 ms | 0.237 / 5.6 ms | 0.0001 / 5.5 ms |
| Device VRAM peak, rocm-smi (incl. 0.08 GiB compositor) | 14.912 GiB | 14.914 GiB | 14.922 GiB |
| Engine device VRAM at end (hipMemGetInfo) | 14.836 GiB | 14.836 GiB | 14.836 GiB |
| Indexer key array / expert slots | 2.5 MiB / 5,396 | 40 MiB / 5,396 | 160 MiB / 5,301 |
| Host RSS at end (anon) | 21.64 GiB (0.15) | 23.07 GiB (0.29) | 26.67 GiB (0.20) |
| MemAvailable start → end | 27.29 → 9.92 GiB | 27.30 → 8.45 GiB | 26.95 → 4.78 GiB (min 4.58) |
| KV tier 1 (hot, 98,304 blocks = 768 MiB VRAM) | holds every block (hits 262K, 0 misses) | full; 65,206 evictions | full; 556,726 evictions |
| KV tier 2 (warm, pinned, cap 786,432 blocks = 6 GiB) | 16,384 blocks allocated (128 MiB) | 163,840 blocks (1.25 GiB); 673K direct reads | 655,360 blocks (5.0 GiB); 40.9M direct reads (312 GiB over PCIe) |
| KV tier 3 (cold file) | not engaged | not engaged | not engaged |

Logs: `logs/p3/bench/ctx_{4k,64k,256k}.log`, `vram_*.log`, `summary.log`, `memwatch.log`.

- **VRAM is flat.** The device total moves by 10 MiB from 4K to 256K. Expert slots absorb the indexer array: 5,396 → 5,301 slots at 256K, 5,017 at 1M (§4).
- **Prefill falls at 256K** because QSA (top-512 block selection, gather and attention) grows from 0.28 to 0.94 ms/token. DMA wait also grows (0.13 → 0.45), from host gathers reading tier-2 blocks over PCIe.
- **Decode** loses only 4.7 % from 4K to 256K.
- **Host memory at 256K:**
  - MemAvailable stayed ≥ 4.58 GiB, above the 2 GiB reserve.
  - The 6 GiB warm cap holds a 256K context without the cold tier.
  - The system's SwapFree fell from 4.39 to 3.71 GiB during the run. The engine had 0.36 GiB of cold start-up pages swapped out; it was not thrashing.
- **Temperature.** The GPU junction reached 93 °C during the 64K/256K prefills (edge 67 °C, memory 72 °C, 155 W). `scripts/run_bench_ctx.sh` now waits for < 75 °C between cases, because `safe_run.sh` refuses to start at ≥ 88 °C. That refusal happened once (`logs/p3/bench/summary_leak.log`).
- **The first 256K attempt was stopped** because of a host-heap leak in the ROCm runtime (§4.1). Every number above is from the fixed binary.


### 3.2 Cache policy, profile, slot count, prefetch, miss group (`scripts/run_cache_policy.sh`, `logs/p3/policy/summary.log`)

Workloads:
- `long` = the 3,968-token text prompt (512-row chunks) + 128 tokens;
- `short` = the 35-token chat prompt + 128 tokens.

`cold` = no profile. These runs used `--prefetch router` on every forward, the default before this comparison. They also used `hipMemcpyAsync` expert fills, which were replaced in §4.1 at a prefill cost of ~2 %; the relative ranking is unaffected.

| Slots | Policy | Profile | long prefill tok/s | long decode tok/s | long dec hit % / misses/tok | short decode tok/s | short dec hit % / misses/tok |
|---|---|---|---:|---:|---|---:|---|
| auto 5,396 | LRU | cold | 416.5 | 36.17 | 95.3 / 15.2 | 38.59 | 96.9 / 9.9 |
| auto 5,396 | LRU | profile | 421.4 | 36.58 | 95.3 / 15.2 | 38.96 | 97.3 / 8.7 |
| auto 5,396 | LFU | cold | 435.1 | 32.23 | 90.4 / 30.7 | 38.75 | 97.0 / 9.5 |
| auto 5,396 | LFU | profile | 439.3 | 31.27 | 87.5 / 39.9 | 28.54 | 76.5 / 75.2 |
| 1,500 | LRU | cold | 419.3 | 28.91 | 79.7 / 65.0 | 31.20 | 84.2 / 50.6 |
| 1,500 | LRU | profile | 418.8 | 28.92 | 79.7 / 65.0 | 31.20 | 84.2 / 50.6 |
| 1,500 | LFU | cold | 395.7 | 22.56 | 51.7 / 154.5 | 27.41 | 73.6 / 84.5 |
| 1,500 | LFU | profile | 400.8 | 21.88 | 47.0 / 169.5 | 20.17 | 33.7 / 212.2 |

Prefetch, LRU (decision: prefill only, now the default):

| Run | prefill tok/s | prefill misses/tok | decode tok/s | dec hit % |
|---|---:|---:|---:|---:|
| long, auto, profile, prefetch every forward | 420.7 | 2.39 | 36.57 | 95.3 |
| long, auto, profile, no prefetch | 405.1 | 11.09 | **38.45** | 93.4 |
| short, auto, cold, prefetch every forward | 133.5 | 26.1 | 38.75 | 96.9 |
| short, auto, cold, no prefetch | 135.2 | 88.5 | **39.78** | 94.1 |
| short, 1,500 slots, prefetch every forward | 133.1 | 26.1 | 31.20 | 84.2 |
| short, 1,500 slots, no prefetch | 134.4 | 88.5 | **34.69** | 74.5 |

Without prefetch, decode is faster even at a lower hit rate: a demand miss is overlapped with the hit experts, but a mispredicted prefetch delays it on the FIFO copy stream.

With the new default, gate-1 `auto/long` decodes at 35.0 tok/s and `pfall` at 33.5; prefill is unchanged (419.4 vs 419.3).

Miss group (long, auto, profile): 1 → 404.2, 4 → 420.7, 16 → 423.2 tok/s prefill; decode 36.5 in all three.

Profile value: on a short chat prompt the profile lifts prefill from 132.6 to 238.4 tok/s, because preloading removes the cold-start misses (prefill hit rate 70.5 → 89.1 %). Once the cache is warm (`long`) its effect is small.

### 3.3 Timing breakdowns (GPU ms per token, `--timing`)

Decode, short prompt, all-hits steady state (`logs/p3/quick/rep_t.log`, 254 forwards, total 25.23 ms):

| Category | ms/token |
|---|---:|
| GDN (30 layers, incl. in/out proj) | 7.92 |
| HC mixers | 3.46 |
| lm_head | 3.31 |
| experts, hits | 2.50 |
| QSA (incl. KV gather) | 2.40 |
| router (+ D2H ids) | 2.12 |
| shared expert | 1.80 |
| MoE host sync | 0.86 |
| combine | 0.40 |
| experts, misses | 0.20 |
| PLE | 0.17 |
| DMA wait | 0.06 |

Prefill, 3,968-token text prompt, 512-row chunks (`logs/p3/prefill_timing_4k.log`, total 2.42 ms/token = 409 tok/s, GPU-bound). This was measured before the copy-kernel change of §4.1; the final binary gives 2.51 ms/token (§3.1):

| Category | ms/token |
|---|---:|
| GDN | 0.79 |
| experts, hits | 0.69 |
| HC | 0.31 |
| QSA | 0.30 |
| experts, misses | 0.13 |
| DMA wait | 0.06 |
| router | 0.06 |
| shared | 0.03 |
| combine | 0.02 |
| PLE | 0.01 |

**PLE prefetch (E):**
- The reads are submitted before embed and reaped at layer 1 (`[quasar] PLE:` line; `ple_wait_dec_ms` / `ple_wait_pre_ms` in `[stats]`).
- Host wait per decode forward:
  - 0.147 ms at 4K and 0.237 ms at 64K;
  - 0.0001 ms at 256K, where layer 0's QSA work is longer than the NVMe latency;
  - 0.000 ms when the rows are cached (repeat-gen, `logs/p3/quick/rep_t.log`).
- A 512-row prefill chunk waits 5.5–8.0 ms for its 8,192 row reads (16 heads × 512 rows). That is < 0.5 % of chunk time.

## 4. Start-up time and host memory (gate 5; `logs/p3/startup/*.log`, `logs/p3/smoke1.log`)

| Run | load total | arena alloc (pin) | arena fill | dense upload (4.32 GiB) |
|---|---:|---:|---:|---:|
| First engine start of the session (dense shards not in page cache) | 13.53 s | 2.65 s | 3.26 s (5.56 GB/s) | 7.20 s |
| Later starts, O_DIRECT (default) | 9.59–9.83 s | 2.05–2.12 s | 2.80–2.98 s (6.1–6.5 GB/s) | 4.33–4.48 s |
| Later starts, `--arena-buffered` | 11.48–11.58 s | 2.09–2.10 s | 4.56–4.75 s (3.8–4.0 GB/s) | 4.25–4.55 s |

The arena is read with O_DIRECT, so it costs the same cold or warm; it is a 16.9 GiB stream from NVMe.

Memory after start (short prompt):

| Measure | Value |
|---|---|
| MemAvailable | 26.6 → 9.5 GiB (≥ 2 GiB reserve holds; 9.4 GiB left at the end) |
| RSS | 21.5 GiB (anon 0.14 GiB). The rest is the pinned arena plus file-backed `embed_tokens` / PLE mappings |
| Warm KV cap | `min(6 GiB, MemAvailable − arena − 2 GiB − 256 MiB)` = 6 GiB (786,432 blocks), allocated on demand |

| Device VRAM | 4K context | 1M `--max-ctx` |
|---|---:|---:|
| After load | 14.818 GiB | 14.818 GiB |
| At end | 14.836 GiB | 14.836 GiB |
| Device used before slots | 5.924 GiB | 6.549 GiB |
| Slots | 5,396 | 5,017 |

Before start the device showed 0.078 GiB (compositor). Engine-own VRAM is 14.76 GiB. Engine + the 800 MiB DFlash2 reserve is 15.54 GiB, under the 15.6 GiB ceiling, and the device keeps ≥ 300 MiB free of its 15.92 GiB. The +18 MiB between "after load" and "at end" is lazily allocated runtime state (events, io staging). It is inside the margin.

### 4.1 Host-heap leak in the ROCm 7.1 runtime (found by the 256K bench, fixed)

**What happened.** The first 256K run was stopped at 24 min:
- the engine's malloc heap had grown to 5.4 GiB, 4.2 GiB of it swapped out;
- host swap was full (SwapFree 0 of 8 GiB);
- from about minute 15 the GPU sat at 2–5 % use while two host threads spun. This is consistent with the kernel evicting the process's GTT buffers under memory pressure (RssShmem fluctuated).

That breaks the host guardrail, so the run was killed (`logs/p3/bench/ctx_256k_leak.log`). Earlier runs showed the same growth: anon RSS was 0.25 GiB at 4K and 2.15 GiB at 64K (`ctx_*_leak.log`).

**Cause.** A micro-test (`tests/hip_leak_probe.cpp`, 200,000 operations each, RssAnon growth) isolated it:

| Pattern | Host heap growth |
|---|---:|
| `hipMemcpyAsync` H2D from pinned memory | 299 B/op |
| + `hipEventRecord` after each copy | 815 B/op (linear to 600K ops: +449 MiB) |
| + record on the compute stream and `hipStreamWaitEvent` on the copy stream | 2,653 B/op |
| `HSA_ENABLE_SDMA=0` (blit copies), copy + record | 732 B/op |
| copy **kernel** + `hipEventRecord` | 0 B/op |
| copy kernel + record + compute stream waits on it | 1 B/op |

ROCm also prints "Resource leak detected by SharedSignalPool, N Signals leaked" at exit. Phase-3 prefill streams roughly every expert through the cache once per 512-row chunk, about 8,000 copies per chunk. At 256K context that is about 4 million copies, i.e. 8+ GiB of leaked heap.

**Fix (lossless, a byte copy either way):**
- expert-slot fills use `k::copy_bytes`, a copy kernel with 16 blocks × 256 threads and uint4 loads from pinned host memory. Measured 48.4 GB/s per 1.77 MB record, vs 46.3 GB/s for `hipMemcpyAsync` (32 blocks: 49.5 GB/s, but prefill was 5 % slower from CU contention);
- the pageable-fallback staging buffers are now `hipHostMallocCoherent`;
- KV commit writes to tier 2 are batched into one `copy_units` kernel per layer (warm_direct mode).

**Result** (64K bench):

| | Before | After |
|---|---:|---:|
| anon RSS | 2.15 GiB | 0.27 GiB |
| MemAvailable at end | 5.82 GiB | 8.37 GiB |

**Cost** (4K bench):

| | prefill tok/s |
|---|---:|
| `hipMemcpyAsync` (leaking) | 410.1 |
| copy kernel, 32 blocks | 388.9 |
| copy kernel, 16 blocks (final) | 402.5 |
| copy kernel, 8 blocks | 401.0 |

Decode is unchanged at 37.4–37.8 tok/s. Logs: `logs/p3/bench/tuning/`.

Remaining per-token `hipMemcpyAsync` calls (router ids, PLE rows, embed rows, logits) are about 45 per decode token and about 50 per prefill chunk. That is a few KiB per token, about 0.3 GiB per million decoded tokens. A serving loop (Phase 5) should replace them with kernel copies / host-mapped buffers too.

## 5. What failed, what was not done

- **PLE prefetch (E): the layer-1 stall is not 0 in steady decode.**
  - The host waits **0.147 ms (4K) / 0.237 ms (64K)** per decode forward, and 0.0001 ms at 256K. Only the part of that wait not covered by layer-0 GPU work already queued (≈ 0.1 ms) can idle the GPU.
  - It is 0.000 ms only when the rows are in the page cache, e.g. repeat-gen (`logs/p3/quick/rep_t.log`).
  - Prefill chunks wait 5.5–8.0 ms per 512-row chunk (< 0.5 % of chunk time).
  - Cause: the 19.5 GiB table cannot be cached, and the n-gram ids depend on the token just sampled, so the reads cannot be issued earlier than before embed. See §8 item 4.
- **Decode speed.** Steady-state decode with all experts resident is unchanged from Phase 2 (23.6 ms/token = 42.3 tok/s). With real misses it is 36–39 tok/s. The expert cache keeps PCIe mostly off the critical path (DMA wait 0.06–0.6 ms/token), but the remaining ~24 ms/token is dense compute and latency (§3.3). Not attempted:
  - removing the per-layer router id sync (2.1 ms/token: router + D2H latency; idea: host-mapped id buffer or a GPU-side expert dispatch);
  - the 0.9 ms `moe_sync` bubble.
  - The ≥ 60 tok/s target needs DFlash2 (Phase 4).
- **Decode prefetch.** The next-layer router prediction was measured to *hurt* decode by 3–11 %, so it is disabled for decode and kept for prefill (§3.2). A better heuristic (e.g. prefetch only on a second copy queue, or only experts predicted by several rows) was not tried.
- **The prefill tile is 2.1–2.3× faster per GEMV, not more.**
  - The kernel holds 8 rows × 4 outputs of FP32 accumulators: 179 VGPRs and 48 B/lane of scratch spill (X fragments).
  - A larger output tile or 16-row tiles would need a different, still order-preserving, register layout. Not done.
  - The GDN recurrence, the NVFP4 expert GEMMs (0.69 ms/token in prefill) and the QSA prefill path were not rewritten.
- **Residual taps (Phase-4 API)** are implemented but not exercised by any gate.
- **Optional prebuilt arena file** not built: start-up is 9.6–9.8 s, which needed no further work.
- **`BLOCKERS.md`:** nothing blocked. All 40 arena layers pin with `hipHostMalloc`; the pageable fallback exists and passes gate 1 (`page` config) but was not needed.
- **Gate 2's §8.2 decision-audit item still fails by number** (3 of 90,690 decisions on the 2,224-token case, max relative gap 1.727e-3). It is byte-identical to Phase 2 and was adjudicated there by provenance; nothing changed.
- **The first 256K bench attempt was stopped** after 24 min because of the ROCm heap leak and the swap it caused (§4.1). The re-run with the fix completed in 17 min.


## 6. Commands

```
scripts/build.sh                                   # -j 4
SAFE_TIMEOUT=1800 scripts/safe_run.sh ./build/kernel_tests logs/p3/kvcold_test   # gate 3
SAFE_TIMEOUT=900 scripts/safe_run.sh ./build/kernel_bench
P3=build/p3final/quasar scripts/run_p3_identity.sh # gate 1 (~13 min) -> logs/p3/identity/summary.log
scripts/run_cache_policy.sh                        # §3.2 -> logs/p3/policy/summary.log
scripts/run_bench_ctx.sh                           # §3.1 (background; 256K case is long) -> logs/p3/bench/summary.log
scripts/run_all_gates.sh                           # gate 2 -> logs/p2/*.out
scripts/build_profile.sh profiles/my.qprof 96      # hot-expert profile
```

New engine flags:
- experts: `--expert-slots N|auto`, `--cache-policy lru|lfu`, `--prefetch prefill|router|none`, `--miss-group N`, `--expert-profile FILE`, `--no-preload`, `--no-profile-save`;
- VRAM: `--reserve-mib N` (800), `--vram-ceiling-mib`, `--vram-margin-mib` (150);
- host: `--host-reserve-mib` (2048), `--arena-threads`, `--arena-buffered`, `--arena-pageable-layers N`, `--arena-verify N`;
- KV / PLE: `--kv-warm-direct on|off`, `--ple-prefetch on|off`;
- timing: `--timing`, `--timing-sample N`.

## 7. Phase-4 interfaces kept

- Verify rows: M ≤ 8 run the decode kernels and return logits for every row.
- `Engine::set_taps` / `taps_device` / `copy_taps` capture the residual after layers 19/23/27/31/35 (`[M][5][8192]` FP32). This is API only: no Phase-3 gate exercises it.
- `snapshot()` / `restore()` and KV `commit` / `rollback_to`: the repeat-gen rollback check passed (`logs/p3/quick/rep.log`).
- `--reserve-mib` keeps 800 MiB of VRAM free for DFlash2 + draft KV.

## 8. ARCHITECTURE_LOCK.md items contradicted by measurement

Each claim below is contradicted by a Phase-3 measurement.

1. **§3 INHERIT "each extra HIP stream costs ~146 MiB VRAM" and §4.1 "Copy stream ~0.15 GiB".**
   - Measured on this card / ROCm 7.1: **2.0 MiB**. This is device-level used VRAM (rocm-smi) before vs after creating the copy stream and running its first copy.
   - Evidence: the `[cache] slots …` line, "copy stream 2.0 MiB", in `logs/p3/smoke1.log` and every Phase-3 log.
2. **§4.1 "Per-expert NVFP4 slot cache ≈ 8.2–8.6 GiB ≈ 4,850–5,100 experts".**
   - Measured: **8.894 GiB = 5,396 slots** up to 256K `--max-ctx`; **8.269 GiB = 5,017 slots** at 1M. Both keep 800 MiB reserved for DFlash2 and stay under the 15.6 GiB ceiling.
   - The difference is that the copy stream (item 1) and the workspace (item 3) are smaller than budgeted.
   - Evidence: `logs/p3/startup/maxctx1m.log`, `logs/p3/bench/ctx_*.log`.
3. **§4.1 "Workspace + DMA staging + prefill scratch ~0.65 GiB".**
   - Measured device-arena items: activations 247.1 MiB, attention scratch 18.2, KV frontier 23.1, KV staging 32.0, indexer scratch 2.0, GDN states 62.8 MiB. That is **≈ 0.38 GiB**.
   - Evidence: the `VRAM engine arena` line in `logs/p3/bench/ctx_4k.log`.
4. **§1.6 "the reads are issued before layer 0 and are ready before layer 1".**
   - True for prefill-sized gaps and for cached rows. It is not true in steady decode with rows not in the page cache: the 19.5 GiB table cannot stay cached, and the host waits **0.147 ms (4K) / 0.237 ms (64K)** per decode forward at layer 1. The 16 random 128-B reads (≈ 0.5 ms NVMe latency at QD 16) are not fully hidden by embed + layer 0.
   - Evidence: the `[quasar] PLE:` lines in `logs/p3/bench/ctx_*.log`.
5. **§4.2 "Warm KV tier 2 … cap = min(6 GiB, MemAvailable − 2 GiB)".**
   - With the 16.9 GiB pinned arena this formula would over-commit host RAM by the size of the arena.
   - Implemented as `min(6 GiB, MemAvailable − arena − 2 GiB reserve − 256 MiB buffers)`, as the Phase-3 brief specifies. It gives 6 GiB at the typical 26.6 GiB MemAvailable.
6. **§6 "Honest expectations" bandwidth model, "≈ 4.9 GiB per token … ≈ 17–20 ms".** Not a lock rule, but the measured decode GPU time is **25.2 ms/token with all hits**, and decode is not bandwidth-bound in every part:
   - GDN (30 layers incl. recurrence) takes 7.9 ms;
   - the HC mixers take 3.5 ms for 0.63 GiB of weights;
   - the router path costs 2.1 ms, mostly latency of the per-layer id sync.
   - Evidence: §3.3, `logs/p3/quick/rep_t.log`.
7. **§3 INHERIT "ROCm rules" is missing a rule.** On ROCm 7.1, `hipMemcpyAsync` (and an event recorded after it, or a cross-stream record + wait) leaks 0.3–2.6 KB of host heap per call. The hot copy paths must use kernel copies.
   - Evidence: §4.1, `tests/hip_leak_probe.cpp`, `logs/p3/bench/ctx_256k_leak.log`.
