# BLOCKERS

Ideas that were tried and failed or gave no gain, plus limits that are hard to get past. Each entry records the attempts, the
measurement and the fallback kept. Newest phase first.

## Phase 6

### B6.1 ROCm 7.1 host-heap growth per forward pass (found by the soak; mostly FIXED, 2 attempts)
- **Found:** the first server soak (102 requests, 20,217 tokens, old binary `7c942f9f…`) showed engine RSS 24.91 →
  25.62 GiB (+728 MiB, anon +623 MiB). `scripts/leak_probe.py` (one `--serve` engine, 4 × 1000-token requests):
  anon growth **66.5 KiB/token** (spec off), 43.9 (pld), 38.2 (mtp), i.e. per forward pass, not per request. CLI runs
  had the same growth; it went unseen because they are short.
- **Located** with an LD_PRELOAD heap tracer (`tests/leaktrace.c`; live blocks by allocation stack, SIGUSR1 dumps):
  over 3000 tokens, ~177 MiB of new live blocks, all `operator new` inside libamdhip64, reached from three per-layer
  `hipEventRecord` calls on the compute stream (40 per token each: the router fence and the MoE upload-buffer fence in
  `Engine::moe`, the batch-end fence in `ExpertCache::batch_end`), plus `hipStreamWaitEvent` in
  `ExpertCache::wait_copy` (~4.6 per token). Isolated reproductions (`tests/hip_event_probe.cpp`: record/sync/query,
  two streams, cross-stream waits) show **no** growth, so it depends on the engine's mix; not root-caused inside the
  runtime.
- **Attempt 1 (kept):** `src/gpu_signal.hpp`. A one-thread kernel stores an increasing sequence number into a
  fine-grained pinned host word; the host spins on it. It replaces the per-layer events on the `host_direct` path (the
  default): router fence, attention and MoE upload-buffer fences, expert-cache batch end. Result 66.5 → 5.9 KiB/token.
- **Attempt 2 (kept):** a second signal on the copy stream (one per expert-slot fill, so its value equals the copy
  sequence number). The compute stream's wait on a copy becomes a host wait before the miss-group kernels are
  enqueued. Result: **1.37 KiB/token (off), 1.57 KiB/token (mtp)** (`logs/p6/leak_probe_sig2.out`), decode speed
  unchanged (off 44.4–45.3 vs 44.0–44.9 tok/s; mtp 57.9–66.5 vs 56.9–66.4).
- Arithmetic is untouched (same kernels, same order on the compute stream; only fences changed). The final binary
  passes every exactness gate (`docs/phase6_report.md` §4).
- **Residual:** ~1.4 KiB/token remains, from the per-forward `hipStreamSynchronize`, the logits `hipMemcpyAsync` and
  the QSA select sync (unchanged since Phase 2). That is ~28 MiB per 20k tokens. The soak rerun on the final binary (102 requests, 20,217 tokens) measured anon +26.5 MiB and RSS +76 MiB, against +623 / +728 MiB before. For a
  very long-lived server, a periodic engine restart (the prefix bank makes it cheap) bounds it.

### B6.2 1M prefill takes 88–103 min (memory-pressure dependent)
- 1,048,441-token prompt: 6,161.6 s (102.7 min, 170 tok/s) in the first pass (previous binary, 4.02 GiB warm cap,
  133/618 swap-heavy vmstat samples); 5,252.3 s (87.5 min, 199.6 tok/s) on the final binary (2.92 GiB warm cap,
  12/529 swap-heavy samples, one thermal pause). 64K: 350 tok/s; 256K: 285 tok/s. The sparse-attention indexer
  scan grows with context, and cold-tier reads (62–90 M blocks) go through the page cache. No fix attempted (no
  lossless lever left within the RAM budget); the prefix bank pays it once.

### B6.3 Decode right after a 21 GiB bank restore at 1M depends on memory pressure
- First pass: spec off after a 1M restore ran at 8.9 tok/s (restore 122.9 s) while swap traffic was ~185 MiB/s.
  Final binary, same run: 28.7 tok/s (restore 32.2 s, no swap churn). Restores of the same node took 32–143 s.
  The cold-tier blocks have to come back through the page cache, and under swap pressure every M = 1 forward pays
  for them. Outputs are identical in all cases. Not fixed; documented.

### B6.4 `top_k = 0` (full-vocabulary sampling) is slow
- The host sampler sorts all 248,320 logits for each sampled row: 11–26 tok/s for every mode (spec off 11.6–21.6).
  Exactness is unaffected (sampler gate 24/24). The model card's top_k 20 (server default) is not affected. A partial
  selection for top_p without top_k would fix it; not attempted.

## Phase 5

### B5.1 hipGraph capture of the decode step: no gain worth the risk (1 attempt; left off)
- **Attempt 1** (`build_dev/kernel_bench 50 graph`, `logs/p5/bench_graph.log`):
  - Captured one GDN layer's per-token kernel sequence (14 kernel nodes) at M = 1 with the model's shapes: attention HC,
    in_proj, conv, recurrence, out_proj, MLP HC, router + shared expert.
  - Replayed it from a `hipGraphExec` and compared against direct launches. Both were measured in the engine's real
    pattern (a host sync after each layer segment, because the MoE needs the router ids on the host) and also queued back
    to back.
  - Result: direct 366.9 µs vs graph 363.9 µs per segment with a sync, and 348.2 vs 346.1 µs queued. That is at most
    **0.12 ms per token** (40 layers), about 0.5 % of a 23.8 ms decode step.
- **Why the gain is small:** the decode step cannot be one graph. Every MoE layer does a host sync for the router ids
  (expert-cache hit/miss decisions, copy-stream DMA, sub-batching), and the QSA layers make host decisions on the
  selection/staging path. So a graph could only cover the kernels between two syncs. Launch overhead is already hidden
  behind ~40 kernels per layer that are each 10–100 µs long.
- **Not attempted:** attempts 2–3 (capturing segments inside the engine, then graph-update per token for the changing
  scalar arguments `pos0`/`M`). The ceiling measured above (≤ 0.5 %) is below the run-to-run noise of the end-to-end
  benchmark (±3 %). Graph replay would also need its own bit-identity gate.
- **Side effect:** HIP printed `SharedSignalPool: 1604 Signals leaked` at exit of the graph benchmark. That is another
  reason not to put graphs on the 1M-token decode path (lock §9.7, the ROCm heap-leak history).
- **Fallback kept:** direct launches (unchanged).

### B5.2 Next-layer router prefetch during decode/verify: slower (1 attempt)
- `--prefetch router` for every forward (logs `logs/p5/kcmp_prefetch/summary.log`):
  - misses per token fell (code 15.1 → 11.6, prose 10.3 → 7.3);
  - but decode was slower: off code 42.2 → 40.7 tok/s, dflash2 code 74.9 → 68.4, dflash2 prose 55.7 → 53.1.
  - The predicted experts of layer L+1 that turn out wrong cost PCIe bandwidth and evict useful slots.
- **Kept:** the default `prefill` (prefetch only for prefill chunks).

### B5.3 LFU expert cache for speculative verify: no gain (1 attempt)
- `--cache-policy lfu` (`logs/p5/kcmp_lfu/summary.log`): dflash2 code 72.9 vs 73.4 tok/s (LRU), prose 53.3 vs 54.7. **LRU kept.**

### B5.4 Verify-row cost is bound by expert bandwidth (structural; partly addressed)
- An 8-row verify touches up to 8 × 8 distinct experts per layer, against 8 for one row. The expert GEMVs are already
  bandwidth-bound (314 GB/s), so the expert part of a verify grows with the number of distinct experts. No lossless
  kernel change can remove that.
- **Addressed:** the parts that were not bandwidth-bound, both bit-identical:
  - the GDN recurrence (74 → 35 µs at M = 8, and 21.5 → 16.6 µs at M = 1);
  - the HC mixer (36.7 → 27.6 µs at M = 8).
- **Also addressed:** the draft head (see the report, §B).
- **Result:** the 80–140 tok/s aim is still not met on prose.

### B5.5 MTP / DFlash2 under multimodal positions: not supported (by design)
- The model drafters run their own attention with text positions. A vision prompt (`--mm`) uses multimodal RoPE
  positions, so the drafters would draft from wrong positions.
- That would still be lossless (the verify decides every token), but useless. `--mm` therefore refuses `--spec
  dflash2|mtp`. `--spec pld` works and is token-identical to spec-off (`logs/p5/vision/e2e_pld.log`).
- `--mm` also refuses `--prefix-bank`: image placeholders are identical token ids for different images, so the bank's
  token-keyed lookup would be wrong.

### B5.6 256K needle with the automatic 6 GiB warm tier + DFlash2: host memory thrash (worked around)
- What happened: the first 256K needle run (`logs/p5/needle256k/attempt1_warm5g_q0_fresh.log`) used the default
  automatic warm-tier cap. With the pinned expert arena (~22 GiB shared/pinned) and the DFlash2 drafter loaded, the
  prefill finished, but the 5.2 GiB bank save of the 261,780-token prefix then crawled. After 38 minutes it had written
  only 384 MiB. vmstat showed 60–600 MB/s of swap in/out, with 4.4 GiB swapped and MemAvailable at 5.3 GiB. The page
  cache of the model files and the bank write were evicting each other.
- MemAvailable never dropped below the 2 GiB watchdog line, so the watchdog did not fire. The run was stopped by hand
  and its partial bank file deleted.
- Fix (no precision change): shrink the warm tier. With `--kv-warm-mib 3072` the same run completed:
  - prefill 904 s;
  - bank save 5.2 GiB in 19 s;
  - restores 4.7–17 s;
  - MemAvailable minimum 6,091 MiB;
  - 4/4 needles recalled.

  `scripts/run_1m.sh` now defaults to `WARM=3072`. Swap traffic was still visible during prefill (15 of 120 vmstat
  samples > 20 MB/s, `logs/p5/needle256k/vmstat.log`).
- Not fixed: the automatic warm-tier sizing does not account for the page cache the expert streaming needs. A better
  rule would cap the warm tier at about MemAvailable − 2 GiB reserve − (drafter + bank I/O working set). That is left
  for a later phase.
- **Phase 6 status: FIXED (the automatic rule).** The automatic cap is now
  `min(6 GiB, max(256 MiB, MemAvailable₀ − arena − 2 GiB reserve − 256 MiB engine pinned − page cache 3 GiB −
  drafter host working set (DFlash2 790 MiB, MTP 1,670 MiB) − extras (bank 512 MiB, server checkpoints, vision)))`
  (`src/engine.cpp`, the `[host]` line prints every term). An explicit `--kv-warm-mib` is still only checked against
  the hard budget.
  - Rerun of the exact B5.6 case with defaults (no `--kv-warm-mib`; DFlash2 + bank save), final binary,
    `logs/p6/final/needle256k/`: warm cap 3.75 GiB (MemAvailable₀ 27.14 GiB).
    - prefill 917.6 s (285.3 tok/s, no thermal pause);
    - bank save 5.35 GiB in 15.6 s (Phase 5's thrashing run wrote 384 MiB in 38 min);
    - restores 4.0–12.1 s;
    - MemAvailable minimum 6,310 MiB;
    - needles 2/2 + q0;
    - 128-token decode spec-off == mtp+pld at 256K.
    (The first pass on the previous binary, `logs/p6/final_7c942f9f/needle256k/`: cap 3.28 GiB, prefill 956.7 s with
    one thermal pause, MemAvailable min 6,219 MiB, same answers.)
  - Residual: swap in/out bursts of up to ~400 MiB/s still happen while the cold tier fills during prefill. 56 of 324
    5 s vmstat samples were > 20 MiB/s (previous binary 37/212; Phase 5's 3 GiB run 15/120). swpd stays flat (~4.2 GiB, other processes'
    pages), the engine's own VmSwap is ~50 MiB and the prefill rate is within 6 % of Phase 5's. The pinned arena +
    warm tier are shmem on the anon LRU, so under pressure the kernel bounces other processes' pages. Not a thrash
    (no crawl, the bank save is fast), but documented.
  - Paged == contiguous rerun on the final binary: `run_all_gates.sh` → `logs/p2/run_paged.out` (see
    `docs/phase6_report.md`).
