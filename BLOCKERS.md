# BLOCKERS

Ideas that were tried and failed or gave no gain, plus limits that are hard to get past. Each entry records the attempts, the
measurement and the fallback kept. Newest phase first.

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
