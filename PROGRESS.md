# PROGRESS

## Phase 0 — Inspection & Lock (2026-12-10) — DONE
- Read checkpoint headers (124,267 tensors), `config.json`, `hf_quant_config.json`, `dflash2/config.json`; inventories in `docs/`.
- Found the model-semantics reference: `transformers.models.qwen4_exp` (names match the checkpoint 1:1).
- Found DFlash2/MTP semantics reference: `qwen-3.8-flash-next/upstream/sycl` (sibling model).
- inkling-gfx1200 classified: inherit list / exclude list in `ARCHITECTURE_LOCK.md` §3.
- Decisions: W4A16 (no activation quantisation); raw io_uring syscalls (no liburing); tokeniser/template in Python; host RAM is 29.9 GiB real.

## Phase 1 — Foundation, loader, reference, baseline engine — DONE (gate: see note)
- Build, loader (11 shards mmap), expert record packer, PLE reader (raw io_uring + pread), `scripts/tok.py`, CPU reference `ref/`, baseline engine `build/quasar` (~27 tok/s, 6.4–6.6 GiB VRAM).
- Nibble order / FP8 flavour / `norm_topk_prob` proven. Greedy engine == reference 40/40 tokens on 3 prompts, 24/24 at 2.2K context. No NaN/Inf.
- Per-position gate (cos > 0.9999, KLD < 0.001): code PASS 74/74; prose fails 1/74, story 1/83, 2.2K-context 141/324 — root cause router near-ties (gap ~3e-8); the reference fails the same rule against itself. Gate redefined as replayed-decision parity + decision audit (ARCHITECTURE_LOCK §7.1); to be implemented and passed in Phase 2.
- Report: `docs/phase1_report.md`.

## Phase 2 — Core kernels, 3-tier paged KV, chunked prefill — DONE (one audit sub-gate failed, explained)
- OOM incident 04:57 (reference script, 27.5 GiB): reference rebuilt layer-streaming, peak RSS 2.65 GiB; guardrails in ARCHITECTURE_LOCK §8.
- Replay parity PASS on 4 cases incl. 2,224 tokens: worst logit cos 0.99999990, worst KLD 1.4e-6, worst layer cos 0.99999989.
- Bitwise: multi-row == single-row 41/41; chunked prefill (512/64/7) == token-by-token on 2,600 tokens (logits + full state); paged == contiguous on 6,200 + 80 tokens with hot/warm/cold tiers all exercised (482K cold io_uring reads).
- Greedy 160 tokens prose + code: coherent, == reference 160/160.
- Decision audit: short prompts PASS; long case 3/90,690 above the 1e-3 rule (max 1.73e-3) -> FAIL by number, all 3 explained by provenance (§8.2).
- Perf (info): decode 42.3 tok/s short (experts resident), 35.4 tok/s @ 8.3K paged; prefill ~235 tok/s; M=1 GEMV 294–318 GB/s; VRAM 12.7 GiB (13.3 at max-ctx 1M). Weak: M=64 kernels 33–52 GB/s, expert upload dominates prefill.
- Report: `docs/phase2_report.md`.

## Phase 3 — Expert arena + VRAM slot cache, async misses, profile, PLE prefetch, prefill speed-up — DONE
- Pinned host arena of all 10,240 expert records (16.877 GiB, 40 per-layer `hipHostMalloc` chunks, O_DIRECT fill 2.8–3.3 s); load 9.6–9.8 s.
- VRAM slot cache auto-sized last (5,396 slots / 8.89 GiB; 5,017 at 1M ctx; 800 MiB kept for DFlash2), LRU default (LFU measured worse for decode), async misses on one copy stream, next-layer prefetch for prefill only, hot-expert profile (`--expert-profile`).
- Gate 1 bit-identity vs Phase 2: 40/40 IDENTICAL (every position, 8 cache configs, 2 prompts incl. 2,600 tokens). Kernel tests 56/56.
- Prefill 406 tok/s @2.6K (P2 238), 392 @8.3K (P2 229), 372 @64K, 263 @256K; decode all-resident 42.3 tok/s (= P2), real misses 37.4 / 37.1 / 35.6 tok/s @4K/64K/256K; VRAM flat 14.84 GiB.
- Found + fixed a ROCm 7.1 host-heap leak in `hipMemcpyAsync`/events (expert fills are kernel copies now).
- Gate 2 (`run_all_gates.sh`): all 6 scripts green; replay/audit/gen logs byte-identical to Phase 2; the §8.2 long-case audit item (3/90,690 ≥ 1e-3) is unchanged.
- Report: `docs/phase3_report.md`.

## Phase 4: Lossless speculative decoding (DFlash2 + native MTP), exact rollback (DONE, speed aim partly met)
- DFlash2 block drafter: exact BF16, 754 MiB. Native MTP: exact BF16, 1.63 GiB including the 256 BF16 experts, loaded only with `--spec mtp`.
- One verify forward of M ≤ 8 rows, using the same sampler as spec-off (greedy, or seeded top-k/top-p).
- Exact rollback:
  - verify writes the GDN/conv/PLE states out of place;
  - `accept(a)` replays the kept rows with the same kernels, then swaps;
  - KV/indexer use monotonic rollback + commit.
- Tap resolved: the mean of the 4 HC streams after layers 19/23/27/31/35. Measured AL 3.63 against 2.49 / 1.65 for single streams.
- Gate 1 (`run_spec_gate.sh`): 11/11 token-identical AND final-state byte-identical vs spec-off. Covers prose, code, the 2.6K long prompt, tiny paged tiers, and T=0.7 for both modes.
- Gate 2 (`run_spec_stress.sh`): 18/18 identical, with corruption and a forced (M, kept) schedule; 144/144 (kept, M, pos mod 4) combinations.
- Kernel tests 67/67. P3 identity 40/40. `run_all_gates.sh` all green, with artifacts byte-identical to Phase 3 (the §8.2 audit item is unchanged).
- tok/s, off → dflash2 / mtp:
  - prose 42.5 → 51.0 / 56.0
  - code 41.7 → 70.3 / 60.3
  - cyber 41.5 → 59.6 / 58.1
  - 64K chat 39.2 → 43.1 / 53.1
  - a worst-case drafter costs 4 %
- The ~120 per-token `hipMemcpyAsync` calls were replaced by kernel access to fine-grained pinned memory (`--host-direct`, bit-identical, +1 %).
- Report: `docs/phase4_report.md`.

## Phase 5: PLD, faster verify, prefix bank, CPU vision sidecar, long context (DONE; speed goal met up to cyber/copy, not at ≥ 64K)
- PLD (`--spec pld|dflash2+pld|mtp+pld`): n-gram lookup, confidence classes, rate-based cycle choice. Lossless: spec gate 38/38 and stress 40/40 are tokens + final state IDENTICAL to spec-off (coverage 144/144).
- Lossless speed work:
  - multi-row verify kernels `hc_up_mix_v` / `gdn_rec_v` (M=8: 36.7 → 27.6 µs and 74.4 → 34.5 µs);
  - hot KV clamped to the context (+407 slots at 4K);
  - draft head over ids < 100,000 with a full-vocab fallback;
  - clamped adaptive-width timing.
- Rejected: hipGraph (≤ 0.5 %), router prefetch, LFU (BLOCKERS B5.1–B5.4).
- Prefix bank (`--prefix-bank DIR`, off by default): token-hash radix tree, RAM + NVMe nodes in native dtypes, hashed, whole-node LRU cap. The gate passes (15 restored == fresh byte-identical, partial/branch/tiers/contiguous/spec, corruption refused).
- CPU vision sidecar (`scripts/vision_sidecar.py` → `quasar --mm`):
  - 0 VRAM; per-token cos ≥ 0.9999999992 vs transformers FP32; correct end-to-end image description;
  - PLD with `--mm` token-identical to off; model drafters refused (B5.5).
- 256K needle (bank): 4/4 recalled at 5/35/65/95 %. Restored == fresh byte-identical. Prefill 904 s, restore 5.2 GiB in 4.7–17 s. VRAM 15.49 GiB, MemAvailable min 6.1 GiB, cold tier used.
  - The first attempt with the automatic warm cap thrashed during the bank save and was stopped (B5.6). It passed with `--kv-warm-mib 3072`.
- 1M smoke (`--max-ctx 1048576`, 719,987-token prompt):
  - prefill 52.8 min; decode 30.3 tok/s (dflash2); needle recalled;
  - VRAM 15.49 GiB; MemAvailable min 6.2 GiB; cold writes 13.7 GiB;
  - no thermal pause.
- Best-mode tok/s (off ≈ 42): prose 60.5 (mtp), code 75.5 (dflash2+pld), cyber 67.7 (mtp+pld), copy 117.7 (dflash2+pld), 64K 55.1 (mtp+pld).
- Kernel tests 73/73. P3 identity 40/40. `run_all_gates.sh` all green, with artifacts byte-identical to Phase 4 (the §8.2 item is unchanged).
- Report: `docs/phase5_report.md`. Blockers: `BLOCKERS.md`.

## Phase 6: serve mode, OpenAI-compatible server, warm-tier fix, full 1M run, final suite (DONE; see the report for weak points)
- Final binary `build/quasar` md5 `3de0401cb44810c5f26026e43a7f9be5`. Report: `docs/phase6_report.md`. Suite: `scripts/run_final_suite.sh` → `logs/p6/final/summary.log`.
- `quasar --serve` (`src/serve.cpp`): stdin/stdout line protocol, streamed ids, cancel, reset, per-request sampling/drafter/stop ids, `--max-ctx` up to 1,048,576, over-context refused (never truncated). Exact prefix reuse: live state, 6 in-memory checkpoints (complete non-KV state incl. drafter, copied by kernel), prefix bank, cold. Serve gate: 16/16 requests tokens + full final state IDENTICAL to fresh CLI runs.
- OpenAI-compatible server (`scripts/quasar_server.py`, `scripts/serve.sh`, 127.0.0.1): chat completions stream/non-stream with usage + timings, SSE keep-alive, `reasoning_content`, effort mapping, tool calls incl. streamed deltas and `role: tool`, stop strings, FIFO queue, cancel on disconnect, images via the CPU sidecar with `--vision`. The model's own tokenizer/encoder (23/23 IDENTICAL to `Qwen4Tokenizer`). e2e 29/29 OK; refusals 0/10; server RSS ~158 MiB.
- Host-heap growth found by the soak (66.5 KiB/token, ROCm 7.1 per-layer events) fixed with `GpuSignal` fences: 1.37 KiB/token; soak 20,217 tokens anon +26.5 MiB (was +623 MiB). BLOCKERS B6.1.
- B5.6 fixed: automatic warm cap accounts for page cache, drafter, bank, server checkpoints, vision. 256K needle with defaults: no thrash, 2/2 + q0, bank save 5.35 GiB in 15.6 s. Paged == contiguous PASS.
- Gates on the final binary: spec 38/38, sampler 24/24, prefix 15 IDENTICAL, P3 identity 40/40, kernel tests 73/73, chunked 9/9, paged ×2, replay parity ×4 (min cos 0.9999999, max KLD 1.4e-6), audit §8.2 3/90,690 unchanged, gen == reference; artifacts byte-identical to Phase 5.
- Speed (T=0, identical outputs): short off 41–43, best 63.2 prose / 75.9 code / 68.2 cyber; 64K 39.3 → 72.3 (mtp+pld), prefill 350 tok/s; 256K 36.0 → 49.5 after restore, prefill 285 tok/s.
- Full 1M (1,048,441-token prompts, `--max-ctx 1048576`, default tiers): prefill 87.5 min (199.6 tok/s), bank node 21 GiB, needles 3/3, restored spec-off and mtp+pld 128 tokens == fresh (and == the first-pass binary's output); decode 23.7–40.7 tok/s; VRAM device peak 15.567 GiB; MemAvailable min 5.8 GiB. Bank and cold files deleted.
- Weak points: 1M prefill 88–103 min (B6.2), restore-then-decode at 1M under memory pressure (B6.3), swap bursts during long prefill (B5.6 residual), `top_k 0` slow (B6.4).
