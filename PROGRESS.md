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
