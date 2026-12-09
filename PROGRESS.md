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
