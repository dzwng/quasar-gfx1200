# PROGRESS

## Phase 0 — Inspection & Lock (2026-12-10) — DONE
- Read checkpoint headers (124,267 tensors), `config.json`, `hf_quant_config.json`, `dflash2/config.json`; inventories in `docs/`.
- Found the model-semantics reference: `transformers.models.qwen4_exp` (names match the checkpoint 1:1).
- Found DFlash2/MTP semantics reference: `qwen-3.8-flash-next/upstream/sycl` (sibling model).
- inkling-gfx1200 classified: inherit list / exclude list in `ARCHITECTURE_LOCK.md` §3.
- Decisions: W4A16 (no activation quantisation); raw io_uring syscalls (no liburing); tokeniser/template in Python; host RAM is 29.9 GiB real.
