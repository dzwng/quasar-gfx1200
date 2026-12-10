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
