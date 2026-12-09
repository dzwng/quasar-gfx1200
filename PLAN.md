# PLAN — quasar-gfx1200

Orchestrator: Fable (architect / reviewer). One Opus worker per phase, run sequentially (the GPU is exclusive).
Every phase ends with: gates green → `PROGRESS.md` updated → `git commit`. Verbose output goes to `logs/`; only tails are read.
Ground truth and locks: `ARCHITECTURE_LOCK.md`. Unresolvable non-core items: `BLOCKERS.md` (3 disciplined attempts, then clean fallback).

## Layout
```
CMakeLists.txt            hipcc, --offload-arch=gfx1200, Release, targets: quasar, kernel_tests, selftests
src/                      engine (C++), kernels (*.hip)
ref/                      Python CPU reference + parity scripts
scripts/                  safe_run.sh, build.sh, server, benches
tests/                    kernel tests, selftests, pytest (CPU)
tools/                    checkpoint inspection
docs/                     tensor inventories, per-phase reports
logs/                     (ignored) build/test/bench logs
```

## Phase gates

| Phase | Deliverable | Gate (must be measured, logged, reported) |
|---|---|---|
| 0 | Inspection, `ARCHITECTURE_LOCK.md`, `PLAN.md` | done |
| 1 Foundation | CMake/HIP build; safetensors mmap loader (NVFP4 experts, BF16, FP8 PLE via raw `io_uring`); tokenizer helper (Python); Python lazy reference (`ref/`); simple-but-correct full forward on GPU (correctness first, any speed) | NVFP4 nibble order proven; reference generates coherent text; engine vs reference on ≥ 2 prompts × ≥ 16 positions: no NaN/Inf, cosine > 0.9999, KLD < 0.001, top-1 agreement reported; per-layer parity dump for all 40 layers |
| 2 Core kernels + paged KV | Optimised kernels (GDN, QSA + indexer, HC, shared/router/lm_head, NVFP4 experts M=1 and M≤8); 3-tier KV; chunked prefill; `--kv-mode contiguous` test path | parity gate still green; multi-row == row-by-row bitwise (kernel tests); chunked prefill == token-by-token bitwise; paged == contiguous **bitwise** with tiers forced tiny (tier 1 and tier 2 capped so tier 3 is exercised) at a context > 2048 tokens so top-512 selection is active; coherent generation |
| 3 Expert cache + DMA + PLE prefetch | Pinned host arena, per-expert VRAM slots (LRU/LFU), double-buffered `hipMemcpyAsync` on a copy stream, PLE prefetch before layer 0, hot-profile save/load | output bit-identical to Phase 2 (cache is placement only); plain decode tok/s and peak VRAM at 4K / 64K / 256K; VRAM flat |
| 4 Speculation | DFlash2 (block 8, adaptive width), native MTP toggle, exact rollback | **256-token greedy stream identical: spec off == DFlash2 == MTP** on ≥ 2 prompts (prose + code), incl. one context > 2048; rollback selftest; tok/s + acceptance length |
| 5 Polish + lossless 6B/6C | hipGraph experiment (optional), prefix bank (RAM + NVMe, uncompressed), PLD (bit-exact), CPU vision sidecar (toggle) | prefix restore == cold bitwise; PLD on == off stream; 256K needle recall; 1M allocation + paging + decode smoke with VRAM < 15.6 GiB |
| 6 Server + final suite | OpenAI-compatible server (`/v1/chat/completions`, `/v1/models`, `/health`, SSE keep-alive, reasoning `off/low/high/xhigh`, tool calls, `--max-ctx` ≤ 1048576); `scripts/final_suite.sh` | pytest (CPU) green; e2e curl; suite report: parity, spec bit-exactness, paging bit-exactness, VRAM peak, tok/s (code / security / prose), short/64K/256K/1M |
| Final | Orchestrator audit vs the 4 locks; `OVERNIGHT_REPORT.md` | every claim traced to a log |

## Standing rules for workers
1. Read `ARCHITECTURE_LOCK.md` first. Never write outside this repo. Model dir and reference repos are read-only.
2. Run every GPU binary through `scripts/safe_run.sh`. One GPU process at a time. No sudo, no `/sys`, no clock/voltage changes.
3. Redirect build/test/bench output to `logs/…` and read only `tail -n 40` / `grep -i error`.
4. Correctness before speed. A gate that fails is reported as failed with numbers — never relaxed, never worked around by changing the reference or the threshold.
5. Lossless switches only. Do not add any flag that quantises weights, KV, indexer keys, states or draft models, even as an opt-in.
6. Long tests have budgets: a test that needs > 30 min of GPU is run once, in the background, with its log watched.
7. Final message = report: what was built, exact commands, measured numbers with log paths, what failed, what remains.
