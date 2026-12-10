# Phase 4 report: lossless speculative decoding (DFlash2 + native MTP) with exact rollback

Base: HEAD `f52a225` (Phase 3). Nothing has been committed (`git status` shows the Phase-4 changes as modified or
untracked files). `ARCHITECTURE_LOCK.md` is unchanged. Proposed corrections are in section 9.

## Summary

**Gates: all pass.**
* **Spec gate:** 11/11 comparisons have identical tokens AND a byte-identical final state against spec-off. This covers 3 prompts × {dflash2, mtp}, tiny paged tiers, and seeded T=0.7.
* **Stress gate:** 18/18 identical. All 144 (rows kept, M, position mod 4) combinations are covered.
* **Kernel tests:** 67/67.
* **P3 identity:** 40/40 bit-identical to Phase 2.
* **`run_all_gates.sh`:** all green, with gate artifacts byte-identical to Phase 3. The known 3/90,690 audit item is unchanged.

**Speed** (spec off → dflash2 / mtp, tok/s, 256 tokens, T=0):

| Prompt | off | dflash2 | mtp |
|---|---:|---:|---:|
| prose | 42.5 | 51.0 | 56.0 |
| code | 41.7 | 70.3 | 60.3 |
| cybersecurity | 41.5 | 59.6 | 58.1 |
| 64K chat | 39.2 | 43.1 | 53.1 |

* A useless drafter costs 3–4 %.
* **The ≥ 60 tok/s target is met only on code**: dflash2 70.3, mtp 60.3.
* The 80–140 aim is not reached anywhere.
* Precision is untouched: every weight is exact BF16/NVFP4/FP8 as before, the draft KV is BF16, and all states are FP32.


## 1. Files

| File | What |
|---|---|
| `src/k_attn.hip`, `src/k_dense.hip`, `src/kernels.hpp` | out-of-place variants of `gdn_conv`, `gdn_recurrent`, `ple_conv_add` (optional `*_out` state pointer; identical arithmetic); new `ple_state_roll` (state after the first `a` rows: pure copies) and `tap_mean`; the HC mixer's precomputed `silu(d/4)` path now also serves M = 2..8 (identical expression, bitwise-tested) |
| `src/engine.hpp`, `src/engine.cpp` | verify mode (`set_verify`, `accept(a)`), mean taps for any M, the `before_cache` hook (drafters are allocated before the expert slot cache is sized), accessors, and `host_direct` (secondary task (a), section 7) |
| `src/safetensors.cpp` | `ShardSet` also opens a single `model.safetensors` (the `dflash2/` directory) |
| `src/kdraft.hpp`, `src/k_draft.hip` | draft kernels: RMSNorm rows (direct or 1+w), the DFlash2 grouped dynamic conv, per-head norm with full-dim NeoX RoPE, BF16 context K/V ring writes, windowed block attention (bidirectional or causal), exact top-16 over the vocabulary (ties go to the lower id), the candidate-selector walk, the BF16 MTP expert kernels, and stream broadcast |
| `src/drafter.hpp` | `Drafter` interface; `HostMapped<T>` (coherent pinned buffers that kernels read and write directly) |
| `src/dflash2.hpp/.cpp` | DFlash2 block drafter |
| `src/mtp.hpp/.cpp` | native MTP drafter (chained) |
| `src/sampler.hpp` | the single sampler used by spec-off and spec-on (greedy argmax, or seeded top-k / top-p) and the one-pass argmax+margin |
| `src/spec.hpp/.cpp` | the verify / accept / rollback loop, adaptive width, debug corruption, statistics |
| `src/main.cpp` | CLI flags, the spec-aware prefill (each chunk is fed to the drafter) and generation |
| `tests/kernel_tests.cpp` | `test_spec()`: 11 new bitwise checks (section 5.3) |
| `scripts/run_spec_gate.sh`, `scripts/run_spec_stress.sh`, `scripts/run_spec_bench.sh` | the Phase-4 gates and the benchmark |
| `scripts/run_bench_ctx.sh` | `OUT=` override so Phase-4 runs do not overwrite `logs/p3/bench` |
| `CMakeLists.txt` | new sources |

## 2. The DFlash2 tap: resolved

`dflash2/model.safetensors` has `fc.weight` of shape (2048, 10240) = 5 taps × 2048. The engine residual is 8192
wide: 4 hyper-connection streams of 2048. **The tap is the arithmetic mean of the 4 streams of the residual after
target layer L is complete** (attention and MoE outputs both added), for the 0-indexed layers
L ∈ {19, 23, 27, 31, 35} (`dflash_config.target_layer_ids`). No norm is applied to it. The drafter applies
`fc` and then `hidden_norm`.

Sources:
* `qwen-3.8-flash-next/upstream/src/kernels/cuda/dflash2.cu:911` `tap_gr_kernel`: `out = (Σ_c R[c] + bo·Σ_c 2σ(inj_c/hc)) / hc`. This is the stream mean of the residual with the layer's block output folded in. The sibling calls it in `src/core/verify.cpp` right after the layer's FFN write.
* `qwen-3.8-flash-next/upstream/tools/dflash2/README.md`: "the completed layer output (the mean of the 4 hyper-connection streams, the quantity the drafter was trained on)".
* The z-lab DFlash convention `hidden_states[layer_id + 1]` is the output of layer `layer_id`.

In our engine, layer L's MoE write is folded into the residual by the grouped `add_norm` at the start of layer
L+1, so `capture(L)` runs there. The tap is `k::tap_mean` (`(((x0+x1)+x2)+x3)·0.25`), written into
`taps_dev_[M][5][2048]`.

**Measured check** (code prompt, forced width 7, 128 tokens; `logs/p4/smoke/exp_*`):

| Tap | Mean emitted tokens per verify |
|---|---|
| mean of the 4 streams | 3.63 |
| stream 0 only | 2.49 |
| stream 3 only | 1.65 |

A sum instead of the mean is irrelevant: it is scale-invariant through `fc` and the RMSNorm.

## 3. Draft-model math (source references)

### 3.1 DFlash2

The reference is z-lab `DFlash2DraftModel`, as ported in
`qwen-3.8-flash-next/upstream/tools/dflash2/dflash2_ref.py`. Dimensions come from our
`dflash2/config.json`: 5 layers, 16/2 heads × 128, intermediate 6144, window 2048, θ = 1e7 with full rotary
(NeoX), block 8, mask id 248077, conv kernel 2, conv group 16, selector rank 256, top-16, `use_gemma_norm`
false (all its norms use the direct weight).

* **Context row j** (target position j): `h = RMSNorm_hidden_norm(fc(tap_j))`. Then, per layer,
  `K_j = RoPE_j(k_norm(k_proj h))` and `V_j = v_proj h` go into a BF16 ring of 2048 slots (slot = j mod 2048;
  5 layers × 2 × 2 × 128 × 2 B = 5,120 B per position, 10 MiB). Only accepted positions are written.
* **Block at s.** The anchor is the last emitted token, not yet in the target. It sits at position s, with 7 mask
  tokens at s+1..s+7. Their embeddings come from the target's BF16 `embed_tokens`. Per layer:
  1. `r = h`, `x = RMSNorm(h)`.
  2. `dyn = kernel_projection(x)` viewed as [8][2][2][128].
  3. `x = conv(x, dyn[:,0], base[0])`, where `conv(x)[r][i] = Σ_{o∈{0,1}} base[o][i]·x[r−o][i] + dyn[r][o][i/16]·x[r−o][i]` and `x[−1] = 0`.
  4. q, k, v; q_norm and k_norm; RoPE at s+r.
  5. Attention of row r over the context positions `[max(0, s+r−2047), s−1]` plus all 8 block rows (bidirectional, as in the reference), scale 128^−½, GQA 8:1.
  6. `h = r + conv(o_proj(att), dyn[:,1], base[1])`.
  7. The MLP half has the same structure with `mlp_conv`.
* **Final.** `RMSNorm_norm(h)`. Rows 1..k go through the target `lm_head` (BF16) and are reduced to top-16
  (value and id). The selector walks `pred = anchor`; for each i,
  `score_c = unary_c + B[cand_c] · (A[pred] ⊙ hp_i)` with `hp = hidden_projection(out)`. It takes argmax (first),
  then `pred = cand_j`. A and B are the BF16 predecessor and successor codebooks (248320 × 256).
* **VRAM.** 790,317,568 B of exact BF16 weights (753.7 MiB), plus 10 MiB context KV and 17 MiB buffers, inside
  the reserve. With spec on, the default `--reserve-mib` drops to 128, because the drafter is allocated in the
  `before_cache` hook before the slot cache takes what is left.
* **Measured.** The checkpoint config says `is_causal: true`. Causal block attention measured 2.12 / 3.63 against
  2.05 / 3.63 for bidirectional (prose / code, forced width 7), which is the same within noise. The reference
  (bidirectional) is kept, and a kernel switch exists.

### 3.2 Native MTP

Sources: vLLM `qwen4_exp` MTP as transcribed in `qwen-3.8-flash-next/upstream/src/core/mtp.cpp`
(`record_front` from 1054, `record_rest` from 1177; HF `qwen4_exp` has no MTP code). All 31 `mtp.*` tensors are
exact BF16 in VRAM, including the 256 BF16 experts (1.5 GiB). The total is about 1.63 GiB, loaded only with
`--spec mtp`. The expert slot cache shrinks automatically (it is sized after `before_cache`).

* Cell c pairs the target's final multi-stream residual `R_c` (8192 wide, before the HC mixer; the engine's `x_`
  row after the last fold) with the token at c+1, at RoPE position c. It predicts the token at c+2.
* The cell's steps:
  1. `e = fc_embedding(RMSNorm_(1+w)(embed(tok)))`.
  2. `h = fc_hidden` applied per 2048-stream to `RMSNorm_(1+w)(R)`, the norm taken over all 8192. The per-stream alternative `--mtp-hnorm stream` measured 2.70 against 2.76 for the full norm, so the full norm is the default.
  3. `R' = h + e` (e added to each stream).
  4. Attention HC, then a QSA layer with its own K/V and the same q/k norms, partial RoPE 64 and gate as the target. Attention is dense over the last 512 blocks plus the tail, the model's selection budget, as a sliding window over a private ring of 1024 units.
  5. Then `R' += attn·inj`, MLP HC, MoE (router top-8 of 256, renormalised, BF16 experts plus the shared expert with sigmoid gate), and `R' += y·inj`.
  6. The MTP HC mixer, then the target `lm_head`, then argmax.
* **Chaining.** Draft j+1 uses the cell output residual `R'` of draft j together with draft j's token. Up to 7 steps are chained, and the adaptive width decides how many.
* **Catch-up.** After every accept, the kept rows' final residuals are paired with the emitted tokens and fed in. Their K/V overwrite the slots of the speculative cells.

## 4. Exact rollback design

### 4.1 Verify

A verify step runs **one** multi-row target forward over `[anchor, d1..dk]` (M = k+1 ≤ 8) and returns logits
for every row. Every emitted token comes from the sampler (`src/sampler.hpp`), the same function spec-off uses,
applied to row i's logits in emission order:

* At T = 0 it is argmax, ties going to the lower id.
* At T > 0 it is top-k 20, then temperature softmax in FP64, then top-p 0.95, with one uniform draw from a seeded xoshiro256** stream per emitted token.

A draft is accepted iff it equals that token. The first mismatch emits the target's own token. Rows after the
first mismatch are never sampled, so the RNG is consumed exactly as in spec-off. The logits of row i are
bit-identical to the spec-off logits at that position because the Phase-2 kernels are multi-row == single-row
(lock §2) and the inputs of rows < i are the emitted tokens.

### 4.2 State

* **GDN FP32 recurrent states, GDN conv states and the PLE conv state** (the only position-carrying states
  outside the KV store). In a verify forward they are written **out of place**: `S_ → S_alt_`,
  `conv_ → conv_alt_`, `ple_state_ → ple_alt_`, so the pre-verify state stays intact. Each GDN layer's input
  rows P (8 × 12352 floats) are kept in `Pv_[30]`.
* **`accept(a)`.**
  * If a < M, it **replays** `gdn_conv` + `gdn_recurrent` over the first a kept rows from the pre-verify states, with the same kernels and M = a, into the alternate buffers. It also runs `ple_state_roll` (the last 9 of [state, gvn rows 0..a−1], pure copies).
  * It then swaps the pointers.
  * A full accept costs nothing: just the swap.
  * This was chosen over snapshot/restore, which copies 63 MiB per step even on full accepts. The replay cost was measured (section 6).
* **Why the replay is exact.** The states are pure functions of the processed rows. The kernels process rows in
  order with per-row arithmetic fixed by the reduced index. So a rows in one call equals a rows in a longer call
  truncated, which equals a single-token calls. The last equality is the Phase-2 kernel test; the Phase-4 tests
  check replay against single-token steps for every (M, a) with M ≤ 8.
* **KV units, raw indexer keys, block keys, token history, decisions.** `rollback_to(p0+a)` then
  `commit(p0+a)`, both monotonic.
  * Frontier entries of rejected rows are dead memory: never read, overwritten by the next rows.
  * A block key is recomputed by `idx_blockkey` whenever a block completes. A partial 4-token block at the boundary is recomputed from its raw keys when it completes later, and those raw keys are the accepted rows' own. No stale block key can survive.
  * Paged tiers only ever see committed blocks.
* **Draft state.** DFlash2 writes context K/V only for accepted positions. MTP rewrites the speculative cells' K/V with the accepted rows before they can be read.
* **Gate.** The state dump (GDN/conv/PLE states, committed KV units, indexer keys, frontier tokens and raw keys, frontier block keys, token history, position) is byte-identical to spec-off. See section 5.

### 4.3 Stop handling

The last emitted token (stop token or the gen-th token) is never forwarded, exactly as in spec-off. Draft width
is limited to `remaining − 1`.

### 4.4 Adaptive width

The loop picks k ∈ [0, 7] to maximise `E(k)/C(k)`:

* `E(k) = 1 + Σ_{j≤k} Π_{i≤j} p_i`, where p_i is an EMA of the conditional acceptance at depth i.
* `C(k) = verify_ms(M=k+1) + draft_ms(k)`, both EMAs. Unmeasured entries are estimated optimistically, so every width is measured once.
* Every 16 steps it probes one draft wider. A probe that accepts nothing doubles the probe interval (up to 8×).
* k = 0 is a plain decode step. It still runs through verify mode and keeps the drafter's context current.

## 5. Gates (final binary; logs under `logs/p4/`)

### 5.1 Gate 1: `scripts/run_spec_gate.sh` (PASS)

Log: `logs/p4/spec_gate/summary.log`. Each run generates 256 tokens with `--no-stop`. A run is compared with
spec-off on two things: the token ids, and the md5 of the full-state dump (`--dump-state`: GDN/conv/PLE states,
every committed KV unit, indexer block keys, frontier K/V and raw keys, frontier block keys, token history,
position).

| Prompt | Mode | tok/s | Emitted per verify | Tokens | Final state |
|---|---|---:|---:|---|---|
| prose (chat, 35 tok) | off | 42.5 | | | |
| | dflash2 | 54.0 | 2.04 | IDENTICAL | IDENTICAL |
| | mtp | 58.8 | 2.26 | IDENTICAL | IDENTICAL |
| code (chat) | off | 41.7 | | | |
| | dflash2 | 68.3 | 3.00 | IDENTICAL | IDENTICAL |
| | mtp | 63.5 | 2.58 | IDENTICAL | IDENTICAL |
| long (2,600-token plain text; ctx up to 2,856, indexer top-512 active) | off | 40.7 | | | |
| | dflash2 | 40.5 | 1.23 | IDENTICAL | IDENTICAL |
| | mtp | 49.7 | 2.02 | IDENTICAL | IDENTICAL |
| long, dflash2, paged tiny tiers vs spec-off default | | 38.3 | 1.21 | IDENTICAL | IDENTICAL |
| code, T=0.7 seed 4242 | off / dflash2 / mtp | 41.3 / 72.3 / 61.5 | 3.07 / 2.53 | IDENTICAL | IDENTICAL |
| prose, T=0.7 seed 4242 | off / dflash2 / mtp | 41.8 / 45.9 / 54.7 | 1.58 / 1.98 | IDENTICAL | IDENTICAL |

The tiny-tier run used hot 1,536 / warm 4,096 blocks. All tiers were exercised: 5,594 hot evictions, 291,877
warm evictions, 7,130 cold writes and 288,843 cold reads.

### 5.2 Gate 2: forced rejections, `scripts/run_spec_stress.sh` (PASS)

Log: `logs/p4/spec_stress/summary.log`. Each prompt (code, prose, long) gets six runs, all compared with spec-off
at 512 tokens:

* 3 dflash2 runs with forced widths cycling 0..7..1 and random draft corruption at P = 0.15 / 0.35 / 0.6.
* 1 mtp run with corruption at 0.3.
* 2 runs with **`--spec-debug-oracle`** (dflash2 and mtp). Drafts are the spec-off continuation with exactly one wrong token at a scheduled index. The schedule cycles all 36 (M, kept) pairs; each 121-token cycle shifts the alignment by one.

All **18/18 runs: tokens IDENTICAL and final state IDENTICAL**. Each oracle run alone covers **144/144**
(rows kept, M, position mod 4) combinations, and the union is 144/144. This covers every partial accept length
1..M for M = 1..8 at every 4-token block alignment, so a partial indexer block at the rollback boundary occurs
at every offset.

### 5.3 Gate 3: kernel tests and Phase-3 identity

**`build/kernel_tests`** (`logs/p4/kernel_tests.log`): **67 passed, 0 failed**. The 56 Phase-3 checks still pass.
This includes the HC mixer for M = 2..8 on the precomputed-activation path, which Phase 4 now also uses for
verify rows. There are 11 new checks:

* GDN out-of-place == in-place for M = 1..8, and the pre-verify state is untouched;
* GDN **replay of a rows == a single-token steps for all 36 (M, a)** (states and conv states);
* `ple_conv_add` out-of-place == in-place;
* `ple_state_roll(a)` == the state after a rows, for all (M, a);
* `tap_mean`: M rows == single rows, and an exact host replica;
* `rms_rows`: M == single;
* `df2_conv` == a bitwise host replica;
* exact top-16 with planted ties vs `std::partial_sort`;
* BF16 MTP experts: M rows == single rows.

The `select_test` and Python select check are part of `run_all_gates` (5.4).

**`P3=build/quasar scripts/run_p3_identity.sh`** (`logs/p3/identity/summary.log`; the previous evidence was
snapshotted to `logs/p3/identity_phase3_snapshot/`): **P3 IDENTITY GATE PASS, 40/40 IDENTICAL** against the
Phase-2 binary. This covers:

* 8 cache configurations: tiny16, auto, prof, lfu, lfu_prof, nopref, pfall, page;
* every position (40 layer residuals + logits) on the short and the 2,600-token prompts;
* the logits, prefill state and final state of the 512-chunk runs.

The spec-off engine with all Phase-4 changes is therefore bit-identical to Phase 2/3. The `host_direct`
default is included in this.

### 5.4 `scripts/run_all_gates.sh` (once, on the final binary)

`logs/p2` was snapshotted first to `logs/p2_phase3_snapshot/`, and `logs/p3/identity` to
`logs/p3/identity_phase3_snapshot/`.

All 6 scripts returned rc=0 (`logs/p4/all_gates_run.log`, 17:31 to 18:40). Logs are in `logs/p2/*.out`.

| Script | Result |
|---|---|
| `run_kernel_tests` | kernel_tests 67/67 PASS; `select` 32/32 identical |
| `run_chunked_prefill` | CHUNKED-PREFILL GATE PASS |
| `run_paged` | PAGED GATE PASS: paged (tiny and default) == contiguous, 80 positions of logits |
| `run_bench` | 3/3 repeat-gen rollback bit-exact PASS; 8K all-resident 23.55 ms/token (Phase 3: 24.63) |
| `run_replay_parity` | replay GATE PASS on prose, code, story and long; AUDIT PASS on prose, code and story |
| `run_gen` | engine == reference, 160/160 greedy tokens on prose and on code |

Notes:
* **Replay audit, long case.** It still reports 3/90,690 decisions above the 1e-3 rule (max 1.727e-3). This is the known, explained item of lock §8.2, **unchanged**.
* **Byte comparison with the Phase-3 evidence.** Every `replay/cmp_*`, `free_*` and `shadow_*` JSON, both `gen/audit_*.log` files and both generated-id files are **byte-identical** to `logs/p2_phase3_snapshot/`. The only difference is in the `ref_free_*.json` files, and only in the reference's own wall-time and RSS fields. Nothing is worse than Phase 3.

## 6. Benchmarks (`scripts/run_spec_bench.sh`, `logs/p4/bench/summary.log`)

Setup:
* Short chat prompts (prose 35 tokens, code, and a cybersecurity explanation: "Explain how a SQL injection attack works, why parameterised queries prevent it, and how to detect attempts in web server logs.").
* 256 generated tokens, `--no-stop`, T=0, adaptive width.
* Auto slots, LRU, `--max-ctx 4096`.
* Every spec run's tokens equal spec-off ("tokens==off" in the summary).

Columns:
* **AL** is emitted tokens per verify step: the accepted drafts + 1.
* **ms/step** is host wall time per verify step for draft / verify / rollback (accept + sync).
* **Misses/token** counts decode/verify expert-cache misses per target row.

| Prompt | Mode | tok/s | vs off | AL | ms/step: draft / verify / rollback | Misses/token | VRAM peak (GiB) | RSS (GiB) |
|---|---|---:|---:|---:|---|---:|---:|---:|
| prose | off | **42.5** | | 1 | – | 10.9 | 14.83 | 21.5 |
| prose | dflash2 | **51.0** | +20 % | 2.04 | 5.98 / 32.9 / 0.94 | 9.5 | 15.49 | 22.2 |
| prose | mtp | **56.0** | +32 % | 2.02 | 6.72 / 28.7 / 0.44 | 15.1 | 15.49 | 23.1 |
| code | off | **41.7** | | 1 | | 16.5 | 14.83 | 21.5 |
| code | dflash2 | **70.3** | +69 % | 3.11 | 6.16 / 36.9 / 0.96 | 13.2 | 15.49 | 22.2 |
| code | mtp | **60.3** | +44 % | 2.45 | 8.63 / 31.4 / 0.48 | 20.1 | 15.49 | 23.1 |
| cyber | off | **41.5** | | 1 | | 13.7 | 14.83 | 21.5 |
| cyber | dflash2 | **59.6** | +43 % | 2.34 | 6.14 / 32.0 / 0.92 | 11.4 | 15.49 | 22.2 |
| cyber | mtp | **58.1** | +40 % | 2.01 | 5.75 / 28.3 / 0.31 | 18.0 | 15.49 | 23.1 |
| code | dflash2, every draft corrupted (worst drafter) | 39.9 | −4.3 % | 1.00 | 0.46 / 24.4 / 0.10 | 19.1 | 15.49 | 22.2 |
| code | dflash2, forced width 7 | 64.5 | +54 % | 3.27 | 6.31 / 42.8 / 1.33 | 11.8 | | |
| code | mtp, forced width 3 | 59.6 | +43 % | 2.80 | 11.80 / 34.0 / 1.01 | 19.4 | | |

**Acceptance histograms** (accepted drafts per verify step, 0..7; `logs/p4/bench/summary.log`):

| Prompt | Mode | Histogram |
|---|---|---|
| prose | dflash2 | 48 42 19 14 2 0 0 0 |
| prose | mtp | 24 76 25 1 |
| code | dflash2 | 20 14 17 15 5 6 5 0 |
| code | mtp | 9 40 54 1 |
| cyber | dflash2 | 36 26 28 12 7 0 0 0 |
| cyber | mtp | 15 97 14 1 |

Each mtp histogram ends at depth 3 (the depths beyond it are 0).

### Time breakdown

`--timing`, GPU ms per target forward, code prompt; `logs/p4/timing/`:

| Category | Decode M=1 (spec off) | Verify M=8 (dflash2 width 7) |
|---|---:|---:|
| HC (norms + mixers) | 3.50 | 6.5 |
| GDN (30 layers) | 8.02 | 10.4 |
| QSA (10 layers) | 2.48 | 3.0 |
| router + shared expert | 2.93 | 4.0 |
| MoE host sync | 0.23 | 0.4 |
| experts resident | 2.85 | 11.0 |
| expert DMA wait + missed experts | 0.59 | 5.0 |
| combine + PLE | 0.97 | 1.5 |
| lm_head | 3.31 | 3.6 |
| **total** | **24.9** | **45.5** |

So a verify of 8 rows costs 1.85× one decode step. Mean verify wall ms by M (dflash2 adaptive run):

| M | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ms | 24.7 | 26.6 | 29.3 | 34.7 | 41.0 | 39.5 | 43.1 | 51.6 |

Draft costs:
* **DFlash2**: 6.1–6.4 ms per block, nearly independent of k. It is dominated by the 970 MiB target `lm_head` for the k rows (≈3.3 ms) and the 5-layer body over 8 rows (≈2 ms).
* **MTP**: 3.9–4.0 ms **per chained draft**, again mostly the full `lm_head`. That is why the adaptive width settles at k = 1–2 for MTP.
* **Rollback** (the GDN/PLE replay of the kept rows, then KV rollback/commit): 0.3–1.3 ms per step.

### Long context

**64K plain text** (`run_bench_ctx.sh` machinery, `OUT=logs/p4/bench_ctx_*`): 65,280-token prompt, 128 tokens.

| Mode | Decode tok/s | Prefill tok/s | VRAM peak (rocm-smi) | RSS (GiB) | AL |
|---|---:|---:|---:|---:|---:|
| off | 35.3 | 297 | 14.91 GiB | 22.9 | |
| dflash2 | 35.6 | 292 | 15.57 GiB | 23.6 | 1.12 (adaptive falls back to k=0 on 75 of 113 steps) |

On plain text (licence, README and Python source continuation) DFlash2 accepts little. The same holds on the
2,600-token gate prompt: forced width 7 gives AL 1.61 at 2.6K, against 1.76–1.79 for the 1,500/2,040-token
tails of the same text. So it is the text, not the long-context path. The adaptive width keeps it at spec-off
speed.

**64K chat** (`logs/p4/ctx64k_chat/`). The prompt is 63,039 tokens: the same documents wrapped in a chat turn
that asks for a technical explanation of the Python sources. Each run generates 256 tokens (`--no-stop`) and
uses the bench profile. Every mode's tokens are identical to spec-off.

| Mode | Decode tok/s | Prefill tok/s | AL | ms/step: draft / verify / rollback | Accepted-drafts histogram |
|---|---:|---:|---:|---|---|
| off | 39.2 | 309 | | | |
| dflash2 | 43.1 | 295 | 1.92 | 7.34 / 36.0 / 0.98 | 67 32 17 13 3 1 0 0 |
| mtp | 53.1 | 288 | 2.18 | 8.42 / 31.9 / 0.61 | 32 35 47 3 |


**Prefill note.** Prefill throughput today is noisy. The Phase-3 binary measured 337 tok/s at 64K today
against 372 in the Phase-3 report. Alternating 16K runs gave ours 392 / 316 and Phase-3 348 / 313 tok/s
(`logs/p4/smoke/pf16.log` runs). No prefill change is attributable to Phase 4. Spec does not touch prefill
except that the drafter consumes each chunk: DFlash2 context K/V for the last 2,047 positions; MTP cells for the
last ~2K positions.

## 7. Secondary tasks

**(a) Per-token `hipMemcpyAsync` (done).** `EngineConfig::host_direct` is on by default; `--host-direct off`
restores the Phase-3 path. The kernels now read or write small pinned host buffers directly. These buffers are
allocated `hipHostMallocMapped | hipHostMallocCoherent` (fine-grained), so no stale cache line is possible on
either side whatever the dispatch fence scopes. They are:
* router ids;
* MoE work items and members;
* attention rows and lists of the host-staged path;
* block selections;
* embedding rows;
* PLE rows.

Effects:
* This removes 3 copies per MoE layer (120 per decode forward) plus the embedding, PLE and selection copies.
* What remains per decode token is the logits D2H plus the KV commit's block-key copies (10 per completed 4-token block).
* Fences now follow the consuming kernels (`up_[i].ev` is recorded after the expert or attention kernels).
* Same bytes, same kernels: the output is bitwise unchanged (5.1–5.4).
* Decode: 40.86 vs 40.49 tok/s (on/off, `logs/p4/smoke/hd_*.log`); MoE host-sync gap 0.80 → 0.23 ms/token. No new per-token `hipMemcpyAsync` was added anywhere in Phase 4.

**(b) Router-id host sync (not done).** One host sync per MoE layer remains, because the expert-slot cache
bookkeeping is host-side by design (lock §5). With (a), the sync gap is 0.23 ms per decode token and 0.4 ms per
verify forward. Removing it would need device-side slot management, a Phase-3 design change. It was out of scope
for the remaining time and is not a blocker (no `BLOCKERS.md` entry).

**Speed target.** Speed is ≥ 60 tok/s on code (dflash2 70.3, mtp 60.3) and on cybersecurity (dflash2 59.6,
mtp 58.1, i.e. just under), but **not** on prose (dflash2 51.0, mtp 56.0). **The 80–140 aim is not reached.**

* The limits are the verify cost (8 rows = 1.85× a decode step: the GDN recurrence is sequential per row and the expert work scales with distinct experts) and the draft cost (the full 970 MiB `lm_head` per DFlash2 block or MTP step).
* Acceptance on these prompts (AL 2.0–3.1) is below the model card's GSM8K/MATH figures (4.3–5.8, which were measured with thinking on).
* Nothing was traded for precision.

## 8. CLI flags and reproduction

New flags (all in `quasar --help`):

| Flag | Meaning |
|---|---|
| `--spec off\|dflash2\|mtp` | speculative mode. DFlash2 loads `$MODEL/dflash2` (754 MiB); MTP loads the `mtp.*` tensors (1.63 GiB, only in this mode); the expert slot cache shrinks automatically |
| `--spec-k N` | maximum draft width (7) |
| `--spec-widths 1,2,..` | forced width pattern (cycled) instead of adaptive |
| `--spec-probe N` | adaptive probe interval (8) |
| `--spec-debug-corrupt P` | debug: replace each draft with a random wrong token with probability P |
| `--spec-debug-seed S` | debug RNG seed (never the sampler's) |
| `--spec-debug-oracle IDS` | stress schedule: every (M, kept) pair, drafts taken from the spec-off output |
| `--mtp-hnorm full\|stream` | MTP `pre_fc_norm_hidden` over 8192 (default) or per stream |
| `--temperature T` | 0 = greedy (default) |
| `--top-k N` | top-k cutoff (20) |
| `--top-p P` | top-p cutoff (0.95) |
| `--seed S` | sampler seed |
| `--host-direct on\|off` | secondary task (a) |

`--reserve-mib` defaults to 128 when `--spec` is on (800 otherwise).

```bash
scripts/build.sh                                   # -> build/quasar, build/kernel_tests
SAFE_TIMEOUT=1200 scripts/safe_run.sh build/kernel_tests logs/p4/kcold > logs/p4/kernel_tests.log
scripts/run_spec_gate.sh                           # gate 1 -> logs/p4/spec_gate/summary.log
scripts/run_spec_stress.sh                         # gate 2 -> logs/p4/spec_stress/summary.log
P3=build/quasar scripts/run_p3_identity.sh         # Phase-3 identity -> logs/p3/identity/summary.log
scripts/run_all_gates.sh                           # Phase-2 gates -> logs/p2/*.out
scripts/run_spec_bench.sh                          # benchmark -> logs/p4/bench/summary.log
OUT=logs/p4/bench_ctx_dflash2 CTXS=64k GEN=128 EXTRA="--spec dflash2" scripts/run_bench_ctx.sh
# single run:
scripts/safe_run.sh build/quasar --tokens logs/parity/code.prompt.ids --gen 256 --spec dflash2 [--temperature 0.7 --seed 1]
```

## 9. Weak spots and proposed lock corrections

### Weak spots

* **Acceptance is prompt-dependent.**
  * DFlash2: AL 3.0–3.1 on code, 2.0–2.3 on prose and explanation, 1.1–1.6 on raw plain text. On raw text the adaptive width falls back to plain decode, at spec-off speed.
  * MTP: a steadier 2.0–2.6.
  * No mode is best everywhere. Choose dflash2 for code and mtp for prose.
* **Draft cost is dominated by the full-vocabulary `lm_head`** (3.3 ms). A draft-only reduced-vocabulary head would not change output (drafts never decide tokens), but it would change acceptance. It was not attempted.
* **Verify scaling.** GDN goes from 8.0 to 10.4 ms and HC from 3.5 to 6.5 ms at 8 rows. Resident-expert compute rises from 2.9 to 11 ms: 8 rows touch ~30–50 distinct experts per layer. Phase-2 kernels; not retuned.
* **MTP attention approximation.** The MTP layer attends densely over the last 512 blocks plus the tail. It does not use its indexer's top-512 selection beyond that window. This affects acceptance only.
* **Adaptive width is a heuristic.** It is timing-driven, so the width sequence (and the tok/s) varies run to run. The output never does (gates 1–2). A useless drafter costs 3–4 % against spec-off over 256 tokens, mostly the first wide steps before the estimates drop, plus probes every 8–128 steps.
* **VRAM.** dflash2 at 64K peaks at 15.57 GiB (rocm-smi; limit 15.6) with the 128 MiB reserve. Raise `--reserve-mib` if anything else shares the GPU.
* **MTP RSS** is 23.1 GiB (+1.6 GiB, file-backed pages of the `mtp.*` tensors; anonymous 0.13 GiB). MemAvailable at the end was 9.6 GiB.

### Proposed corrections to `ARCHITECTURE_LOCK.md` (not applied)

1. Record the DFlash2 tap definition: the mean of the 4 HC streams of the residual after target layer L (L ∈ {19, 23, 27, 31, 35}, 0-indexed), with no norm, folded at the start of layer L+1 (section 2).
2. Record the exact-rollback contract:
   * verify forwards write the GDN/conv/PLE states out of place;
   * `accept(a)` replays the kept rows with the same kernels (M = a), then swaps;
   * KV/indexer use monotonic `rollback_to` + `commit`;
   * gates: `run_spec_gate.sh` and `run_spec_stress.sh`.
3. §9.7 (the ROCm `hipMemcpyAsync` leak): the per-token small transfers are now kernel-side accesses to fine-grained pinned memory (`host_direct`, default on).
4. The HC mixer uses the precomputed `silu(d/4)` path for every M ≥ 2 (bitwise-tested).
5. The default VRAM reserve is 128 MiB when a drafter is loaded (the drafter allocates before the slot cache is sized).
6. Sampling: a single host sampler (greedy, or seeded top-k / top-p, one draw per emitted token) shared by spec-off and spec-on.

