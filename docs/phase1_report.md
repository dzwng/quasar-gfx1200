# Phase 1 report — Foundation (quasar-gfx1200)

Date 2026-12-10. Worker: Phase-1 implementation. Everything below was measured on this machine; every number
names the log it came from (all logs under `logs/`, git-ignored).

## 1. Verdict

| Gate item | Result |
|---|---|
| NVFP4 nibble order proven | **DONE**: low nibble = even column. FP8 = OCP E4M3FN. `norm_topk_prob=True` confirmed (§4) |
| Reference coherent on ≥ 2 prompts (chat prose + code) | **PASS**: 3 chat prompts (prose, code, story), all coherent (§5.4) |
| Engine vs reference, ≥ 2 prompts × ≥ 16 positions: no NaN/Inf | **PASS**: 0 non-finite values over 231 positions |
| … logits cos > 0.9999 **and** KLD < 0.001 at **every** position | **FAILS on 2 of 3 prompts, at 1 position each** (prose pos 22: cos 0.99972734, KLD 1.612e-3; story pos 37: cos 0.99912840, KLD 2.648e-3; story pos 38 cos 0.99968 (KLD 1.6e-4)). Code passes (min cos 0.99999995, max KLD 2.5e-7). The cause is a measured routed-expert near-tie (8th vs 9th expert), not a kernel error (§5.3) |
| Per-layer cosine, all 40 layers | reported (§5.2) |
| Top-1 agreement | 74/74, 74/74, 83/83 = **231/231** |
| Engine greedy ≥ 32 tokens coherent and equal to the reference | **PASS**: 40/40 identical tokens on all 3 prompts |
| VRAM well under 15.6 GiB | 6.373 GiB device total (engine arena 6.089 GiB); 6.623 GiB at `--max-ctx 4096` |
| Extra: 2.2k context (not a gate item) | greedy 24/24 equal; per-position gate fails at 141/324 positions, about as often as the reference fails against itself (119/324), §6 |

I did **not** relax the threshold or change the reference to pass. §5.3 has the evidence that the failing positions
sit at the FP32 noise floor: the **reference compared with itself** (prefill chunk 64 vs token-by-token) fails at
exactly the same prose position with KLD 1.610e-3. Compared with the token-by-token reference (the engine's own
processing order) the engine passes prose and code and still fails story pos 37.

## 2. What exists

| File | Role |
|---|---|
| `CMakeLists.txt` | hipcc, `--offload-arch=gfx1200`, Release, C++20, no fast-math. Targets `quasar`, `hosttest`, `select_test` |
| `scripts/build.sh` | configure + build (Ninja if present, else Make); log `logs/build.log` (0 warnings) |
| `scripts/safe_run.sh` | inkling port: `HIP_VISIBLE_DEVICES=0`, refuses to start at GPU0 ≥ 88 °C (reads `rocm-smi -d 0` only), hard timeout `SAFE_TIMEOUT` (default 600 s) |
| `src/common.hpp` | model constants, HIP_CHECK, exact host decoders (BF16, E4M3FN, E2M1) |
| `src/safetensors.{hpp,cpp}` | `ShardSet`: mmaps all 11 shards, parses the headers (124,267 tensors, 46,861,194,748 B, 0.05 s), typed accessors `bf16/u8/f8/f32/i64/f32_scalar` that check dtype and shape |
| `src/expert_pack.{hpp,cpp}` | expert record: ONE contiguous record = 256 B header (magic, layer, expert, 3× `weight_scale_2`, 3× `input_scale` [loaded, ignored]) + gate W + up W + down W + their 3 FP8 scale arrays; every array 256-B aligned; 1,769,728 B. Same bytes are meant for the pinned host arena and a VRAM slot |
| `src/ple.{hpp,cpp}` | `PleHash` (n-gram ids from the checkpoint buffers `layer_multipliers`, `ngram_heads_vocab_sizes`, `ngram_heads_offsets`, `weight_scale`), `PleReader` (raw `io_uring` syscalls via `<linux/io_uring.h>`, probe read at start, `pread` fallback, same interface) |
| `src/kernels.{hpp,hip}` | Phase-1 baseline kernels: one BF16 GEMV, one NVFP4 expert GEMV (gate+up fused with SiLU, down), grouped RMSNorm, HC mix/inject, GDN conv/prep/recurrent/gated-norm, indexer prep + exact top-512 selection, QSA q/kv prep + attention, router softmax/top-8, PLE decode/gate/conv |
| `src/engine.{hpp,cpp}` | token-by-token forward with cache; dense BF16 + lm_head resident; embed row read from host mmap per token; experts uploaded on demand into an LRU slot cache (`--expert-slots`, default 1024) |
| `src/main.cpp` | CLI `build/quasar` |
| `tests/hosttest.cpp` | host-only checks: header parse, PLE ids+rows (both backends), record packer, RoPE inv_freq |
| `tests/select_test.cpp` + `ref/test_select.py` | GPU test of the indexer top-512 selection (> 2048 tokens, exact ties) against the reference rule |
| `scripts/tok.py` | tokenizer helper (compat `tokenizer.json` + compat chat template) |
| `ref/ckpt.py` | zero-copy lazy mmap view of the shards (torch views, no copies) |
| `ref/qwen4_ref.py` | FP32 CPU reference (lazy, layer-streaming, only selected experts dequantised; FP32 dense weights cached on first use) |
| `ref/run_ref.py` | reference CLI: greedy, dumps, scoring, `--single-layer`, `--act-bf16` (info), `--nibble`, `--fp8`, `--no-norm-topk` (proof controls), `--dump-from` |
| `ref/qdump.py` | dump format shared by engine and reference (per position: 40 × 8192 residual + 248,320 logits, FP32) |
| `ref/compare.py` | parity: logits cos / max\|d\| / KLD(ref‖eng) float64 / top-1 / NaN-Inf, per-layer cosine, fixed gate |
| `ref/greedy_cmp.py` | greedy token streams, first divergence + both margins |
| `ref/test_host.py` | byte-exact comparison of `hosttest` output with Python |
| `scripts/run_parity.sh` | the Phase-1 gate run (3 prompts) |
| `scripts/run_hosttests.sh` | host-only loader tests |
| `scripts/run_longctx.sh` | extra: 2,200-token prompt so the top-512 block selection is active |

## 3. Commands

```bash
scripts/build.sh                                    # -> build/quasar, build/hosttest
scripts/run_hosttests.sh                            # loader/PLE/packer vs Python (no GPU)
python3 scripts/tok.py chat "Explain ..." --effort off --out p.ids
SAFE_TIMEOUT=600 scripts/safe_run.sh ./build/quasar --tokens p.ids --gen 40 [--dump-layers f.qdmp] [--max-ctx 4096] [--expert-slots 1024]
python3 ref/run_ref.py --tokens p.ids --gen 40 --dump ref.qdmp --out-tokens seq.ids --json-out ref.json
python3 ref/compare.py ref.qdmp eng.qdmp
python3 ref/run_ref.py --single-layer 27 --from-dump eng.qdmp
scripts/run_parity.sh            # full gate (GEN=40, REF_CHUNK=64 default; REF_CHUNK=1 = token-by-token reference)
scripts/run_longctx.sh           # > 2048-token context
scripts/safe_run.sh ./build/select_test logs/kerneltest/select.bin && python3 ref/test_select.py logs/kerneltest/select.bin
```
Engine CLI: `--model DIR` (default `$MODEL`), `--tokens FILE`, `--gen N`, `--dump-layers FILE`, `--dump-from POS`,
`--max-ctx N`, `--expert-slots N`, `--out-tokens FILE`, `--no-stop`, `--ple uring|pread`.

## 4. NVFP4 nibble order, FP8 decoding, `norm_topk_prob`

Reference, teacher-forced mean log-prob (logs `logs/nibble/score_*.json`), `para1` = the opening of *A Tale of Two
Cities* (101 scored tokens), `para2` = a plain photosynthesis paragraph (66 tokens):

| Hypothesis | para1 mean log-p / ppl / top-1 | para2 mean log-p / ppl / top-1 |
|---|---|---|
| **low nibble = even element, E4M3FN, norm_topk=True** | **−0.142 / 1.153 / 0.960** | **−0.960 / 2.611 / 0.773** |
| high nibble = even element | −3.298 / 27.06 / 0.485 | −7.315 / 1503 / 0.121 |
| E4M3 read as e4m3fnuz (values halved) | −0.686 / 1.986 / 0.881 | −4.726 / 112.9 / 0.182 |
| `norm_topk_prob=False` | −0.631 / 1.879 / 0.871 | −4.676 / 107.4 / 0.182 |

Greedy continuations (chat template, effort off, 40 tokens; `logs/nibble/gen_*.json`):
- low nibble, prose: *"The sky appears blue because of a phenomenon called **Rayleigh scattering**. When sunlight reaches Earth's atmosphere, it interacts with gas molecules …"*
- high nibble, prose: `'\n\n33.3.\n33.\n\n\n\n…'`
- low nibble, code: *"# Python Function to Check for Prime Numbers\n\nHere's a well-documented function … def is_prime(n):"*
- high nibble, code: `'.\n.\n.\n.\n…'`
- raw text "The capital of France is" → low: *" Paris. The capital of Germany is Berlin"*, high: *" a a apapapbide"* (`logs/ref/smoke_*.log`).

Conclusion: `w = e2m1(nibble) × e4m3fn(weight_scale) × weight_scale_2` with the **low nibble holding the even
(first) element**, exactly as the lock and the inkling kernels assumed; E4M3 is the OCP `float8_e4m3fn` (scale bytes
85..126 → 13..448); `norm_topk_prob=True` is right. The engine uses exactly this decode.

## 5. Parity (`scripts/run_parity.sh`, logs `logs/parity/`)

Prompts (chat template, `reasoning_effort="off"`, 35/35/44 prompt tokens), reference greedy 40 tokens; engine run
teacher-forced over the reference's token sequence (dump of every position) and separately in greedy mode.

### 5.1 Logits (`logs/parity/cmp_{prose,code,story}.log`)

| Prompt | positions | min cos | max KLD | mean KLD | max\|d\| | top-1 | non-finite | gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| prose | 74 | 0.99972734 | 1.612e-3 | 2.31e-5 | 0.256 | 74/74 | 0 | FAIL (pos 22 only) |
| code | 74 | 0.99999995 | 2.502e-7 | 1.81e-8 | 6.3e-3 | 74/74 | 0 | PASS |
| story | 83 | 0.99912840 | 2.648e-3 | 3.50e-5 | 0.658 | 83/83 | 0 | FAIL (pos 37; pos 38 cos 0.99968) |

All other positions: cos > 0.99999, KLD < 1e-4.

### 5.2 Per-layer residual cosine (min over all positions; `logs/parity/cmp_*.json`)

Layers 0–19: 1.0000000 on all three prompts. Below, the layers where anything moves:

| Layer | type | prose | code | story |
|---|---|---|---|---|
| 0–19 | GDN/QSA (+PLE at 1) | 1.0000000 | 1.0000000 | 1.0000000 |
| 20–26 | | 1.0000000 | 1.0000000 | 0.9999999 |
| 27 | QSA | **0.9999321** | 1.0000000 | 0.9999999 |
| 28 | GDN | 0.9998072 | 1.0000000 | 0.9999999 |
| 29 | GDN | 0.9998354 | 1.0000000 | 0.9999999 |
| 30 | GDN | 0.9996512 | 1.0000000 | 0.9999999 |
| 31 | QSA | 0.9995839 | 1.0000000 | 0.9999999 |
| 32 | GDN | 0.9995884 | 1.0000000 | 0.9999999 |
| 33 | GDN | 0.9997462 | 1.0000000 | 1.0000000 |
| 34 | GDN | 0.9997396 | 1.0000000 | 0.9999999 |
| 35 | QSA | 0.9997382 | 1.0000000 | 0.9999999 |
| 36 | GDN | 0.9997008 | 1.0000000 | **0.9997809** |
| 37 | GDN | 0.9996628 | 1.0000000 | 0.9997448 |
| 38 | GDN | 0.9996681 | 1.0000000 | 0.9997099 |
| 39 | QSA | 0.9996893 | 0.9999999 | 0.9993555 |

(The full 40 × 3 table is in the JSON files; the minima below 1.0 come from the single outlier positions.)

Single-layer mode (reference layer fed with the engine's own layer input, all positions; `logs/parity/summary.log`,
`single_*.json`): L0, L1 (PLE), L3 (QSA), L20, L39 and the two tie layers L27 (prose) and L36 (story):
min cos 1.00000000 everywhere (1 − cos ≤ 1e-11), max\|d\| ≤ 2e-6 for early layers, ≤ 3.3e-4 at L39 (residual
norm ~10²). **No kernel drift is visible at any layer tested.**

### 5.3 The two failing positions are routing near-ties at the FP32 noise floor

`logs/parity/route_probe_{prose,story}.log` (router softmax of the MLP input, computed by the reference from each
side's own layer input):
- prose pos 22, layer 27: experts 99 and 241 at p = 0.010091 / 0.010091; 8th−9th gap 3.9e-8 (engine input) and
  2.4e-8 (reference input), relative 2.4e-6. Engine picks 99, reference (chunk 64) picks 241.
- story pos 37, layer 36: experts 249 and 19 at p = 0.007413 / 0.007413; gap 9.9e-8 / 1.8e-7, relative 1.3e-5 /
  2.4e-5. Engine picks 249, reference picks 19.

One different expert at one layer changes that position's logits by up to 0.26 / 0.66 and gives KLD 1.6e-3 /
2.6e-3. The upstream residuals differ only at the 1e-7 level (layer cos 1.0000000), i.e. these ties are decided
by FP32 summation order.

Control (`logs/noise/`): the **reference against itself**, prefill chunk 64 vs token-by-token (chunk 1), same math,
only different BLAS shapes / summation order:

| | prose | code | story |
|---|---|---|---|
| ref(64) vs ref(1) | **FAIL**: pos 22 cos 0.99972721, KLD 1.610e-3 (identical flip) | PASS (KLD 3.1e-7) | PASS (KLD 1.2e-6) |
| engine vs ref(1) | PASS (min cos 0.99999992, max KLD 4.0e-7) | PASS (max KLD 6.6e-7) | FAIL: pos 37 cos 0.99912761, KLD 2.681e-3 |

So the reference does not satisfy the gate against itself on prose; the threshold "at every position" cannot be met
by any FP32 implementation whose summation order differs from the reference's when a routing tie is that close.
Greedy streams are unaffected (all ties sit at positions with large top-1 margins). I left the threshold and the
reference unchanged; the orchestrator decides how to treat routing ties (options: report ties separately with the
router gap as evidence, or use an FP64 reference as the arbiter — not done here).

### 5.4 Greedy (`logs/parity/eng_gen_*.log`, `ref_*.json`)

| Prompt | identical tokens | min ref margin | min engine margin | text (decoded, both identical) |
|---|---|---|---|---|
| prose | 40/40 | 0.2032 | 0.2034 | "The sky appears blue because of a phenomenon called **Rayleigh scattering**. When sunlight reaches Earth's atmosphere, it interacts with gas molecules (mainly nitrogen and oxygen) that are smaller than the wavelength of" |
| code | 40/40 | 0.4271 | 0.4263 | "# Python Function to Check for Prime Numbers\n\nHere's a well-documented function that checks whether a number is prime:\n\n```python\ndef is_prime(n):\n    \"\"\"\n    Check if" |
| story | 40/40 | 0.0281 | 0.0278 | "The bottle surfaced on the morning tide like something the sea had been holding in its mouth for years—cork dark with age, glass clouded to the color of old sea glass, and inside it" |

No divergence, so there is no first-divergence margin to report.

### 5.5 Pure-BF16-activation reference (informational only, `logs/noise/cmp_bf16_*.log`)

Reference with every linear input/output rounded to BF16 (an HF-bf16-like run), teacher-forced on the same
sequences, against the FP32 reference:

| | prose | code | story |
|---|---|---|---|
| top-1 agreement | 68/74 | 69/74 | 73/83 |
| mean / max KLD | 4.7e-2 / 0.59 | 2.4e-2 / 0.73 | 6.9e-2 / 0.57 |
| min logits cos | 0.931 | 0.964 | 0.819 |

The engine-vs-reference differences (mean KLD 2e-8 … 4e-5) are 3–6 orders of magnitude below what BF16 activations
would cost.

## 6. Extra: context > 2048 (top-512 selection active) — `scripts/run_longctx.sh`, `logs/longctx/`

This is an extra check, not part of the gate. The prompt is the first 2,200 tokens of `$MODEL/LICENSE.upstream`
(Apache-2.0 text). The reference greedily generates 24 tokens. The engine then runs `--max-ctx 4096` teacher-forced
over the 2,224-token sequence, with dumps of positions 1900–2223, and also runs greedy. Positions 1900–2050 attend
to every token. From position 2051 on, the top-512 block selection is active (2,048 block tokens + tail).

| Comparison (positions 1900–2223, 324) | min logits cos | max KLD | mean KLD | top-1 | positions failing the gate | log |
|---|---:|---:|---:|---:|---:|---|
| engine vs ref (chunk 64) | 0.98898 | 1.29e-2 | 1.26e-4 | 324/324 | 141 | `logs/longctx/cmp_long1900.log` |
| **ref (chunk 64) vs ref (chunk 1)**, control | 0.99080 | 1.40e-2 | 1.54e-4 | 324/324 | 119 | `logs/longctx/cmp_ref64_vs_ref1_long1900.log` |
| engine vs ref (chunk 1) | 0.99367 | 8.99e-3 | 1.02e-4 | 324/324 | 155 | `logs/longctx/cmp_ref1_vs_eng_long1900.log` |

- **Greedy:** the engine equals the reference for all 24 generated tokens. The minimum margin is 0.1571 for the
  reference and 0.1253 for the engine (`logs/longctx/greedy_long.log`).
- **Per-layer residual cosine** (min over positions): 1.0000000 up to L12 in all three comparisons. It first drops at
  L15 (QSA), to 0.99988. Through L17–L23 it falls to 0.97–0.99. The reference against itself has the same profile
  (L17 0.99051, L23 0.97288) as the engine against the reference.
- **First deviating layer** (`logs/longctx/first_layer_long1900.log`): every position has a first layer where 1−cos > 1e-6
  between engine and reference (chunk 64), always in L15–L25. With 2,200 tokens × 40 layers × top-8 routing, some
  earlier positions hit routing near-ties like those in §5.3. The flipped expert changes those positions' KV, indexer
  keys and GDN state, and that perturbs every later position.
- **Dense region vs selection region:** the gate is failed in the dense region (1900–2050, no selection) as well as in the
  selection region. So the drift does not come from the top-512 selection. The selection kernel itself matches
  the reference rule exactly, ties included (§7).

Conclusion: at 2k context, the per-position gate is far below the noise floor of FP32 arithmetic with MoE routing.
The two summation orders of the reference itself disagree about as much as the engine and the reference do: cos ≈ 0.99,
KLD up to 1.4e-2. The engine is no further from either reference run than the two reference runs are from each
other. Greedy output agrees, and top-1 agrees at 324/324 teacher-forced positions. A per-position gate at long context
needs a different arbiter, such as an FP64 or fixed-order reference, or a distributional criterion. This was not done.

Resources at `--max-ctx 4096`:
- Arena 6.158 GiB (KV 80 MiB, indexer keys 12.5 MiB, RoPE 1 MiB).
- Device used 6.609 GiB after load and 6.623 GiB at the end.
- Prompt speed 27.4 tok/s (2,200 tokens in 80.4 s); generation 26.3 tok/s at 2.2k context (`logs/longctx/eng_gen_long.log`).

## 7. Loader / PLE / packer tests (`scripts/run_hosttests.sh`, `logs/hosttest/hosttests.log`)

- Header parse: 11 shards, 124,267 tensors, 46,861,194,748 B, 0.052 s.
- PLE (58 positions incl. EOS-separated segments, `EOS EOS`, ids 0 and 248319): 16 row ids and all 16 × 128 row
  bytes identical to the Python reference (which calls HF's `_shift_right_ignore_eos` and the HF hash) for both
  backends; `io_uring` output == `pread` output. 0.012 ms/token (io_uring) / 0.013 ms/token (pread), page cache hot.
  `weight_scale` = 0.0051269531 read from the checkpoint.
- Expert records (L0/E0, L3/E77, L17/E200, L39/E255): byte-identical to the checkpoint tensors, scale_2 and
  input_scale exact.
- RoPE inv_freq computed by the engine: bit-identical to torch's (`logs/rope_inv_freq.txt`).
- Indexer selection kernel (`logs/kerneltest/select.log`): 24 cases, nb = 512…2048 complete blocks
  (positions 2048…8191, all 4 tail lengths), random keys plus duplicated and zero keys so that up to 160 blocks
  tie exactly with the 512th: token lists identical to the reference rule in 24/24 cases.

## 8. Engine resources (`logs/parity/eng_gen_*.log`, `eng_tf_*.log`)

- Load: 0.31–0.58 s total, dense BF16 upload 4.32 GiB in 0.20–0.35 s — **page cache hot** (the shards were read
  shortly before; no sudo, so no cold-cache measurement was possible). Cold reads from NVMe will be slower.
- VRAM: engine arena 6.089 GiB = dense BF16 3,448.9 MiB + lm_head 970.0 + expert slots 1,728.2 (1024 × 1.69 MiB)
  + GDN states 62.8 + KV 20.0 (max-ctx 1024) + indexer keys 3.1 + scratch/rope/PLE state 2.0. Device used at end
  6.373 GiB of 15.922 (0.078 GiB before start). With `--max-ctx 4096`: see §6.
- Host RAM: RssAnon 0.09–0.10 GiB; RSS 12 GiB is file-backed (mmap'd checkpoint pages = page cache, reclaimable).
- Speed (not a goal of this phase): 26 tok/s prompt, 27–29 tok/s decode, short context, 1024 slots; LRU expert
  misses dominate the first tokens.
- Reference: ~0.1 s/token prefill, ~1 s/token decode, RSS ~13 GiB (FP32 dense cache + 384-expert LRU).

## 9. Deviations, findings, things the lock gets wrong or leaves out

1. **GDN gated RMSNorm weight is NOT zero-centred.** §1.1 says "All RMSNorm weights are stored zero-centred".
   `Qwen4ExpTextRMSNormGated` (`linear_attn.norm`) multiplies by `weight` directly (init ones), and the checkpoint
   values confirm it (layer 0: mean 0.951, min 0.859, max 1.039). All `Qwen4ExpTextRMSNorm` weights (hc_norm,
   q/k_norm, indexer layernorms, PLE norms) are zero-centred (1 + w). Both reference and engine follow the code.
2. **Expert record is 1.6875 MiB + 256 B**, not exactly 1.6875 MiB: the checkpoint payload is exactly
   1,769,472 B; the three `weight_scale_2` (plus the three ignored `input_scale`) need a header. 256 B keeps every
   array 256-B aligned. All 10,240 experts: 17,282.5 MiB instead of 17,280 MiB (+2.5 MiB). Phase 3 sizing must use
   `ExpertRecord::kBytes` = 1,769,728.
3. **Routing near-ties make the "every position" KLD gate unreachable at the FP32 noise floor** (§5.3, §6). The
   lock's "tree summation" rule cannot remove ties of relative width 1e-6..1e-5. At 2k context the effect
   compounds through KV/GDN state: the reference against itself has min logits cos 0.9908 and KLD up to 1.4e-2.
   Future phases' parity gates (especially long-context ones) need an arbiter that accounts for this.
4. Not stated in the lock but implemented from the code: the 4 hyper-connection streams start as 4 copies of the
   embedding row (`hidden_states.repeat(1, 1, hc_count)`); PLE is added to the residual **before** layer 1's
   attention hyper-connection, with `norm_query` applied to the full 8192-wide residual; PLE conv output is
   `gv + silu(conv(norm_conv(gv)))`; GDN conv state needs only 3 past inputs (HF stores 4, the oldest is unused).
5. The HF code casts RoPE cos/sin to the activation dtype; with FP32 activations both sides use FP32 cos/sin
   (inv_freq bit-identical to torch).
6. Environment hazard: **numpy 1.26.4 under Python 3.14 corrupts operands through temporary elision** (`a - b` on
   large arrays overwrote `a`; reproduced in isolation). It made the first KLD numbers garbage; `ref/compare.py`
   now does all arithmetic in torch float64. Any future numpy-based tooling here must avoid numpy operators on
   large arrays (or numpy must be upgraded — not done, outside the project).
7. Tokenizer: the compat tokenizer tokenises a literal `<think>` inside user text as the special token 248068 (the
   native Qwen4 tokenizer treats it as text). Our prompts do not contain it.

## 10. Not done / left for later phases

- Indexer selection beyond 2048 tokens is exercised by the kernel test (§7) and the single extra run of §6 only.
- The expert cache is a trivial synchronous LRU (host pack from mmap → pinned staging → `hipMemcpyAsync` → sync per
  layer); there is no pinned arena yet (Phase 3).
- Kernels are the simple baseline (no tuning, one host sync per layer for routing).
- No cold-page-cache load measurement (needs dropping caches = sudo).
- No FP64 reference.
