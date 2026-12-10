# Phase 5 report: PLD, faster verify, prefix bank, CPU vision sidecar, long-context validation

**Status: all gates PASS.** The ≥ 60 tok/s speed goal is met with the best mode on prose, code, cyber and copy, but
not on 64K and longer. Final binary `build/quasar` md5 `28a024358688d65d7df32ae487ad5890`.

| Gate | Result |
|---|---|
| Kernel tests | 73/73 PASS |
| 1. PLD + hybrids (`run_spec_gate.sh`) | 38/38 tokens + final state IDENTICAL to spec-off |
| 1b. Forced-rejection stress (`run_spec_stress.sh`) | 40/40 IDENTICAL, coverage 144/144 |
| 2. Prefix bank (`run_prefix_gate.sh`) | PASS: 15 restored == fresh (logits, state, tokens), branch/partial/tiers/contiguous/spec, LRU cap, corruption refused |
| 3. Final binary: `run_p3_identity.sh` / `run_all_gates.sh` | 40/40 IDENTICAL / all 6 rc=0; artifacts byte-identical to Phase 4; §8.2 item unchanged (3/90,690) |
| 4. Vision sidecar | cos min 0.9999999992 vs transformers FP32; correct end-to-end description; 0 VRAM, RSS 3.6 GiB |
| 5a. 256K needle (bank) | **4/4 recalled** (5/35/65/95 %); restored == fresh byte-identical; prefill 904 s, restore 4.7–17 s |
| 5b. 1M smoke | 719,987-token prompt at `--max-ctx 1048576`: prefill 52.8 min, decode 30.3 tok/s (dflash2, 64 tok), needle recalled, VRAM 15.49 GiB, MemAvailable min 6.2 GiB, cold tier 13.7 GiB written |
| 6. Speed | best-mode tok/s: prose 60.5, code 75.5, cyber 67.7, copy 117.7, 64K 55.1 (spec-off ~42) |

## 1. Files

| File | What |
|---|---|
| `src/pld.hpp` (new) | Prompt-lookup drafter: n-gram index, longest-suffix match, confidence classes, rate-based policy, extension of model drafts |
| `src/spec.hpp/.cpp` | Spec loop with three cycle kinds (model / PLD / plain), PLD stats, draft-vocabulary guard |
| `src/prefix_bank.hpp/.cpp` (new) | Uncompressed prefix bank: checkpoint tree on NVMe, longest-prefix lookup, verified restore, LRU cap |
| `src/kv_store.hpp/.cpp` | `export_committed` / `export_tail` / `import_committed` / `import_tail` / `import_finish` (any tier, any mode); hot tier clamped to the context |
| `src/engine.hpp/.cpp` | `state_bytes` / `export_states` / `import_states` / `import_finish`; `set_multimodal` (embedding injection + multimodal RoPE table) |
| `src/drafter.hpp`, `src/dflash2.*`, `src/mtp.*` | Drafter state save/load for the bank; MTP checkpoint-boundary cell; `--draft-vocab` head |
| `src/k_dense.hip` | `hc_up_mix_v_k` (verify rows, 2 ≤ M ≤ 8); `inject_rows_k` |
| `src/k_attn.hip` | `gdn_rec_v_k` (1024-thread recurrence, M ≥ 1); `rope_at_f` (multimodal RoPE, identical for text) |
| `src/kernels.hpp` | Switches for the new kernels; `QsaFrontier::rpos*`; `inject_rows` |
| `src/main.cpp` | `--spec pld\|dflash2+pld\|mtp+pld`, PLD flags, bank flags, `--draft-vocab`, `--mm` |
| `tests/kernel_tests.cpp` | New: verify kernels == Phase-4 kernels (bitwise, M = 1..8, 16, 64); multimodal RoPE with text positions == 1-D path |
| `tests/kernel_bench.cpp` | `kernel_bench N verify` (old vs new kernels), `kernel_bench N graph` (hipGraph experiment) |
| `scripts/run_spec_gate.sh`, `scripts/run_spec_stress.sh` | Extended to PLD and hybrids, copy-heavy prompt, logs in `logs/p5/` |
| `scripts/run_prefix_gate.sh` (new) | Prefix-bank gate |
| `scripts/run_spec_bench.sh` | Modes / prompts / binary / log dir as variables, copy prompt, banked 64K row |
| `scripts/needle_prompt.py`, `scripts/run_needle.sh`, `scripts/run_1m.sh` (new) | Needle prompts, 256K needle recall with the bank, 1M smoke |
| `scripts/vision_sidecar.py` (new) | CPU vision tower (FP32), prompt expansion, multimodal positions, `--validate` against transformers |
| `scripts/build.sh` | `BUILD_DIR=` for a second build tree (`build_dev/`, git-ignored) |
| `BLOCKERS.md` (new) | hipGraph, router prefetch, LFU, verify bandwidth bound, drafters under `--mm` |

## 2. Designs

### 2.1 Prompt Lookup Decoding (`src/pld.hpp`, `src/spec.cpp`)

PLD is a host-only drafter. It uses no VRAM and no GPU time. The design is inherited from inkling phase 6 (6B gate 3) and
re-implemented here. The lossless phase-6 parts are inherited; none of the lossy options.

- **Index.** For each n in [3, 5] there is a direct-mapped table (2^20 entries) mapping hash(n-gram) to the end index of
  the n-gram's most recent occurrence in the history (prompt plus everything emitted).
  - A collision can only lose a match: every hit is checked against the actual tokens.
  - n-grams are inserted lazily, so the current suffix never finds itself.
- **Lookup.** The longest suffix is tried first (5, 4, then 3), taking the most recent occurrence. The match is extended
  backwards up to 32 tokens; that length is the match's *confidence class* (3 | 4 | 5–7 | ≥ 8 | copy in progress).
- **Drafts.** The tokens that followed the occurrence. They are verified by the *same* verify forward and `accept(a)`
  as the model drafters (Phase-4 exact rollback), so the emitted tokens and the final state cannot change.
- **Policy (rate-based, measured per request).** A PLD cycle (lookup drafts only, no model-drafter forward) is chosen
  when the expected tokens/ms of its best width beats the measured rate of the alternative by 5 %:
  - expected tokens of width K: `E[K] = 1 + a + … + a^K`, where `a` is the class's per-token acceptance, estimated from
    this request's own PLD cycles with a prior;
  - PLD rate: `E[K] / (verify ms at M = K+1 + the measured fixed cost of a cycle)`;
  - the alternative is the model drafter's recent cycles, or a plain decode step when there is no model drafter.
- **Extension.** In a model cycle, if the lookup agrees with the k model drafts, its next tokens are appended (up to 7
  drafts in total) while the extension's acceptance estimate stays ≥ 0.55.
- **Bookkeeping.**
  - The model drafter still absorbs a PLD cycle's accepted rows (`step(k = 0)`), so its context stays complete.
  - The model drafter's adaptive width only sees its own drafts.
- **Modes:** `--spec pld` (no model drafter: 800 MiB more expert slots), `dflash2+pld`, `mtp+pld`.

### 2.2 Faster verify and draft (lossless)

1. **`gdn_rec_v_k`.** One 1024-thread block per value head. Thread (j, r) holds the state column slice S[r + 8u][j]
   with coalesced loads. It runs the Phase-4 kernel's per-residue chain (same operations, same order, `mul` then `add`,
   no FMA contraction) and combines the 8 partials with the same `sum8` tree. The q/k l2-norms and the gated-norm sums
   use `block_sum<4>`'s lane mapping.
   - Bitwise equal to `gdn_rec_k` for M = 1..8, 16, 64, in place and out of place (`kernel_tests`).
   - 74.4 → 34.5 µs at M = 8 and 21.5 → 16.6 µs at M = 1, so it is the default for every M.
2. **`hc_up_mix_v_k`.** For verify rows (2 ≤ M ≤ 8), every row of the tile is in flight at once instead of
   load → FMA → reduce → epilogue per row. The FMA chains (`fma8_bf16` + `sum4`), the per-value `wave_sum` order and the
   epilogue expression are unchanged.
   - Bitwise equal to the Phase-4 kernel and to M single-row calls.
   - 36.7 → 27.6 µs at M = 8 (×80 calls per forward).
3. **The hot KV tier is clamped to what the context can hold.** `--max-ctx 4096` needs 80 MiB, not the default 768 MiB.
   The freed VRAM becomes expert slots (5,347 → 5,754 slots, about 10 % fewer misses). This is placement only.
4. **Draft-head vocabulary (`--draft-vocab`, default 100000).**
   - The DFlash2 draft head and every chained MTP draft ran the full 248,320 × 2048 BF16 `lm_head` (970 MiB, 3.3 ms).
     They now run its first 100,000 rows: exact BF16 rows, no requantisation, 40 % of the bytes.
   - Drafts never decide tokens, so output is unchanged (the spec gates run with this default). Only acceptance can
     change: a target token ≥ 100000 cannot be drafted.
   - In English prose/code/chat, 95–99 % of the tokens are < 100000 (measured on the bench outputs).
   - A guard switches back to the full head for the rest of the request after 4 of the last 64 emitted tokens fell
     outside (other scripts/languages): `--draft-vocab-guard`.
   - The candidate selector is used as the reference intends. `dflash2_ref.py` takes the full-vocab `lm_head` top-16
     and walks the predecessor/successor codebooks. Its `fast_head` is a BF16 approximation of the same full pass,
     not a smaller head. So the selector never avoided the full-vocab GEMV; the vocabulary restriction is new and
     draft-only.

### 2.3 Prefix bank (`src/prefix_bank.*`, `--prefix-bank DIR`, default off)

- **Design source.** Inherited from inkling phase 6 (6B gate 2): a tree of checkpoints, sharing by provenance, LRU over
  whole entries. It is re-implemented for this engine and stored on NVMe, uncompressed, in native dtypes.
- **A node is the complete engine state at a committed position `pos`:**
  - the token history (it is the PLE n-gram context; stored as the edge tokens `[parent_pos, pos)` in `ID.tok`);
  - the GDN FP32 recurrent states, the GDN conv states and the PLE conv state (63.1 MiB);
  - per QSA layer, the **delta** since the parent node: the committed KV units (BF16, 8 KiB per 4-token block) and the
    indexer block keys (BF16) of blocks `[parent_pos/4, pos/4)`;
  - the partial block at `pos` (frontier unit plus the raw indexer keys of its `pos % 4` tokens);
  - optionally the model drafter's own context (DFlash2 BF16 K/V ring, 10 MiB; MTP cells + pending cell).
- **Restore.** `lookup` walks the tree for the longest stored prefix (limit `len − 1`, so at least one token is
  prefilled). `restore` then:
  - checks every header on the path (magic, version, geometry fingerprint, positions) and the FNV-1a-64 hash of the
    full path tokens;
  - imports each node's KV delta in 2048-block chunks straight into the tiers (warm pinned RAM; the newest blocks also
    into hot VRAM; contiguous mode supported), checking each section hash;
  - imports the states, the partial block and, if the name and size match, the drafter state;
  - sets the history.
  A restored 256K prefix never has to fit in VRAM.
- **Save.** Checkpoints are taken during the prefill:
  - at `--prefix-save` positions (default `end`), every `--prefix-interval N` tokens, and automatically at the branch
    point where a new prompt leaves a stored path;
  - the prefill chunks are split there, so the 4-token block boundary and the chunk size never matter (chunked
    prefill == token-by-token);
  - files are written to `*.tmp` and renamed, with `fdatasync` + `POSIX_FADV_DONTNEED` every 256 MiB so the page
    cache does not eat MemAvailable; `index.txt` is rewritten atomically;
  - a node is skipped when fewer than `--prefix-min-tokens` (256) tokens were added since its parent, or when free
    disk after the save would fall below `--prefix-disk-reserve-gib` (16).
- **Cap.** `--prefix-bank-cap-gib` (64) deletes **whole** least-recently-used leaf nodes only: never part of a node,
  never a node with children, never the current path.
- **Corruption.** A chain with a bad header, geometry or path hash is not restored (cold prefill instead). A section
  hash mismatch found during the import stops the run with an error, so a corrupted node can never yield a silently
  wrong state. The gate checks this.
- **On disk:**
  - `index.txt`: `QPBANK-INDEX 1`, `seq N`, then `node ID PARENT POS PARENT_POS BYTES LRU DRAFTER`;
  - `ID.tok`;
  - `ID.qpb`: a 4 KiB header followed by the sections KV delta (per layer: units, keys) | states | tail | drafter;
  - a `.lock` flock.

### 2.4 CPU vision sidecar (`scripts/vision_sidecar.py`, `quasar --mm FILE`)

1. **Sidecar (Python, CPU, 0 VRAM, run strictly before the engine).** RSS is capped at 6 GiB by `ref/memguard.py`;
   the peak was 3.56 GiB with `--validate`.
   - The checkpoint's image-processor settings (`Qwen2VLImageProcessorFast`, patch 16, temporal 2, merge 2,
     mean/std 0.5) turn the image into patches. The pixel budget is capped (`--max-pixels`, default 448²).
   - The compat chat template renders `<|vision_start|><|image_pad|><|vision_end|>`. The single pad is expanded to
     N = T·H·W/4 pads in token space, as `processing_qwen4.Qwen4VLProcessor.__call__` does.
   - The vision tower `model.visual.*` (27 ViT blocks + patch merger) uses exact BF16 checkpoint weights upcast to FP32
     (exact). All arithmetic is FP32. It is written independently of transformers; transformers is used only for
     preprocessing and two index helpers (the bilinear position-table taps and the 2-D rotary position ids).
   - Multimodal RoPE positions follow `Qwen4ExpModel.get_rope_index`.
   - Output: `prompt.ids` and `mm.bin`, containing the map token → embedding row, (t, h, w) per prompt token, the decode
     delta, and the FP32 rows.
2. **Engine.** `set_multimodal` uploads the map, rows and position table once, before the prompt; no per-token
   transfer.
   - `inject_rows_k` replaces the token embedding of the mapped positions in all 4 hyper-connection streams. This is
     the reference's `masked_scatter`; the PLE still sees the placeholder ids, as in the reference.
   - `rope_at_f` reads the rotary position per frequency: interleaved T/H/W, `mrope_section [11, 11, 10]`; f % 3 == 1
     → H, f % 3 == 2 and f < 30 → W, otherwise T. Positions come from the table for prompt tokens and are `index +
     delta` after it.
   - This covers q, the K written to the KV units, the indexer queries and the block keys (rotated at the position of
     the block's first token, as the reference's `group_starts`).
   - For text tokens t = h = w, so the rotation is bit-identical to the 1-D path (`kernel_tests`).
   - `--mm` refuses the model drafters (they use text positions, BLOCKERS B5.5) and the prefix bank. `--spec pld`
     works.

### 2.5 Adaptive width stability

- **The problem.** A single stalled forward set a width's cost estimate for many steps. In one MTP code run, two
  verifies at M = 3 averaged 196.8 ms (one ≈ 370 ms: a fault or burst of misses). The controller avoided k = 2 for the
  rest of the run: 62.1 tok/s instead of ≈ 74 (`logs/p5/dvocab_100000/mtp_code.log`).
- **The fix.** A verify/draft cost sample now counts at most 2× the current estimate. A width's first sample counts at
  most 3× the cheapest measured verify. PLD's cost model gets the same clamp.
- **Result.** Two repeated runs (`logs/p5/adapt1`, `logs/p5/adapt2`) agree within 2 %:

  | Mode / prompt | Run 1 | Run 2 |
  |---|---:|---:|
  | dflash2 code | 75.2 | 76.9 |
  | mtp code | 73.2 | 74.8 |
  | dflash2 prose | 56.0 | 56.5 |
  | mtp prose | 60.6 | 61.2 |

  Before the fix, mtp code ranged over 62–74.
- This is policy only: widths never change the output.

## 3. Gates (final binary `build/quasar`, md5 in `logs/p5/final_binary.md5`; logs under `logs/p5/`)

The thermal governor (`safe_run.sh`: pause at ≥ 90 °C, resume at ≤ 78 °C) never triggered in any Phase-5 run. No log
contains a `[SAFE_RUN] thermal` line.

### 3.1 Kernel tests: 73/73 PASS (`logs/p5/kernel_tests.log`)

The 67 Phase-4 tests plus 6 new ones:
- `hc_up_mix_v` == Phase-4 `hc_up_mix_pre<8>`, and == M single-row calls (M = 2..8);
- `gdn_rec_v` == Phase-4 `gdn_rec` (M = 1..8, 16, 64: outputs + FP32 state), and out of place == in place with the
  input state untouched;
- multimodal RoPE with text positions (t = h = w) == 1-D positions, and an empty table with delta 0 == 1-D (q, iq,
  K/V units, block keys).

### 3.2 Gate 1, PLD + hybrids: `run_spec_gate.sh`, **38/38 PASS** (`logs/p5/spec_gate/summary.log`)

Every run is compared with spec-off on **tokens and final state** (GDN/conv/PLE, every KV unit and indexer key,
byte for byte), generating 256 tokens with `--no-stop`:

| Case | Modes | Result |
|---|---|---|
| prose, code, the 2,600-token prompt (`long`), copy-heavy (`copy`, 1,077 tokens: rewrite `bisect.py` with type hints), T = 0 | dflash2, mtp, pld, dflash2+pld, mtp+pld | 20/20 IDENTICAL |
| `long` with paged tiny tiers (1,536 hot / 4,096 warm blocks + cold file) vs spec-off with default tiers | dflash2, pld, dflash2+pld | 3/3 IDENTICAL |
| T = 0.7, seed 4242: code, prose, copy | all 5 modes | 15/15 IDENTICAL |

### 3.3 Gate 1b, forced rejections: `run_spec_stress.sh`, **40/40 PASS** (`logs/p5/spec_stress/summary.log`)

The Phase-4 stress runs (dflash2 corrupt 0.25 / forced widths, mtp corrupt, oracle schedules) plus new PLD runs, on
code, prose, long and copy:
- `pld --pld-force --spec-debug-corrupt 0.25`;
- `dflash2+pld --pld-force` with forced widths and corrupt 0.2;
- `mtp+pld --pld-force --pld-nmin 2` with corrupt 0.2;
- `--spec pld --spec-debug-oracle` (the forced (M, kept) schedule driven through PLD cycles).

All 40 are tokens + final state IDENTICAL. Union coverage of (rows kept, M, position mod 4) is 144/144.

### 3.4 Gate 2, prefix bank: `run_prefix_gate.sh`, **PASS** (`logs/p5/prefix_gate/summary.log`)

"Restored" = a run that restores the longest stored prefix and prefills only the suffix. It is compared with a fresh
run on the logits of every prompt/generated row, the full final state and the tokens (64 generated):

| Case | Result |
|---|---|
| short prefix: 17 of a 35-token prompt (`--prefix-min-tokens 1`) | IDENTICAL |
| prefix > 2048 at each position mod 4: 2048, 2049, 2050, 2051 of 2,600 | 4/4 IDENTICAL |
| partial: saved 2100 → 2400; a prompt sharing 2,300 tokens restores 2100 and creates a branch node at 2300; a third prompt restores the 2-node chain to 2300 | 2/2 IDENTICAL |
| tiers: saved with tiny tiers (cold file) and restored with default tiers; saved with default and restored into tiny tiers; restored into `--kv-mode contiguous` | 3/3 IDENTICAL |
| spec on after restore: dflash2, mtp, mtp+pld (drafter state from the saving spec run) vs spec-off fresh | 3/3 tokens + final state IDENTICAL |
| restored drafter == fresh drafter (forced width 2, so the drafts are deterministic): dflash2, mtp | identical acceptance histograms and tokens |
| cap: 3 non-sharing 2,050-token prompts (104 MiB each) under a 0.25 GiB cap | 2 nodes remain; 1 whole LRU node deleted |
| corruption: 1 bit flipped inside the KV section | refused (`KV section hash mismatch`, rc = 1) |

Restore of a 2K prefix: 0.10–0.11 GiB in 0.06–0.10 s. For the 256K scale see §4.1.

### 3.5 Gate 3, final binary

`run_spec_gate.sh`, `run_spec_stress.sh` and the kernel tests are above. `run_p3_identity.sh` and `run_all_gates.sh`:
- **`run_p3_identity.sh` (`P3=build/quasar`): P3 IDENTITY GATE PASS, 40/40 IDENTICAL** (`logs/p3/identity/summary.log`,
  copied to `logs/p5/p3_identity/`; the previous evidence was snapshotted to `logs/p5/snap_p3_identity_before/`).
  - The Phase-5 engine against the Phase-2 binary.
  - Every prompt position plus 64 generated tokens.
  - 8 cache configurations, short + 2,600-token prompts.
  - Logits, residuals and full state compared byte for byte.
- **`run_all_gates.sh`: all 6 scripts rc=0** (`logs/p5/all_gates_run.log`, 23:10 to 00:19; logs in `logs/p2/*.out`;
  `logs/p2` was snapshotted first to `logs/p5/snap_p2_before/`):

| Script | Result |
|---|---|
| `run_kernel_tests` | kernel_tests 73/73 PASS; `select` 32/32 identical |
| `run_chunked_prefill` | CHUNKED-PREFILL GATE PASS (chunks 512/64/7 == token by token: qlog, pstate, state) |
| `run_paged` | PAGED GATE PASS: paged (tiny, default) == contiguous, 80 logit positions; tokens identical |
| `run_bench` | 3/3 repeat-gen rollback bit-exact PASS; 8K all-resident 23.32 ms/token (P4: 23.50) |
| `run_replay_parity` | replay GATE PASS on prose, code, story and long (long: min cos 0.99999996, max KLD 9.9e-7); AUDIT PASS on prose, code and story |
| `run_gen` | engine == reference, 160/160 greedy tokens on prose and on code |

  - **§8.2 item, unchanged.** The long-case replay audit still reports 3/90,690 decisions (88,960 router + 1,730
    block-set) with a relative gap ≥ 1e-3. This is the known, explained item; it is not worse.
  - **Byte comparison with the Phase-4 evidence.** Every engine artifact is byte-identical to the snapshot: replay
    `cmp_*`/`free_*`/`shadow_*` JSON, `.qdec` decision dumps, `gen/audit_*.log`, and the generated and sequence id
    files.
    - The only differing non-log files are the six reference JSONs (`gen/ref_*.json`, `replay/ref_free_*.json`).
    - In those, the only differing fields are the reference's own `prefill_s`, `total_s` and `peak_rss_gib`.

### 3.6 Gate 4, vision sidecar: **PASS** (`logs/p5/vision/`)

- **Validation** (`sidecar.log`, `shapes/validate.json`). Image `logs/p5/vision/shapes.png`, 448×448: grid 28×28 =
  784 patches → 196 image tokens.
  - Against transformers' `Qwen4ExpVisionModel` in FP32 on the same weights: per-token cosine **min 0.9999999992**
    (float64 accumulation; the first run's float32 cosine printed 0.99999976), mean 0.99999999998, global 0.99999999999,
    max |diff| 9.8e-6 (max |value| 1.22). **cos > 0.9999: PASS.** Rerun alone with no engine running: `sidecar.log`; first
    run: `sidecar_run1.log`.
  - For information, against the same module run in BF16: per-token cos min 0.952, mean 0.9985. That is the BF16
    reference's own rounding, which the FP32 sidecar avoids.
  - Tower time 1.6 s on 8 CPU threads. Weights 446.6 M params read with `os.pread` (no mmap). Peak RSS 3.58 GiB
    (limit 6).
- **End to end** (`e2e.log`). Prompt 240 tokens, rope delta −182, 300 tokens generated, spec off, 42.1 tok/s, VRAM
  14.83 GiB (the sidecar adds 0 VRAM). The description is correct and complete: green triangle top centre; red circle
  on the left; blue square on the right; the word "QUASAR" in bold black sans-serif at the bottom; white background.
- **`--spec pld` with `--mm`.** Token-identical to spec-off (`e2e_pld.log`), 51.2 tok/s.
- **Second image** (`mascot.log`, the checkpoint's `dealign_mascot.png`, 64 image tokens). The model correctly
  describes a minimalist white line-art robot with a square head, angry eyes, a smiling mouth and one antenna on a dark
  background. It also attributes the icon to "RoboForm", a hallucination of the model, not of the pipeline.

## 4. Long context

### 4.1 Gate 5a: 256K needle recall, **4/4** (`logs/p5/needle256k/summary.log`, `scripts/run_needle.sh`)

Setup:
- Prompt: a generated haystack of 261,780 tokens of varied filler prose (`scripts/needle_prompt.py`) with 4 needles,
  followed by one question each.
- Flags: `--max-ctx 262144 --spec dflash2 --kv-warm-mib 3072`; tiers hot VRAM / warm pinned RAM / cold NVMe.
- q0 runs fresh and saves the 261,780-token prefix to the bank (`--prefix-save`). q0..q3 then restore it read-only and
  prefill only the 29–32 question tokens.

| Needle | Depth | Position | Question | Answer (restored run) | Result |
|---|---:|---:|---|---|---|
| 0 | 5 % | 13,154 | access code of the Saturn archive | "The access code for the Saturn archive is **4817-QX**." | RECALLED |
| 1 | 35 % | 91,659 | lead engineer of Project Bluefin | "Marisol Okonkwo" | RECALLED |
| 2 | 65 % | 170,167 | frequency of Station Kepler | "147.525 MHz" | RECALLED |
| 3 | 95 % | 249,033 | colour of the lighthouse on Vellmar | "The lighthouse on Vellmar Island is painted **turquoise**." | RECALLED |

**Bank identity at 256K.** q0 restored vs q0 fresh: tokens IDENTICAL, logits of the last prompt row IDENTICAL, full
final state IDENTICAL (state md5 `ce681e89…`). The restore covers every QSA KV unit, every indexer key, the GDN/conv
states and the DFlash2 drafter state.

| Run | Prefill | Bank | Decode | VRAM peak | RSS | MemAvailable min | Cold writes / reads (units) |
|---|---|---|---|---:|---:|---:|---|
| q0 fresh | 261,809 tok in 903.7 s (289.7 tok/s) | save 5,346.8 MiB in 19.2 s | 39.0 tok/s (17 tok) | 15.49 GiB | 25.11 GiB | 6,091 MiB | 504,142 / 488,955 |
| q0..q3 restored | 29–32 tok in 0.42–0.44 s | restore 5.22 GiB in 4.7–17.0 s (page cache) | 19–34 tok/s (7–17 tok; short answers, so most of the time is the first verify) | 15.49 GiB | 25.1 GiB | 6,767–7,252 MiB | ~278K / ~17K |

- **Tiers.** Warm tier 393,216 blocks (3 GiB) fully used; the cold NVMe tier was exercised heavily (above).
- **Thermals.** The governor did not trigger in the passing run. It did trigger twice (pause at 90 °C, resume at
  65/67 °C) in the first, stopped attempt.
- **First attempt.** With the automatic warm cap the bank save thrashed swap and was stopped by hand (BLOCKERS B5.6).
  MemAvailable stayed ≥ 5.3 GiB, so the watchdog did not fire. The fix shrank the warm tier only; precision did not
  change.

### 4.2 Gate 5b: 1M-context smoke, **PASS** (`logs/p5/smoke1m/summary.log`, `run.log`, `scripts/run_1m.sh`)

Flags: `--max-ctx 1048576 --spec dflash2 --kv-cold-dir kv_cold --kv-warm-mib 3072 --gen 64 --no-stop`. The prompt is a
haystack with one needle at 50 % depth (position 360,002) and a question at the end.

| Metric | Value |
|---|---|
| Prompt | **719,987 tokens**, the largest that fits the ~90 min budget with margin (rate 227 tok/s; a full 1,048,576-token prompt would need ~80–95 min, so it was not attempted) |
| Prefill | **3,170 s (52.8 min)**, 227.1 tok/s |
| Decode (dflash2, 64 tokens, at ~720K context) | **30.3 tok/s**: 35 verify steps, acceptance 30.1 %, 1.80 tokens/step, verify 52 ms/step (M=1 32 ms) |
| Needle | **RECALLED**: "The access code for the Saturn archive is **4817-QX**." It then misattributes the location to the filler file `bz2.py` it was embedded in. With `--no-stop` the model keeps generating after `<\|im_end\|>`. |
| VRAM | peak sampled **15.487 GiB** (< 15.6): slots 4,967 (8.19 GiB), hot KV 98,304 blocks (768 MiB), indexer keys 640 MiB, DFlash2 781 MiB |
| Host | RSS 25.16 GiB, of which 0.10 GiB is anonymous; the rest is the pinned expert arena + PLE + warm tier. MemAvailable **min 6,312 MiB** (2 s sampler), start 26.7 GiB. The watchdog (2 GiB) never fired. |
| Tiers | warm 393,216 blocks (3 GiB) fully used. **Cold NVMe tier: 1,797,119 unit writes (13.7 GiB), 33,471,465 cold→warm fetches** (io_uring, sparse 20 GiB file, unlinked at exit). 465 M warm-direct reads by the attention kernels. |
| Thermal | max 54 °C at start; the governor never paused |
| Swap | 15 of 235 vmstat samples > 20 MB/s swap traffic (`logs/p5/smoke1m_vmstat.log`) |

The KV stays BF16 and the indexer keys BF16 at 720K: no eviction and no quantisation; only the warm tier was shrunk.
`kv_cold/` is empty afterwards.

## 5. Gate 6: speed (`LONG=1 scripts/run_spec_bench.sh`, `logs/p5/bench/summary.log`, final binary)

Setup:
- 256 generated tokens, `--no-stop`, T = 0, adaptive widths, default flags (`--draft-vocab 100000`, guard 4).
- Every spec run is **token-identical to spec-off** (`tokens==off` on all 30 rows).
- 64K row: the Phase-4 63,039-token chat. The first 58,943 tokens are restored from the prefix bank (1.22 GiB in
  0.70–0.82 s), then a 4,096-token suffix is prefilled.

Decode tok/s:

| Prompt | off | dflash2 | mtp | pld | dflash2+pld | mtp+pld | best vs P4 best |
|---|---:|---:|---:|---:|---:|---:|---|
| prose (chat) | 42.5 | 56.1 | **60.5** | 44.2 | 54.0 | 59.8 | 56.0 → 60.5 (+8 %) |
| code | 41.8 | 73.4 | 73.0 | 45.4 | **75.5** | 72.1 | 70.3 → 75.5 (+7 %) |
| cyber | 42.1 | 64.3 | 61.7 | 50.9 | 66.9 | **67.7** | 59.6 → 67.7 (+14 %) |
| copy (rewrite a file) | 41.9 | 84.3 | 76.9 | 89.4 | **117.7** | 100.2 | n/a (new) |
| 64K chat (banked prefix) | 37.6 | 44.7 | 53.3 | 40.1 | 44.6 | **55.1** | 53.1 → 55.1 (+4 %) |

Acceptance (accepted / drafted, %), emitted tokens per verify step, and verify ms per step:

| Prompt | dflash2 | mtp | pld | dflash2+pld | mtp+pld |
|---|---|---|---|---|---|
| prose | 32.4 %, 2.07, 30.6 | 58.0 %, 2.26, 29.2 | 27.3 % (11 PLD cycles, 238 plain), 1.02 | 29.1 %, 1.99 (PLD 6 cycles) | 49.0 %, 2.24 (PLD 1) |
| code | 40.9 %, 3.07, 36.6 | 71.4 %, 2.60, 30.4 | 28.1 % (27 cycles), 1.08 | 46.3 %, 2.97 (PLD 5) | 64.1 %, 2.71 (PLD 3) |
| cyber | 44.4 %, 2.28, 30.3 | 63.6 %, 2.32, 32.6 | 58.1 % (21 cycles), 1.20 | 45.3 %, 2.32 (PLD 11) | 56.2 %, 2.32 (PLD 7) |
| copy | 60.7 %, 3.59, 36.3 | 74.2 %, 3.00, 32.7 | 77.1 % (44 cycles), 2.63 | 72.3 %, **5.00** (PLD 26 of 51 cycles) | 67.7 %, 4.25 (PLD 36 of 60) |
| 64K | 27.3 %, 1.81, 33.9 | 46.2 %, 2.09, 33.5 | 15.6 % (16 cycles), 1.03 | 26.2 %, 1.76 (PLD 18) | 48.4 %, 2.16 (PLD 3) |

Full accepted-drafts and width histograms, PLD class acceptance and cycle splits are in the summary. Spec-off and
single-row verify cost 23–25 ms per token; a verify of M ≤ 8 rows costs 29–39 ms.

Against the goal (≥ 60 tok/s everywhere, aim 80–140):
- **Met with the best mode:** prose (60.5, mtp), code (75.5), cyber (67.7) and copy (117.7, inside the aim).
- **Not met:** the 64K chat (55.1).
- Spec-off itself stays ~42 tok/s: speculation is the only lever that does not change the computation, and the
  per-token floor is the expert bandwidth (B5.4).
- The 1M decode (30.3 tok/s, §4.2) and 256K decode (39 tok/s) are below the goal as well.

Speed work kept, all bit-identical and covered by the gates:
1. Multi-row verify kernels `hc_up_mix_v` (M = 8: 36.7 → 27.6 µs) and `gdn_rec_v` (M = 8: 74.4 → 34.5 µs, M = 1:
   21.5 → 16.6 µs) (`kernel_bench verify`).
2. The hot KV tier is clamped to the context, so short contexts gain 407 expert slots (5,347 → 5,754 at 4K context).
3. Drafter head restricted to the first 100,000 vocabulary ids (`--draft-vocab`), with an automatic fallback to full
   vocabulary after 4 out-of-range tokens in 64.
   - This saves ~1.9 ms per draft step. Single A/B runs showed dflash2 prose 55.1 → 58.3 and mtp prose 60.3 → 67.3,
     but the final bench gives mtp prose 60.5, so run-to-run noise is ±3–5 tok/s and the real gain is a few percent.
   - It cannot change outputs: the verify decides every token.
4. Robust adaptive-width timing: clamped samples, so one slow verify cannot lock the width.
5. PLD and the hybrids.

Rejected attempts are B5.1–B5.4.

## 6. Disk and cleanup

Removed after use:
- every prefix bank: `prefix_bank/needle256k` (5.3 GB), `prefix_bank/bench64k` (1.3 GB), the gate/dev banks under
  `logs/p5/*/bank`;
- the cold KV files (`kv_cold/` is empty; the engine also unlinks them);
- the multi-hundred-MB state/logit dumps of the dev smoke runs;
- the partial bank file of the stopped 256K attempt.

What remains:
- `logs/p5/` (119 MB: logs, the 63K/262K/720K needle prompt id files, and the `snap_p2_before` /
  `snap_p3_identity_before` evidence snapshots, 81 MB);
- `build/` (with `build/quasar_p4`, the Phase-4 binary used for A/B runs, and `build/p2`);
- `build_dev/` (5.5 MB, git-ignored).

Free disk at the end: 283 GB.

## 7. CLI flags and reproduction

New flags (all in `quasar --help`):

| Flag | Meaning |
|---|---|
| `--spec pld\|dflash2+pld\|mtp+pld` | prompt-lookup decoding alone or with a model drafter (lossless) |
| `--pld-nmin N` / `--pld-nmax N` | n-gram sizes of the lookup index (3 / 5) |
| `--pld-margin F` | PLD cycle must beat the alternative's measured rate by this fraction (0.05) |
| `--pld-force` | stress: every match drafts at full width |
| `--draft-vocab N` | model drafter head over token ids [0, N) (100000; 0 = full vocabulary) |
| `--draft-vocab-guard N` | back to the full head after N of the last 64 tokens fell outside (4; 0 = never) |
| `--prefix-bank DIR` | enable the prefix bank (off by default; `prefix_bank/` is git-ignored) |
| `--prefix-bank-cap-gib X` | total size cap, LRU deletion of whole leaf nodes (64) |
| `--prefix-min-tokens N` | smallest delta worth a checkpoint (256) |
| `--prefix-save end\|P1,P2,..,end` | checkpoint positions (end) |
| `--prefix-interval N` | also checkpoint every N tokens (0 = off) |
| `--prefix-readonly` | restore only, never save |
| `--prefix-save-final` | also checkpoint after generation (no drafter state) |
| `--prefix-no-verify` | skip the section hashes on restore |
| `--prefix-disk-reserve-gib X` | free disk that must remain after a save (16) |
| `--mm FILE` | vision sidecar output (`mm.bin`): embedding injection + multimodal RoPE |

```bash
scripts/build.sh                                         # -> build/quasar, build/kernel_tests, build/kernel_bench
SAFE_TIMEOUT=900 scripts/safe_run.sh build/kernel_tests > logs/p5/kernel_tests.log
scripts/run_spec_gate.sh                                 # PLD + hybrids gate -> logs/p5/spec_gate/summary.log
scripts/run_spec_stress.sh                               # forced rejections -> logs/p5/spec_stress/summary.log
scripts/run_prefix_gate.sh                               # prefix bank gate -> logs/p5/prefix_gate/summary.log
P3=build/quasar scripts/run_p3_identity.sh               # Phase-3 identity -> logs/p3/identity/summary.log
scripts/run_all_gates.sh                                 # Phase-2 gates -> logs/p2/*.out
LONG=1 scripts/run_spec_bench.sh                         # speed table -> logs/p5/bench/summary.log
scripts/safe_run.sh build/kernel_bench 50 verify         # Phase-4 vs Phase-5 verify kernels
scripts/safe_run.sh build/kernel_bench 50 graph          # hipGraph experiment (BLOCKERS B5.1)
# 256K needle recall (prefix banked) and 1M smoke
python3 scripts/needle_prompt.py 261950 logs/p5/needle256k && EXTRA="--kv-warm-mib 3072" scripts/run_needle.sh
scripts/run_1m.sh                                        # N=720000, warm tier 3 GiB (as run here)
# vision (sidecar first, never concurrently with the engine)
python3 scripts/vision_sidecar.py IMAGE "Describe this image." OUT [--validate]
scripts/safe_run.sh build/quasar --tokens OUT/prompt.ids --mm OUT/mm.bin --gen 300 [--spec pld]
# a banked conversation: the second request with the same prefix prefills only its new suffix
scripts/safe_run.sh build/quasar --tokens req.ids --gen 256 --spec dflash2 --prefix-bank prefix_bank/
```

## 8. What failed, was skipped, or is weak

1. **Speed goal not met everywhere.**
   - ≥ 60 tok/s holds for prose (60.5, barely), code, cyber and copy with the best mode.
   - It does not hold for the 64K chat (55.1), 256K (39) or 1M (30.3).
   - The aim of 80–140 is reached only on copy-heavy output (117.7).
   - Spec-off is unchanged at ~42 tok/s; the expert-bandwidth floor is B5.4.
2. **hipGraph**: 1 attempt, ≤ 0.5 % measured ceiling; not integrated (B5.1).
3. **1M smoke used a 719,987-token prompt**, not a full 1,048,576 tokens. The context limit was `--max-ctx 1048576`
   (all buffers sized for 1M), but a full-length prompt would have needed ~80–95 min of prefill at the measured
   227 tok/s, so the prompt was sized for the ~90 min budget.
4. **The 1M needle answer** recalled the code correctly, then misattributed where it was embedded. Only one 1M needle
   was asked, as specified.
5. **The first 256K attempt was stopped by hand.** With the automatic warm-tier cap and DFlash2, the bank save
   thrashed swap (B5.6). It passed with `--kv-warm-mib 3072`. Automatic warm sizing does not yet account for the page
   cache.
6. **The thermal governor triggered** only in that first, stopped 256K attempt (2 pauses at 90 °C). It did not trigger
   in any passing run.
7. **Swap traffic during long runs.** MemAvailable stayed ≥ 6.0 GiB in every passing long run, but vmstat still shows
   swap in/out bursts (about 6 % of samples above 20 MB/s). These are other processes' pages being pushed out by the
   ~22 GiB pinned expert arena + warm tier.
8. **`--mm` (vision) supports spec off and PLD only.** The model drafters and the prefix bank are refused (B5.5). The
   sidecar's BF16-reference comparison (cos min 0.952) is informational; the required FP32 comparison passes.
9. **Prefix-bank restore speed depends on the page cache.** 256K restores took 4.7–17.0 s for 5.22 GiB.
10. **Draft-vocab speed gains are within run-to-run noise on some prompts.** The feature is kept because it is
    lossless and never slower in the measurements.
11. **`run_all_gates.sh` §8.2 item:** see §3.5.

## 9. `BLOCKERS.md` items (new file)

| Item | Status |
|---|---|
| B5.1 hipGraph | 1 attempt. Measured ceiling ≤ 0.12 ms/token (≈ 0.5 %) because the per-layer router sync stays. Left off. |
| B5.2 router prefetch on every forward | Fewer misses but slower. Default kept. |
| B5.3 LFU for verify | No gain. LRU kept. |
| B5.4 verify rows are bound by expert bandwidth | Structural limit. The non-bandwidth parts are optimised. |
| B5.5 model drafters and `--mm` | Not supported by design. PLD works. |
| B5.6 256K run with the automatic warm-tier cap + DFlash2 | The 5.2 GiB bank save stalled under swap thrash. Worked around with `--kv-warm-mib 3072` (passed 4/4). Automatic sizing still to fix. |

## 10. Proposed corrections to `ARCHITECTURE_LOCK.md` (not applied)

1. **§1.9 Vision.** Record the measured pipeline:
   - FP32 CPU tower from the exact BF16 weights; per-token cos ≥ 0.999999999 against transformers' FP32 module;
   - the FP32 rows are injected in all 4 HC streams;
   - interleaved multimodal RoPE: `mrope_section [11, 11, 10]`; f % 3 == 1 → H; f % 3 == 2 and f < 30 → W; else T;
     positions from `get_rope_index`; `index + delta` after the prompt;
   - block keys are rotated at the position of the block's first token.
   - The sidecar never runs concurrently with the engine (peak RSS 3.6 GiB).
2. **New section, prefix bank.** A node is the complete state at a committed position: history, GDN/conv/PLE states,
   committed KV units + indexer keys as a delta over the parent, the partial block (frontier unit + raw keys), and the
   optional drafter state.
   - Native dtypes, uncompressed, hashed.
   - Restore goes straight into the tiers (never needs VRAM for the prefix).
   - Whole-node LRU deletion only.
   - Gate: `run_prefix_gate.sh`.
3. **§10.** Speculation now also covers PLD and the hybrids (`--spec pld|dflash2+pld|mtp+pld`). Same verify/accept
   contract, same gates.
4. **§10 item 3 (measured speeds).** Replace with the Phase-5 table (section 5 of this report). The draft head default
   is `--draft-vocab 100000` (draft-only, guarded).
5. **§4.1 VRAM.** The hot KV tier is now `min(hot_units, 10 · max_ctx / 4)`: short contexts give the difference to the
   expert slots.
6. **§9.7.** hipGraph is measured, not used (BLOCKERS B5.1). The HIP runtime reported leaked signals after graph
   replay, so graphs should stay off the long-run path.
7. **§8 host-memory guardrails.** At ≥ 256K context with a model drafter, the warm tier should be ≤ 3 GiB. Long runs at
   256K/720K with 3 GiB kept MemAvailable ≥ 6.0 GiB; the automatic cap stalled a 5.2 GiB bank save (B5.6). Until the
   automatic sizing accounts for the page cache, record this as the operating rule. Precision is never the knob.
