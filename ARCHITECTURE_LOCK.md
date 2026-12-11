# ARCHITECTURE_LOCK — quasar-gfx1200

Standalone C++/HIP inference engine for `dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4` on AMD RX 9060 XT 16 GB (`gfx1200`).
Everything below was read from disk on 2026-12-10 (Phase 0). **Nothing here is guessed.** If code and this file disagree, stop and re-verify against the checkpoint.

## 0. Paths

| What | Path | Rule |
|---|---|---|
| This project | `/home/zwng/Documents/Code/LLM/quasar-gfx1200` | only place we write |
| Model | `/home/zwng/Documents/Models/qwen4-35b-a3b/uncens--dealignai--nvfp4` (`$MODEL`) | READ-ONLY |
| Reference engine | `/home/zwng/Documents/Code/LLM/inkling-gfx1200` (branches `main` = Phase 5C, `phase6`) | READ-ONLY, different model (Inkling-2-Mini) |
| Reference model semantics (text + vision) | `/home/zwng/miniconda3/lib/python3.14/site-packages/transformers/models/qwen4_exp/modeling_qwen4_exp.py` (+ `modular_qwen4_exp.py`) | READ-ONLY. Module/tensor names match the checkpoint 1:1 |
| DFlash2 + MTP semantics (draft only) | `/home/zwng/Documents/Code/LLM/qwen-3.8-flash-next/upstream/sycl/src/core/{dflash2,mtp}.cpp`, `include/strata/core/{dflash2,mtp}.hpp` | READ-ONLY. Sibling model (hidden 2560); same tensor names. Use for the math, take every dimension from OUR checkpoint |
| Tensor inventories | `docs/tensors_main.txt`, `docs/tensors_dflash2.txt` (regenerate: `python3 tools/st_header_summary.py <dir> out.json`) | |

Toolchain (verified): `hipcc` 7.1.52801 (clang 21.1.8), CMake, `libamdhip64.so.7`, Python 3.14 (base conda) with torch 2.15 CPU, safetensors 0.8, transformers 5.23, tokenizers 0.23.
**`liburing` is NOT installed** (`/usr/include/liburing.h` missing) and we have no sudo: use raw `io_uring` syscalls via `<linux/io_uring.h>` (small in-tree wrapper), with a `pread` thread-pool fallback behind the same interface.
`ulimit -l` = 8 MiB: `mlock` of large regions will fail; pin through `hipHostMalloc` (driver-pinned) only.

Hardware measured: GPU0 VRAM total 17,095,983,104 B (15.92 GiB), 71 MiB used idle (display on iGPU = GPU1, never touch device 1). Host RAM **MemTotal 29.9 GiB** (not 32), ~23.8 GiB available at idle. NVMe free 284 GB.

## 1. Checkpoint ground truth

124,267 tensors, 46.86 GB, 11 shards. `config.json`: `model_type qwen4_moe` / `Qwen4MoeForConditionalGeneration`.

| Group | Count | dtype | Where on disk |
|---|---:|---|---|
| Routed experts `model.language_model.layers.{L}.mlp.experts.{E}.{gate,up,down}_proj.*` | 122,880 (10,240 experts × 12) | U8 / F8_E4M3 / F32 | shards 08–11 |
| PLE `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight` | 128 | F8_E4M3 `(1250028,128)` | shards 01–05 |
| Non-expert BF16 | 1,255 (891 language + 333 `model.visual.*` + 31 `mtp.*`) | BF16 | shards 06–07 |
| PLE buffers | 3 I64 + 1 F32 | | shard 01 |

(1,255 BF16 + 3 I64 = the "1,258 non-expert tensors" of the model card.)

### 1.1 Text config (40 layers)
`hidden_size 2048`, `hc_count 4` (residual stream width 8192), `hc_lowrank 256`, `vocab 248320`, `rms_norm_eps 1e-6`, `hidden_act silu`, `output_gate_type sigmoid`.
Layer types: layers with `(i+1) % 4 == 0` (3,7,…,39) are QSA ("full_attention" in config = `indexed_attention`), the other 30 are Gated DeltaNet (`linear_attention`).
RoPE: `theta 1e7`, `partial_rotary_factor 0.25` → 64 rotary dims of head_dim 256; mrope sections [11,11,10] interleaved — for text all 3 position axes are equal.
EOS/BOS 248044; generation stops on 248046 or 248044. Default sampling: T=1.0, top_p 0.95, top_k 20.
**All RMSNorm weights are stored zero-centred: scale = (1 + weight).** Grouped RMSNorm (hc_norm, PLE norms) normalises each 2048-group separately.

### 1.2 Per-layer tensors (BF16, `model.language_model.layers.{L}.`)
- `attn_hyper_connection.*` and `mlp_hyper_connection.*` (all 40 layers): `hc_norm.weight (8192)`, `input_mix_weight_down (256,8192)`, `input_mix_weight_up (8192,256)`, `block_inject_weight (4,8192)`.
  Math (`Qwen4ExpTextGatedResidual`): `n = grouped_rms(x)`; `m = sigmoid(up(silu(down(n)/4)))`; `mixed(2048) = mean over 4 streams of m*n`; `inj(4) = 2*sigmoid(inject(n)/4)`; after the block: `x = x + block_out ⊗ inj` (x itself, not n).
  Final `model.language_model.hyper_connection_mixer.*` has no `block_inject_weight`: output = `mixed`, then `lm_head`. **There is no final norm tensor.**
- GDN `linear_attn.*` (30 layers): `in_proj_qkv (8192,2048)` = q 2048 + k 2048 + v 4096; `in_proj_z (4096,2048)`; `in_proj_a/b (32,2048)`; `A_log (32)`; `dt_bias (32)`; `conv1d (8192,1,4)` depthwise causal k=4; `norm.weight (128)` gated RMSNorm with sigmoid output gate; `out_proj (2048,4096)`. 16 key heads × 128, 32 value heads × 128.
  **Recurrent state per layer: 32 × 128 × 128 FP32 = 2.0 MiB → 60 MiB for 30 layers**, plus conv state 8192 × 3.
- QSA `self_attn.*` (10 layers): `q_proj (8192,2048)` = 16 heads × 512, viewed as `(16, 512)` and split per head into **query (first 256) and output gate (last 256)**; `q = q_norm(query)` + RoPE; attention output (16×256 = 4096) is multiplied by `sigmoid(gate)` and then `o_proj (2048,4096)`. Scaling `256^-0.5`, GQA 16 Q heads over 2 KV heads (8 per KV head). `k_proj/v_proj (512,2048)` = 2 KV heads × 256; `q_norm/k_norm (256)`. Verified in `Qwen4ExpTextAttention.forward`.
  Indexer: `indexer.index_qk_proj (640,2048)` = 4 query heads × 128 + 1 key head × 128; `q_layernorm/k_layernorm (128)`.
- MoE `mlp.*` (40 layers): router `gate.weight (256,2048)`, top-8 of 256; `shared_expert.{gate,up}_proj (512,2048)`, `down_proj (2048,512)`, `shared_expert_gate (1,2048)`.
  Math (`Qwen4ExpTextSparseMoeBlock`): router = `softmax(gate·x)` over 256 in FP32 → top-8 → renormalised to sum 1 (`norm_topk_prob` is absent from `config.json`; class default is True); expert = `down(silu(gate(x)) * up(x))`; output = `Σ w_e·expert_e(x) + sigmoid(shared_expert_gate·x) · shared_expert(x)`.
- PLE (layer index 1 only; `ple_layer_ids [2]` is one-indexed): `key_proj (8192,2048)`, `value_proj (2048,2048)`, `norm_key/norm_query/norm_conv (8192)`, `conv1d (8192,1,4)` depthwise, **dilation 3**, state length 9.
- `lm_head.weight (248320,2048)`, `embed_tokens.weight (248320,2048)`: 970 MiB each, untied.

### 1.3 QSA indexer geometry (`Qwen4ExpTextQSAIndexer`)
- Per token: `qk = index_qk_proj(h)`; query = 4 heads × 128 → `q_layernorm` → RoPE at the token position; raw key = 128.
- Blocks are 4 consecutive tokens (`indexer_compress_ratio 4`). For a query at position t (visible tokens 0..t inclusive): complete blocks = `(t+1)//4`; the trailing `(t+1)%4` tokens are ALWAYS attended.
- Block key = `mean(4 raw keys in FP32) → cast BF16 → k_layernorm → RoPE at the block's first token position`.
- Score(block) = `sum over 4 query heads of relu(q_h · key) / sqrt(128)`; select top `2048/4 = 512` blocks; attend to their 4 tokens each.
- Consequence: **context ≤ 2048 tokens is exact dense causal attention.** Selection is per query token — also during prefill.
- Stored per block per layer: one 128-dim BF16 key (256 B = 64 B/token/layer, 640 B/token over 10 layers). We store the post-`k_layernorm`, post-RoPE BF16 key (the value the reference recomputes each step) plus ≤3 raw tail keys per layer.
- Tie-break rule (ours, deterministic): higher score first, then lower block index.

### 1.4 KV geometry
K = `k_norm(k_proj(x))` + RoPE, V = `v_proj(x)`; 2 KV heads × 256 dims. Per token per layer: (512 + 512) × 2 B = 2 KiB; ×10 layers = **20 KiB/token**; a 4-token block of one layer = **8 KiB**. 1,048,576 tokens = 20 GiB.

### 1.5 Routed experts — NVFP4 exactly as stored
Per expert: `gate_proj.weight U8 (512,1024)`, `up_proj.weight U8 (512,1024)`, `down_proj.weight U8 (2048,256)` (two E2M1 nibbles per byte → logical (512,2048), (512,2048), (2048,512)); `*.weight_scale F8_E4M3` one per 16 weights along the input dim ((512,128), (512,128), (2048,32)); `*.weight_scale_2 F32 scalar`; `*.input_scale F32 scalar`.
- `w = e2m1(nibble) × e4m3(weight_scale) × weight_scale_2`. Sampled: nibble histogram symmetric (bit 3 = sign), scale bytes 94..126 (no sign bits).
- Nibble order inside a byte (low nibble = even index, as ModelOpt packs and as the inkling kernels assume) **must be proven in Phase 1** (wrong order → garbage; right order → coherent text and sane router/expert statistics).
- Size: 1.6875 MiB/expert → 17,280 MiB (16.875 GiB) for all 10,240.
- **Activation policy: W4A16.** `input_scale` (static A4 activation quantisation) is NOT applied: activations stay FP32. The model card measures W4A16 as the higher-fidelity mode (KL 0.0556 vs 0.0859 for W4A4), and quantising activations is a lossy step we refuse. `input_scale` is loaded and ignored.

### 1.6 PLE / Engram
16 hash heads (n-gram orders 2 and 3 × 8 heads), each 128 dims → 2048-dim embedding per token. Table = 160,003,584 rows × 128 B FP8-E4M3 (19.53 GiB), `value = e4m3(byte) × weight_scale` with `weight_scale = 0.00512695` (F32, shape (1,)). Row r lives in shard `r // 1250028`, row `r % 1250028`.
Hash (`Qwen4ExpTextNGramEmbedding`): `mixed = t0*m0 XOR t1*m1 [XOR t2*m2]` in wrapping int64, `id = mixed mod head_vocab_size + head_offset`, tokens before a segment start (after EOS 248044 or before position 0) are replaced by EOS. Multipliers, vocab sizes and offsets are **read from the checkpoint buffers** (`layer_multipliers`, `ngram_heads_vocab_sizes`, `ngram_heads_offsets`), never recomputed. Note torch `remainder` is non-negative.
**Per token PLE I/O = 16 reads of 128 bytes.** Trivial for `io_uring`; ids are known from token ids alone, so the reads are issued before layer 0 and are ready before layer 1.

### 1.7 Native MTP (`mtp.*`, 31 BF16 tensors, 1.63 GiB)
`pre_fc_norm_embedding (2048)`, `fc_embedding (2048,2048)`, `pre_fc_norm_hidden (8192)`, `fc_hidden (2048,2048)`, one QSA layer (`mtp.layers.0.*`, same shapes as a main QSA layer incl. indexer + both hyper-connections), **BF16 experts** `mlp.experts.gate_up_proj (256,1024,2048)` + `down_proj (256,2048,512)` (1.5 GiB), `hyper_connection_mixer`. Shares `embed_tokens` and `lm_head`.

### 1.8 DFlash2 draft (`$MODEL/dflash2/`, 81 BF16 tensors, 790 MB)
5 causal GQA layers, hidden 2048, 16 Q heads / 2 KV heads × 128, MLP 6144, RoPE theta 1e7 full rotary, sliding window 2048, block 8 (anchor + 7 proposals), mask token 248077.
Inputs: target hidden states tapped at layers **[19, 23, 27, 31, 35]** → `fc.weight (2048,10240)` → `hidden_norm`. Per layer: `attention_conv` / `mlp_conv` (`base_kernel (2,2,2048)`, `kernel_projection (512,2048)`, kernel 2, group 16), `self_attn.{q,o}_proj (2048,2048)`, `{k,v}_proj (256,2048)`, `q_norm/k_norm (128)`, `mlp.*`, two layernorms; final `norm`. `candidate_selector`: `hidden_projection (256,2048)`, `predecessor_codebook` / `successor_codebook (248320,256)`, top-k 16. No own embeddings/head: uses the target's `embed_tokens` and `lm_head`. Draft KV 5,120 B/token BF16 (window 2048 → 10 MiB).
**What exactly is tapped (which of the 4 streams / mixed) must be taken from the sibling implementation and validated by acceptance length (model card: ~3–5.8 tokens/step).** A wrong draft cannot corrupt output (verification is exact) — it only costs speed.

### 1.9 Vision (`model.visual.*`, 333 BF16 tensors, ~0.85 GiB)
27 blocks, hidden 1152, 16 heads, MLP 4304, patch 16, temporal patch 2, merge 2 → 2048. CPU sidecar only, 0 VRAM.

## 2. Hard Quality Locks (verbatim intent; non-negotiable)

1. **No lossy compression of weights.** Every BF16 tensor is used at its exact BF16 value (widening to FP32 in registers is exact). PLE stays exact FP8-E4M3 × scale. Routed experts stay the checkpoint NVFP4 bits, dequantised on the fly, FP32 accumulate. No requantisation of anything, ever (no W8/Q8/Q4 dense, lm_head, shared experts, routers, hyper-connections, MTP, DFlash2, vision).
2. **No lossy state.** QSA KV = BF16, every token kept forever (no eviction of data, no FP8/FP4/INT8 KV, no token dropping). Indexer block keys = BF16 in VRAM. GDN states = FP32. **Paged KV (VRAM↔RAM↔NVMe) must give output bit-identical to the all-in-VRAM contiguous path.**
3. **Lossless speculation.** DFlash2 and its KV in BF16; MTP BF16. At temperature 0, output with DFlash2 ON, and with MTP ON, equals speculation OFF token-for-token over ≥ 256 tokens. Rejected draft tokens must leave no trace in GDN states, KV, indexer keys, conv states, PLE n-gram context.
4. **No kernel drift.** Python/PyTorch CPU reference (single layer and full forward) on the same checkpoint: cosine > 0.9999 and KLD < 0.001 on logits; no NaN/Inf.

Corollaries:
- Activations are FP32 in the engine. All long dot products use tree/hierarchical FP32 summation (inkling Gate 2 finding: linear accumulation flips borderline routing).
- All M rows of a multi-row forward (verify M ≤ 8, prefill chunks) must be **bit-identical to processing those rows one at a time** — this is what makes speculation and chunked prefill exact. Kernels may differ between M=1 and M>1 only if proven bit-identical by a kernel test.
- Any kernel using WMMA / BF16-split / reduced precision intermediates is forbidden unless a test proves it bit-identical to the FP32 path.
- Intelligence > speed. A speed target missed is reported honestly; it is never bought with precision.

## 3. Inheritance from inkling-gfx1200

Inkling-2-Mini is a different architecture (looped layers, relative-bias attention, MXFP8 layers, DSpark RNN drafter). **Port techniques and kernel craft, not model code.**

INHERIT:
- `scripts/safe_run.sh` discipline: `HIP_VISIBLE_DEVICES=0`, GPU temp < 88 °C, hard timeout; never `sudo`, never write `/sys`, never `rocm-smi --set*`.
- NVFP4 GEMV/GEMM kernel structure from `src/kernels_gfx1200.hip` at `main` (Wave32 split-K, register-tiled FP32 FMA, small-M paths) — re-derived for OUR dequant formula (§1.5), not inkling's `amax/2688`.
- Kernel-writing rules in inkling `CLAUDE.md` (Phase 5A section): `readfirstlane` wave index, `seq_zero` sequencing, SGPR spill avoidance.
- ROCm rules: pooled allocator (`hipMalloc` rounds to 2 MiB); each extra HIP stream costs ~146 MiB VRAM (we budget exactly ONE copy stream); `hipMemGetInfo` does not see the compositor.
- Per-expert slot cache + LRU + async DMA ideas (`src/expert_cache.*`), VRAM auto-sizing (`src/vram_auto.hpp`).
- Speculation mechanics: verify rows bit-identical to batch-1, position-rewind rollback, measured-cost adaptive K (`src/adaptive_k.hpp`, `src/spec_loop.hpp`), `coupled` sampling rule.
- Host sampler rule: never full-sort the vocabulary.
- Server: `scripts/inkling_server.py` + `src/serve.{hpp,cpp}` line protocol, FIFO serialisation, disconnect handling, SSE `: keep-alive`, timeout rules, `/props`, `/slots`, llama-server timings.
- From `phase6` ONLY: `src/prefix_bank.hpp` (6B gate 2, uncompressed), `src/pld.hpp` (6B gate 3), vision sidecar `scripts/vision_worker.py` / `vision_proto.py` (6C), and their tests.

EXCLUDE (never port, never re-create):
- ALL of commit `f7f9491` (Phase 6A): Q8 draft KV, `s16g8` sliding KV, W8A16 dense/lm_head, `src/quant.hpp`.
- Phase 5A lossy modes even though they are on `main`: `--kv s32g16` / `s32g8` / fp16 / Q8_0 KV, Q4/Q8 drafter body and head.
- Phase 6B gate 1 "prefill turbo" items that change numerics (reduced-piece prefill GEMMs, WMMA far-key scores, 3×BF16-split WMMA) unless proven bit-identical here.
- Dropping cold experts, top-8→fewer truncation, early exit.

Known negative result to respect: inkling measured **no gain from HIP Graph on ROCm 7.1** (2.72 µs/node vs 2.63 µs direct). `hipGraph` here is an optional experiment with a 3-attempt cap; direct launch is the default.

## 4. Memory design

### 4.1 VRAM (15.92 GiB total; engine ceiling 15.6 GiB; flat from 4K to 1M context)
| Item | Size | Notes |
|---|---:|---|
| Dense BF16 backbone + `lm_head` | 4.32 GiB measured (GDN 1.89, HC 0.63 + mixer, QSA 0.53, router/shared 0.27, PLE proj 0.04, lm_head 0.95) | `embed_tokens` stays in host RAM |
| DFlash2 + draft KV | 0.75 GiB | BF16 |
| GDN states + snapshot | 0.06 + 0.06 GiB | FP32 |
| Indexer block keys | 640 B/token × `--max-ctx` (160 MiB @ 256K, 640 MiB @ 1M) | BF16, allocated at start for `--max-ctx` |
| Hot KV block cache (tier 1) | 0.75 GiB fixed (≈ 98K blocks of 8 KiB, shared by the 10 layers) | BF16 |
| Workspace + DMA staging + prefill scratch | ~0.65 GiB | bounded, independent of context |
| Copy stream | ~0.15 GiB | one extra HIP stream |
| Per-expert NVFP4 slot cache | everything left (≈ 8.2–8.6 GiB ≈ 4,850–5,100 experts) | auto-sized last, margin 150 MiB |
| Native MTP (only with `--spec mtp`) | 1.63 GiB | replaces DFlash2; expert cache shrinks accordingly |

### 4.2 Host RAM (29.9 GiB real)
- 16.875 GiB pinned (`hipHostMalloc`) arena with all 10,240 experts, packed in slot layout (one contiguous 1.6875 MiB record per expert, identical to the VRAM slot layout so a miss is ONE `hipMemcpyAsync`).
- 0.95 GiB `embed_tokens` (mmap or plain copy).
- Warm KV tier 2: grows on demand, cap = `min(6 GiB, MemAvailable − 2 GiB)` evaluated at start; must be DMA-able (pinned in chunks).
- The rest: OS + page cache (PLE reads are 2 KiB/token, page cache need is negligible).
If pinning 16.9 GiB fails, fall back to pinned staging buffers + pageable arena and record the cost in `BLOCKERS.md`.

### 4.3 NVMe
- PLE shards read in place from the model shards (O_DIRECT not required; 16 × 128 B per token).
- Cold KV tier 3: sparse file under `--kv-cold-dir` (default `./kv_cold/`), up to 20 GiB, fixed offset = `(layer, block) → byte offset`, engaged only when the context outgrows tier 2.
- Prefix bank: uncompressed snapshots (BF16 KV + BF16 indexer keys + FP32 GDN/conv states + PLE context) under `--prefix-dir`.

### 4.4 Three-tier KV — exactness by construction
- Unit = one layer's 4-token block = 8 KiB (K 4 KiB + V 4 KiB). Blocks are immutable once complete.
- Every completed block is written to tier 2 (tier 3 when tier 2 is full: tier 2 then becomes an LRU cache over tier 3; a block is persisted to tier 3 **before** its tier-2 copy may be dropped). Tier 1 is a pure cache. **Data is never evicted, only locations change; bytes are only ever copied.**
- The current partial block and all not-yet-committed speculative tokens live in a small VRAM frontier buffer per layer.
- Attention always runs on a gathered staging buffer `[selected blocks in ascending block order][tail tokens]`. The contiguous all-in-VRAM mode (`--kv-mode contiguous`, test only) builds the identical staging buffer from its flat array, so paged vs contiguous logits are compared **bitwise**.
- Rollback: KV/indexer are append-only with a committed length; rejecting draft tokens = truncating the frontier. Nothing speculative is ever written to tiers 1–3 or to the indexer key array.
- GDN rollback: snapshot FP32 states (+ conv states, PLE n-gram context and PLE conv state) before a verify step; after partial acceptance the state must equal sequential processing of the accepted prefix bit-for-bit (per-step state capture or exact replay — implementer's choice, proven by the selftest).

### 4.5 Chunked prefill
Chunk of C tokens (default 512): GDN layers recurrent over the chunk; QSA layers compute, **per query**, the exact top-512 selection, gather the union of blocks needed by a sub-batch into bounded scratch, and attend with per-query masks. If a sub-batch's union exceeds the scratch bound, the sub-batch is halved (down to 1 query, which always fits: 512 blocks). Peak VRAM is therefore constant. Result must be bit-identical to token-by-token decode of the same prompt.

## 5. Engine/host split
- C++/HIP binary `quasar` works on **token ids**. Tokenisation (`$MODEL/tokenizer-compat/tokenizer.json`), chat template (`tokenizer-compat/chat_template.jinja`), reasoning effort, tool-call parsing and HTTP live in the Python server (inkling pattern: persistent engine child + line protocol).
- Python reference for parity: `ref/` — lazy, layer-streaming (the dequantised model does not fit in RAM: only the routed experts actually selected are dequantised), FP32 activations on BF16-valued weights, KV and indexer keys rounded to BF16 at the cache boundary exactly as the engine stores them. It reuses/mirrors the `qwen4_exp` module math line by line.

## 6. Honest expectations
- Per decoded token the engine must read ≈ 3.4 GiB of dense BF16 + 0.95 GiB `lm_head` + 320 experts × 1.69 MiB ≈ 0.53 GiB ≈ **4.9 GiB**. At the 250–300 GB/s the inkling kernels reach on this card that is ≈ 17–20 ms → **≈ 50–58 tok/s plain decode is the physical ceiling**; ≥ 60 tok/s therefore depends on speculation (block-8 verify shares one weight pass across accepted tokens).
- Targets (≥ 60, aim 80–140 tok/s with DFlash2) are goals to measure, not facts. Report what is measured.
- "Uncensored" is a property of the checkpoint weights; the engine neither adds nor removes refusals. The final sanity check only confirms the engine reproduces the checkpoint's behaviour.

## 7. Amendments after Phase 1 (measured; these override earlier text where they differ)
- **GDN `linear_attn.norm.weight` is NOT zero-centred** (`Qwen4ExpTextRMSNormGated` uses the weight directly; checkpoint mean 0.951). All other RMSNorms are `(1 + weight)`.
- **Expert record = 1,769,728 B** (256 B header + weights + FP8 scales + three `weight_scale_2`), not exactly 1.6875 MiB. Arena = 10,240 × 1,769,728 B = 16.877 GiB.
- **Proven:** low nibble = even element; FP8 scales are E4M3FN; `norm_topk_prob = True` (wrong alternatives give perplexity 27–1500 vs 1.15–2.6; `logs/nibble/`).
- Embedding is repeated into all 4 streams; PLE is added before layer 1's attention hyper-connection, its query is the grouped norm of the full 8192 residual, output = `gv + silu(conv(norm(gv)))`; GDN conv needs 3 past inputs.
- Environment hazard: numpy 1.26.4 on Python 3.14 corrupts operands in some expressions — do comparison arithmetic in torch.

### 7.1 Parity gate — exact definition (Lock 4)
Phase 1 measured that the model has **discrete decisions with near-exact ties** (router 8th vs 9th expert probabilities differing by ~3e-8; indexer block scores likewise). Any two correct FP32 implementations — including the reference against itself with a different chunking — pick differently there, and the difference then persists in KV/GDN state. A free-running per-position gate therefore cannot distinguish a kernel bug from a tie. The gate is split so that it is *stricter* about kernels, not looser:
1. **Replayed-decision parity (the Lock 4 gate):** the engine records every discrete decision (per layer/position: the 8 routed expert ids; per QSA layer/position: the selected block set). The reference replays exactly those decisions. Under replay, logits must satisfy cosine > 0.9999 and KLD < 0.001 at **every** position, short and > 2048-token contexts alike, and every layer residual cosine > 0.99999.
2. **Decision audit:** in free-running mode every decision where engine and reference differ must be a documented near-tie (relative score gap < 1e-5 in the reference's own FP32 values). A disagreement on a non-tie is a bug.
3. Free-running numbers (cos/KLD/top-1, greedy stream agreement) are still reported, as information.
Bit-exactness claims (Locks 2 and 3) are unaffected: they compare the engine with itself and remain bitwise.

## 8. Host-RAM guardrails (added after the 04:57 OOM kill, 2026-12-10; binding for all phases)
The first Phase 2 run was killed by the kernel OOM killer: `ref/run_ref.py` reached 27.5 GiB RSS replaying a 2,224-token prompt (unbounded FP32 weight cache ~8.6 GiB + 384-expert cache ~4.6 GiB + full-sequence residual capture + full-sequence logits + quadratic `torch.cat` growth of KV).
1. **Python reference RSS < 6 GiB at all times.** Everything under `torch.inference_mode()`. One layer's weights live at a time (`safetensors.safe_open(..., framework="pt", device="cpu")` or mmap slices), `del` + `gc.collect()` after each layer. MoE: router first, then dequantise ONLY the selected top-8 experts of the active tokens (small bounded cache, ≤ 32 experts). No FP32 weight cache across layers. No full-sequence FP32 duplicates: long prompts are processed layer-by-layer over bounded chunks with residuals spilled to disk (memmap), logits/residual dumps only for the requested positions, KV preallocated (no repeated `cat`). `lm_head` applied only to dumped positions. Every reference entry point sets a hard `RLIMIT_AS`/RSS self-check (abort with a clear message above 6 GiB) and prints peak RSS at exit.
2. **Builds: `cmake --build … -j 4` at most.**
3. **Never run the Python reference and the HIP engine concurrently.** Run one, write dumps to `logs/`, exit, then run the other / the comparison.
4. Engine host memory is budgeted against **MemAvailable at start** (pinned arena 16.9 GiB + warm KV pool cap + 2 GiB reserve); refuse to start rather than overcommit.

### 8.1 Decision-audit threshold (replaces the 1e-5 in §7.1 item 2)
Measured in Phase 2 (`logs/p2/replay/summary.log`): the reference against itself with different chunking changes the relative gap at the top-8 boundary by up to 5.8e-4 (p99 2.3e-4) and flips decisions with relative gap up to 6.7e-5. 1e-5 was below the reference's own noise. Rule: in **replay mode** (reference follows the engine's decisions and shadows each one with its own), every shadow disagreement must have relative gap < 1e-3; disagreements in free-running mode downstream of an earlier flip are not judged. Any clean disagreement ≥ 1e-3 is a bug.

### 8.2 Decision audit — adjudication by provenance (Phase 2 result)
On the 2,224-token case 3 of 90,690 replayed decisions exceed the 1e-3 rule of §8.1 (max 1.73e-3). The numeric rule stays as written and is reported as FAILED for those 3. Each is additionally adjudicated, and must be explained by one of:
(a) router decision: the reference flips the same decision against itself when only its chunk size changes;
(b) block-set decision: the reference, given the engine's BF16 block-key bytes, reproduces the engine's selection exactly (`ref/keycheck.py`).
A disagreement explained by neither is a bug. Phase 2: all 3 explained (1 by (a); 2 by (b), where (b) holds for 41/41 block-set disagreements). Measured reference self-noise at 2.2K context: router gap moves up to 2.5e-3, block-score gap up to 5.6e-3.

## 9. Phase 3 amendments (measured; supersede earlier estimates where they conflict)

1. An extra HIP stream costs 2.0 MiB on this stack, not ~146 MiB.
2. Expert slot cache: 5,396 slots / 8.89 GiB up to 256K ctx, 5,017 / 8.27 GiB at `--max-ctx 1048576`, with 800 MiB
   reserved for DFlash2. Slot count is the only thing that shrinks with max-ctx; VRAM stays flat (~14.84–14.92 GiB).
3. Workspace is ~0.38 GiB, not ~0.65 GiB.
4. PLE reads are NOT always ready before layer 1 in steady decode: 0.15–0.24 ms/token host wait (rows depend on the
   token just sampled). Bytes are unaffected.
5. Warm KV tier cap = min(6 GiB, MemAvailable − arena − 2 GiB − 256 MiB), evaluated at start-up.
6. Plain decode with all experts resident is 23.6 ms/token (42.3 tok/s); with real misses ~37 tok/s at 4K–64K and
   35.6 at 256K. The §6 bandwidth model was optimistic. >= 60 tok/s can only come from speculation (Phase 4).
7. ROCm 7.1 rule: `hipMemcpyAsync` (+ events) leaks 0.3–2.6 KB of host heap per call. Bulk/expert copies go through
   the `copy_bytes` kernel. No new per-token `hipMemcpyAsync` calls may be added; remaining ones (~45/token) are to
   be removed before the server phase.
8. Thermal rule: `scripts/safe_run.sh` pauses the workload (SIGSTOP) at >= 90 C on the hottest GPU0 sensor and resumes
   at <= 78 C. Pausing is numerically inert. Long runs must go through `safe_run.sh`.

## 10. Phase 4 amendments (measured)

1. DFlash2 tap = mean of the 4 hyper-connection streams (2048 wide, no norm) after layers 19/23/27/31/35. Chosen by
   measured acceptance; the tap only affects draft quality, never output.
2. Speculation exactness contract: verify rows go through the same kernels as plain decode; GDN/conv/PLE states are
   written out of place during verify; on partial accept the kept rows are replayed, then KV/indexer rollback+commit.
   One seeded RNG draw per emitted token makes spec on == spec off at any temperature for the same `--seed`.
3. Measured (256 tok, T=0): off 41.5–42.5 tok/s; dflash2 51.0 prose / 70.3 code / 59.6 security; mtp 56.0 / 60.3 /
   58.1. 8-row verify = 45 ms vs 24.9 ms single step. The 80–140 tok/s aim is NOT met; >= 60 only on code.
4. VRAM peak with DFlash2: 15.49 GiB short, 15.57 GiB at 64K (ceiling 15.6). MTP attends a sliding 512-block window
   (draft-quality only).
5. Per-token small transfers use kernels on pinned host memory (`--host-direct`, default on); `hipMemcpyAsync` is no
   longer on the per-token path.

## 11. Phase 5 amendments (measured)

1. Drafters: `off | dflash2 | mtp | pld | dflash2+pld | mtp+pld`; all verified through the same exact path
   (spec gate 38/38, stress 40/40, tokens + final state identical to off).
2. Prefix bank: uncompressed native-dtype nodes with section hashes; restore == fresh run byte for byte; whole-node
   LRU deletion only; corrupted nodes are refused.
3. Vision: CPU sidecar (0 VRAM, RSS 3.58 GiB), embeddings spliced at placeholder positions; image prompts run with
   spec off or pld only, and without the prefix bank (BLOCKERS B5.5).
4. Long context: 256K needle recall 4/4; 719,987-token run under `--max-ctx 1048576` passed (VRAM 15.49 GiB,
   13.7 GiB in the NVMe tier). A full 1,048,576-token run is still owed (Phase 6).
5. Warm KV tier: the automatic 6 GiB size thrashes host swap at >= 256K with a drafter loaded; 3 GiB is the safe
   value until automatic sizing is fixed (BLOCKERS B5.6).
6. hipGraph: <= 0.5 % ceiling, not used (B5.1).
7. Best-mode speed: prose 60.5, code 75.5, security 67.7, copy-heavy 117.7, 64K 55.1, 256K ~39, 720K 30.3 tok/s.
   >= 60 tok/s is NOT met at 64K and beyond.

## 12. Phase 6 amendments (measured; final)

1. ROCm 7.1 rule extended: per-layer `hipEventRecord` / `hipStreamWaitEvent` also retain host heap (66.5 KiB per
   generated token). Stream completion is signalled by a one-thread kernel writing a sequence number to a pinned
   host word (`src/gpu_signal.hpp`). Residual growth ~1.4 KiB/token; long-lived servers should be restarted
   periodically.
2. Warm KV tier (automatic) = min(6 GiB, MemAvailable − arena − 2 GiB − pinned) further reduced by page-cache
   allowance (3 GiB), drafter size and 0.5 GiB extra. Paged == contiguous remains bitwise.
3. Full 1M run DONE: 1,048,441-token prompt, prefill 87.5 min (199.6 tok/s; 88–103 min depending on memory
   pressure), needles 3/3, device VRAM peak 15.567 GiB, MemAvailable minimum 5.8 GiB.
4. Server rules: exact token-prefix reuse only; over-context requests are rejected, never truncated; one request at
   a time; unsupported options (penalties, n > 1, logprobs) return 400; binds 127.0.0.1 by default.
