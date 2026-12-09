#!/usr/bin/env bash
# Phase-1 parity gate: CPU reference vs GPU engine.
#   For each prompt: reference greedy generation (+ dump of every position), engine teacher-forced over the
#   same token sequence (+ dump), engine greedy generation; then ref/compare.py and ref/greedy_cmp.py.
#   Optional (INFO=1, default): single-layer checks and the pure-BF16-activation reference (informational).
# Output: logs/parity/*.log, summary in logs/parity/summary.log
set -uo pipefail
cd "$(dirname "$0")/.."
D=logs/parity
mkdir -p "$D"
GEN="${GEN:-40}"
INFO="${INFO:-1}"
MAXCTX="${MAXCTX:-1024}"
REF_CHUNK="${REF_CHUNK:-64}"   # reference prefill chunk (1 = token-by-token like the engine)
SUM="$D/summary.log"
: > "$SUM"

declare -A PROMPT
PROMPT[prose]="Explain in a few sentences why the sky is blue."
PROMPT[code]="Write a Python function that checks whether a number is prime."
PROMPT[story]="Write the opening paragraph of a short story about a lighthouse keeper who finds a message in a bottle."
NAMES="${NAMES:-prose code story}"

for N in $NAMES; do
  echo "=== $N" | tee -a "$SUM"
  python3 scripts/tok.py chat "${PROMPT[$N]}" --effort off --out "$D/$N.prompt.ids" >> "$SUM"
  python3 ref/run_ref.py --tokens "$D/$N.prompt.ids" --chunk "$REF_CHUNK" --gen "$GEN" --dump "$D/ref_$N.qdmp" \
    --out-tokens "$D/$N.seq.ids" --json-out "$D/ref_$N.json" > "$D/ref_$N.log" 2>&1
  grep -E "generated text|total" "$D/ref_$N.log" | tee -a "$SUM"
  SAFE_TIMEOUT=1200 scripts/safe_run.sh ./build/quasar --tokens "$D/$N.seq.ids" --dump-layers "$D/eng_$N.qdmp" \
    --max-ctx "$MAXCTX" > "$D/eng_tf_$N.log" 2>&1
  grep -E "VRAM device used at end|finite|RSS" "$D/eng_tf_$N.log" | tee -a "$SUM"
  SAFE_TIMEOUT=1200 scripts/safe_run.sh ./build/quasar --tokens "$D/$N.prompt.ids" --gen "$GEN" \
    --max-ctx "$MAXCTX" --out-tokens "$D/eng_$N.seq.ids" > "$D/eng_gen_$N.log" 2>&1
  grep -E "prompt .* tok in|finite" "$D/eng_gen_$N.log" | tee -a "$SUM"
  python3 ref/compare.py "$D/ref_$N.qdmp" "$D/eng_$N.qdmp" --json "$D/cmp_$N.json" --label "$N" \
    > "$D/cmp_$N.log" 2>&1
  cat "$D/cmp_$N.log" >> "$SUM"
  grep -E "GATE|min cos|top-1" "$D/cmp_$N.log"
  python3 ref/greedy_cmp.py "$D/ref_$N.json" "$D/eng_gen_$N.log" --label "$N" | tee -a "$SUM"
  python3 scripts/tok.py decode "$D/eng_$N.seq.ids" > "$D/eng_$N.text.txt" 2>/dev/null
  if [ "$INFO" = "1" ]; then
    for L in 0 1 3 20 39; do
      python3 ref/run_ref.py --single-layer $L --from-dump "$D/eng_$N.qdmp" --json-out "$D/single_${N}_L$L.json" \
        2>&1 | grep "single-layer" | sed "s/^/[$N] /" | tee -a "$SUM"
    done
    python3 ref/run_ref.py --tokens "$D/$N.seq.ids" --act-bf16 --dump "$D/refbf16_$N.qdmp" \
      > "$D/refbf16_$N.log" 2>&1
    python3 ref/compare.py "$D/ref_$N.qdmp" "$D/refbf16_$N.qdmp" --label "INFO bf16-act vs fp32 ref $N" \
      2>&1 | grep -E "top-1 agreement|min cos" | tee -a "$SUM"
    rm -f "$D/refbf16_$N.qdmp"
  fi
done
echo "=== done" | tee -a "$SUM"
