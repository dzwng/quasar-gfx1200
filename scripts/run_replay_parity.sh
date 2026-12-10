#!/usr/bin/env bash
# Gates 1 + 2 (ARCHITECTURE_LOCK §7.1, §8.1): replayed-decision parity and the decision audit.
# Strictly sequential: the HIP engine and the Python reference never run at the same time (§8 item 3).
# Per case (3 Phase-1 chat prompts, and the ~2.2K-token license prompt where top-512 selection is active):
#   1. engine free-running greedy (records its decisions)                       -> eng_free_N.qdec, eng_N.seq.ids
#   2. engine teacher-forced over its own sequence, residual+logit dump, decisions -> eng_N.qdmp, eng_tf_N.qdec
#   3. reference over the same sequence REPLAYING the engine's decisions (+ shadow audit) -> ref_replay_N.qdmp
#   4. compare: cos > 0.9999 and KLD < 0.001 at every position, every layer residual cos > 0.99999
#   5. reference free-running greedy, auditing its own decisions against the engine's free-running ones;
#      greedy token agreement (ref/greedy_cmp.py)
#   6. ref/audit.py: replay-mode shadow disagreements are JUDGED (relative gap must be < 1e-3, ARCHITECTURE_LOCK
#      §8.1); free-running disagreements are reported (clean / downstream), not judged
#   7. reference FP32 self-noise: a second replay with different chunking; ref/noise.py reports where the
#      reference disagrees with itself and how far its own gaps move at the audited decision points
set -uo pipefail
cd "$(dirname "$0")/.."
D=logs/p2/replay; mkdir -p "$D"
GEN="${GEN:-40}"; LGEN="${LGEN:-24}"; DUMP_FROM="${DUMP_FROM:-2040}"
SUM="$D/summary.log"; : > "$SUM"
declare -A PROMPT
PROMPT[prose]="Explain in a few sentences why the sky is blue."
PROMPT[code]="Write a Python function that checks whether a number is prime."
PROMPT[story]="Write the opening paragraph of a short story about a lighthouse keeper who finds a message in a bottle."
NAMES="${NAMES:-prose code story long}"
for N in $NAMES; do
  echo "=== $N" | tee -a "$SUM"
  if [ "$N" = long ]; then
    M="${MODEL:-/home/zwng/Documents/Models/qwen4-35b-a3b/uncens--dealignai--nvfp4}"
    python3 scripts/tok.py encode "$(cat "$M/LICENSE.upstream")" --out "$D/license.ids" > /dev/null
    python3 -c "ids=open('$D/license.ids').read().split()[:2200]; open('$D/long.prompt.ids','w').write(' '.join(ids)+'\n')"
    G=$LGEN; DF=$DUMP_FROM; CTX=4096; NC=16
  else
    python3 scripts/tok.py chat "${PROMPT[$N]}" --effort off --out "$D/$N.prompt.ids" > /dev/null
    G=$GEN; DF=0; CTX=1024; NC=1
  fi
  SAFE_TIMEOUT=2400 scripts/safe_run.sh ./build/quasar --tokens "$D/$N.prompt.ids" --gen "$G" --max-ctx $CTX \
    --record-decisions "$D/eng_free_$N.qdec" --out-tokens "$D/eng_$N.seq.ids" > "$D/eng_gen_$N.log" 2>&1
  grep -E "prompt .* tok in|finite" "$D/eng_gen_$N.log" | tee -a "$SUM"
  SAFE_TIMEOUT=2400 scripts/safe_run.sh ./build/quasar --tokens "$D/eng_$N.seq.ids" --dump-layers "$D/eng_$N.qdmp" \
    --dump-from $DF --max-ctx $CTX --record-decisions "$D/eng_tf_$N.qdec" > "$D/eng_tf_$N.log" 2>&1
  grep -E "decisions:|finite" "$D/eng_tf_$N.log" | tee -a "$SUM"
  python3 ref/run_ref.py --tokens "$D/eng_$N.seq.ids" --chunk 64 --replay "$D/eng_tf_$N.qdec" \
    --save-scores "$D/scores64_$N.pkl" --audit-out "$D/shadow_$N.json" --dump "$D/ref_replay_$N.qdmp" --dump-from $DF > "$D/ref_replay_$N.log" 2>&1
  grep -E "audit|total|memguard" "$D/ref_replay_$N.log" | tee -a "$SUM"
  python3 ref/compare.py "$D/ref_replay_$N.qdmp" "$D/eng_$N.qdmp" --layer-gate 0.99999 --json "$D/cmp_$N.json" \
    --label "replay $N" > "$D/cmp_$N.log" 2>&1
  grep -E "GATE|min cos|max KLD|worst|layer-gate|logit-gate|min layer|positions" "$D/cmp_$N.log" | tee -a "$SUM"
  python3 ref/run_ref.py --tokens "$D/$N.prompt.ids" --chunk 64 --gen "$G" --audit-against "$D/eng_free_$N.qdec" \
    --audit-out "$D/free_$N.json" --json-out "$D/ref_free_$N.json" > "$D/ref_free_$N.log" 2>&1
  grep -E "audit|generated text|memguard" "$D/ref_free_$N.log" | tee -a "$SUM"
  python3 ref/greedy_cmp.py "$D/ref_free_$N.json" "$D/eng_gen_$N.log" --label "$N" | tee -a "$SUM"
  python3 ref/audit.py "$D/shadow_$N.json" "$D/free_$N.json" --label "$N" > "$D/audit_$N.log" 2>&1
  grep -E "mode|AUDIT|BUG|clean|first disagreement" "$D/audit_$N.log" | head -n 24 | tee -a "$SUM"
  python3 ref/run_ref.py --tokens "$D/eng_$N.seq.ids" --chunk $NC --replay "$D/eng_tf_$N.qdec" \
    --save-scores "$D/scores${NC}_$N.pkl" --audit-out "$D/shadow_c${NC}_$N.json" > "$D/ref_replay_c${NC}_$N.log" 2>&1
  python3 ref/noise.py "$D/scores64_$N.pkl" "$D/scores${NC}_$N.pkl" --audit "$D/shadow_$N.json" --label "$N noise" \
    > "$D/noise_$N.log" 2>&1
  head -n 30 "$D/noise_$N.log" | tee -a "$SUM"
  grep -h memguard "$D/ref_replay_c${NC}_$N.log" "$D/cmp_$N.log" | tee -a "$SUM"
  rm -f "$D/ref_replay_$N.qdmp" "$D/eng_$N.qdmp" "$D"/scores*_$N.pkl
done
echo "=== done" | tee -a "$SUM"
