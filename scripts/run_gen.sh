#!/usr/bin/env bash
# Gate 4: coherent greedy generation (>= 128 tokens) on a prose and a code prompt, and free-running greedy
# agreement with the CPU reference (which also audits its decisions against the engine's, as in gate 2).
set -uo pipefail
cd "$(dirname "$0")/.."
D=logs/p2/gen; mkdir -p "$D"
GEN="${GEN:-160}"
declare -A PROMPT
PROMPT[prose]="Write a short essay (about 250 words) on how the printing press changed Europe."
PROMPT[code]="Write a Python class implementing a binary search tree with insert, search, delete and in-order traversal. Include docstrings."
SUM="$D/summary.log"; : > "$SUM"
for N in ${NAMES:-prose code}; do
  echo "=== $N" | tee -a "$SUM"
  python3 scripts/tok.py chat "${PROMPT[$N]}" --effort off --out "$D/$N.prompt.ids" > /dev/null
  SAFE_TIMEOUT=1800 scripts/safe_run.sh ./build/quasar --tokens "$D/$N.prompt.ids" --gen "$GEN" --max-ctx 2048 \
    --record-decisions "$D/eng_$N.qdec" --out-tokens "$D/eng_$N.seq.ids" > "$D/eng_$N.log" 2>&1
  grep -E "prompt .* tok in|finite" "$D/eng_$N.log" | tee -a "$SUM"
  python3 - "$D/eng_$N.log" "$D/$N.prompt.ids" > "$D/eng_$N.text.txt" <<'PY'
import subprocess, sys
ids = next(l for l in open(sys.argv[1]) if l.startswith("[quasar] generated ids:")).split(":")[1].split()
print(f"[{len(ids)} generated tokens]")
open(sys.argv[1] + ".gen.ids", "w").write(" ".join(ids) + "\n")
print(subprocess.run(["python3", "scripts/tok.py", "decode", sys.argv[1] + ".gen.ids"], capture_output=True,
                     text=True).stdout)
PY
  head -c 600 "$D/eng_$N.text.txt" | tee -a "$SUM"; echo | tee -a "$SUM"
  python3 ref/run_ref.py --tokens "$D/$N.prompt.ids" --chunk 64 --gen "$GEN" --audit-against "$D/eng_$N.qdec" \
    --audit-out "$D/free_$N.json" --json-out "$D/ref_$N.json" > "$D/ref_$N.log" 2>&1
  grep -E "audit|memguard" "$D/ref_$N.log" | tee -a "$SUM"
  python3 ref/greedy_cmp.py "$D/ref_$N.json" "$D/eng_$N.log" --label "$N" | tee -a "$SUM"
  python3 ref/audit.py "$D/free_$N.json" --label "$N" > "$D/audit_$N.log" 2>&1
  grep -E "mode|clean|downstream|first disagreement" "$D/audit_$N.log" | head -n 12 | tee -a "$SUM"
done
