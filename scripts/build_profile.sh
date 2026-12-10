#!/usr/bin/env bash
# build_profile.sh OUT [GEN] : build (or extend) a hot-expert profile (QXPROF01: use counts of every
# (layer, expert)) by running the engine over a few prompts — chat prose, code, a story, and a long plain-text
# chunk. Counts accumulate across runs (the engine loads OUT if it exists and saves it on clean exit).
# Use: quasar --expert-profile OUT  (preloads the hottest experts in profile order at start).
# Logs: logs/p3/profile/*.log
set -uo pipefail
cd "$(dirname "$0")/.."
OUT="${1:?usage: build_profile.sh OUT [GEN]}"; GEN="${2:-96}"
D=logs/p3/profile; mkdir -p "$D" "$(dirname "$OUT")"
declare -A P
P[essay]="Write a short essay on the history of the printing press and its effect on science."
P[pycode]="Write a Python script that parses a CSV file of transactions and prints monthly totals per category."
P[story]="Tell a short story about a cartographer who discovers an island that is not on any map."
P[cpp]="Explain the difference between std::vector and std::list in C++, with a code example."
for N in essay pycode story cpp; do
  python3 scripts/tok.py chat "${P[$N]}" --effort off --out "$D/$N.ids" > /dev/null
  SAFE_TIMEOUT=900 scripts/safe_run.sh "${QUASAR_BIN:-./build/quasar}" --tokens "$D/$N.ids" --gen "$GEN" --max-ctx 4096 \
    --expert-profile "$OUT" > "$D/$N.log" 2>&1 || { echo "run $N failed (see $D/$N.log)"; exit 1; }
  grep -E "^\[stats\]" "$D/$N.log" | sed "s/^/[$N] /" | cut -c1-160
done
# plain long text (prefill-heavy routing)
scripts/long_prompt.sh 3000 "$D/long.ids"
SAFE_TIMEOUT=900 scripts/safe_run.sh "${QUASAR_BIN:-./build/quasar}" --tokens "$D/long.ids" --gen 32 --max-ctx 4096 \
  --expert-profile "$OUT" > "$D/long.log" 2>&1 || { echo "run long failed"; exit 1; }
echo "profile written: $OUT ($(stat -c %s "$OUT") bytes)"
