#!/usr/bin/env bash
# Phase 6: spec == spec-off under more sampler settings than run_spec_gate.sh's T=0 / T=0.7 (top_k 20, top_p 0.95):
# the model-card default T=1.0, pure temperature (top_k 0, top_p 1), a tight nucleus, a hot sampler. Prose and code
# prompts, 256 tokens --no-stop; every model drafter + hybrid vs spec off: tokens AND final state.
# Summary: logs/p6/final/sampler_gate/summary.log
set -uo pipefail
cd "$(dirname "$0")/.."
D="${D:-logs/p6/final/sampler_gate}"; mkdir -p "$D"
SUM="$D/summary.log"; : > "$SUM"
BIN="${BIN:-build/quasar}"
GEN="${GEN:-256}"
cp logs/parity/prose.prompt.ids "$D/prose.ids"
cp logs/parity/code.prompt.ids "$D/code.ids"
ok=1; n_ok=0; n=0
declare -A S
S[t10]="--temperature 1.0 --top-k 20 --top-p 0.95 --seed 11"
S[pure]="--temperature 1.0 --top-k 0 --top-p 1.0 --seed 12"
S[tight]="--temperature 0.6 --top-k 5 --top-p 0.5 --seed 13"
S[hot]="--temperature 1.5 --top-k 100 --top-p 0.99 --seed 14"
run() {  # name prompt extra...
  local nm=$1 p=$2; shift 2
  SAFE_TIMEOUT=1800 scripts/safe_run.sh "$BIN" --tokens "$D/$p.ids" --gen "$GEN" --no-stop --max-ctx 4096 \
    --out-tokens "$D/$nm.tok" --dump-state "$D/$nm.state" "$@" > "$D/$nm.log" 2>&1
  local rc=$?
  md5sum < "$D/$nm.state" | cut -c1-32 > "$D/$nm.state.md5"; rm -f "$D/$nm.state"
  [ $rc = 0 ] || ok=0
}
for p in prose code; do
  for s in t10 pure tight hot; do
    # shellcheck disable=SC2086
    run "off_${p}_$s" "$p" --spec off ${S[$s]}
    for m in dflash2+pld mtp+pld mtp; do
      nm="${m/+/_}_${p}_$s"
      # shellcheck disable=SC2086
      run "$nm" "$p" --spec "$m" ${S[$s]}
      t=DIFFERENT; st=DIFFERENT
      cmp -s "$D/off_${p}_$s.tok" "$D/$nm.tok" && t=IDENTICAL
      cmp -s "$D/off_${p}_$s.state.md5" "$D/$nm.state.md5" && st=IDENTICAL
      n=$((n + 1)); [ $t = IDENTICAL ] && [ $st = IDENTICAL ] && n_ok=$((n_ok + 1)) || ok=0
      echo "$nm vs off [$p, ${S[$s]}]: tokens $t, final state $st ($(grep -o 'decode_tps=[0-9.]*' "$D/$nm.log"), off $(grep -o 'decode_tps=[0-9.]*' "$D/off_${p}_$s.log"))" | tee -a "$SUM"
    done
  done
done
echo "SAMPLER GATE $([ $ok = 1 ] && echo PASS || echo FAIL): $n_ok/$n tokens + final state IDENTICAL" | tee -a "$SUM"
