#!/usr/bin/env bash
# Phase-3 measured comparison of the expert-cache knobs (information; every variant is bit-identical, see
# run_p3_identity.sh). Workload: the ~4K real-text prompt (512-row prefill chunks) + 128 greedy tokens, and
# the short chat prompt + 128 tokens (decode-dominated). Variants:
#   policy {lru, lfu} x profile {none, profiles/bench.qprof} at the auto slot count,
#   the same at 1,500 slots (memory-constrained, e.g. with MTP resident),
#   prefetch {router, none} at auto (LRU, profile), miss group {1, 4, 16}.
# Output: logs/p3/policy/*.log, summary logs/p3/policy/summary.log
set -uo pipefail
cd "$(dirname "$0")/.."
D=logs/p3/policy; mkdir -p "$D"; SUM="$D/summary.log"; : > "$SUM"
PROF=profiles/bench.qprof
[ -f "$PROF" ] || scripts/build_profile.sh "$PROF" 96 > "$D/build_profile.log" 2>&1
L=logs/p3/bench/ctx_3968.ids; [ -f "$L" ] || scripts/long_prompt.sh 3968 "$L"
S=logs/parity/prose.prompt.ids
run() {  # name prompt flags...
  local n=$1 p=$2; shift 2
  local extra=()
  if [[ " $* " == *" PROF "* ]]; then cp "$PROF" "$D/$n.qprof"; fi
  for a in "$@"; do [ "$a" = PROF ] && extra+=(--expert-profile "$D/$n.qprof" --no-profile-save) || extra+=("$a"); done
  SAFE_TIMEOUT=1200 scripts/safe_run.sh ./build/quasar --tokens "$p" --gen 128 --no-stop --max-ctx 4352 \
    "${extra[@]}" > "$D/$n.log" 2>&1
  echo "$n rc=$? $(grep '^\[stats\]' "$D/$n.log" | grep -o 'prefill_tps=[0-9.]*\|decode_tps=[0-9.]*\|slots=[0-9]*\|dec_misses_per_tok=[0-9.]*\|dec_hit_rate=[0-9.]*\|pre_misses_per_tok=[0-9.]*\|pre_hit_rate=[0-9.]*\|pcie_gib=[0-9.]*' | tr '\n' ' ')" | tee -a "$SUM"
}
for slots in auto 1500; do
  for pol in lru lfu; do
    run "long_${pol}_${slots}_cold" "$L" --cache-policy $pol --expert-slots $slots
    run "long_${pol}_${slots}_prof" "$L" --cache-policy $pol --expert-slots $slots PROF
    run "short_${pol}_${slots}_cold" "$S" --cache-policy $pol --expert-slots $slots
    run "short_${pol}_${slots}_prof" "$S" --cache-policy $pol --expert-slots $slots PROF
  done
done
for pf in none router; do
  run "long_lru_auto_prof_pf_$pf" "$L" --prefetch $pf PROF
  run "short_lru_auto_cold_pf_$pf" "$S" --prefetch $pf
  run "short_lru_1500_cold_pf_$pf" "$S" --prefetch $pf --expert-slots 1500
done
for g in 1 16; do
  run "long_lru_auto_prof_mg$g" "$L" --miss-group $g PROF
done
