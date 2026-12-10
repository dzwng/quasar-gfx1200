#!/usr/bin/env bash
# Phase-3 benchmark (deliverable H): plain greedy decode tok/s, prefill tok/s and VRAM / host memory at
# ~4K, ~64K and ~256K token contexts. Paged KV with default tiers, --max-ctx sized for each context, auto
# expert slots, default policy, next-layer prefetch, hot profile (profiles/bench.qprof, built once by
# scripts/build_profile.sh, never modified by the bench). Prompts: real distinct text
# (scripts/long_prompt.sh -> long_text_prompt.py: model-dir docs + Python stdlib sources).
#   CTXS="4k 64k 256k" (default all)  GEN=128  EXTRA="flags"  OUT=dir (default logs/p3/bench)
# Timing breakdown: every prefill chunk and every 8th decode forward are timed with GPU events
# (--timing-sample 8; overhead < 1 % of decode). Device VRAM is also sampled with rocm-smi every 2 s.
# The 256K case runs > 30 min: run this script in the background and watch logs/p3/bench/ctx_256k.log.
# Output: logs/p3/bench/ctx_<c>.log, vram_<c>.log, summary in logs/p3/bench/summary.log
set -uo pipefail
cd "$(dirname "$0")/.."
D="${OUT:-logs/p3/bench}"; mkdir -p "$D"   # OUT: Phase-4 runs write elsewhere (logs/p4/...)
GEN="${GEN:-128}"
PROF=profiles/bench.qprof
[ -f "$PROF" ] || scripts/build_profile.sh "$PROF" 96 > "$D/build_profile.log" 2>&1
declare -A N X
N[4k]=3968;   X[4k]=4096
N[64k]=65280; X[64k]=65536
N[256k]=261888; X[256k]=262144
gpu_temp() { rocm-smi -d 0 --showtemp --json 2>/dev/null \
  | jq -r '[.. | objects | to_entries[] | select(.key | test("Temperature.*\\(C\\)")) | (.value | tonumber?)] | max // 0' | cut -d. -f1; }
for c in ${CTXS:-4k 64k 256k}; do
  # cool down between cases (safe_run.sh refuses to start at >= 88 C; the hottest sensor is VRAM memory)
  for _ in $(seq 60); do [ "$(gpu_temp)" -lt "${COOL_C:-75}" ] && break; sleep 10; done
  P="$D/ctx_${N[$c]}.ids"
  [ -f "$P" ] || scripts/long_prompt.sh "${N[$c]}" "$P"
  cp "$PROF" "$D/prof_$c.qprof"
  ( while true; do rocm-smi -d 0 --showmeminfo vram --json 2>/dev/null | tr -d '\n'; echo; sleep 2; done ) \
    > "$D/vram_$c.log" 2>/dev/null &
  VP=$!
  t0=$(date +%s)
  # shellcheck disable=SC2086
  SAFE_TIMEOUT=7200 scripts/safe_run.sh ./build/quasar --tokens "$P" --gen "$GEN" --no-stop --max-ctx "${X[$c]}" \
    --expert-profile "$D/prof_$c.qprof" --no-profile-save --timing-sample 8 ${EXTRA:-} > "$D/ctx_$c.log" 2>&1
  rc=$?
  kill $VP 2>/dev/null; wait $VP 2>/dev/null
  peak=$(python3 - "$D/vram_$c.log" <<'PY'
import json, sys
best = 0
for line in open(sys.argv[1]):
    try:
        js = json.loads(line)
    except Exception:
        continue
    for card in js.values():
        if isinstance(card, dict) and "VRAM Total Used Memory (B)" in card:
            best = max(best, int(card["VRAM Total Used Memory (B)"]))
print(f"{best / 2**30:.3f}")
PY
)
  echo "== $c (prompt ${N[$c]}, max-ctx ${X[$c]}) rc=$rc wall $(( $(date +%s) - t0 )) s, rocm-smi device VRAM peak ${peak} GiB" | tee -a "$D/summary.log"
  grep -E "^\[stats\]|^\[timing\]|^\[cache\]|^\[arena\]|^\[quasar\] (load|KV|kv:|VRAM|host RSS|prompt|prefill|PLE)" \
    "$D/ctx_$c.log" | tee -a "$D/summary.log"
done
