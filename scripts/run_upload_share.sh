#!/usr/bin/env bash
# Expert-upload share of decode token time (information). Three decode measurements per context:
#   warm : --repeat-gen pass B over 48 tokens (every expert used by pass A is still resident: 0 misses)
#   cold : pass A of the same run (experts uploaded on first use)
#   tiny : --expert-slots 264 (the minimum): nearly every routed expert of every token is uploaded
# upload share = (t - t_warm) / t ; per-miss cost = (t_tiny - t_warm) / (misses per token).
set -uo pipefail
cd "$(dirname "$0")/.."
D=logs/p2; mkdir -p "$D"
[ -f "$D/long8k.ids" ] || scripts/long_prompt.sh 8300 "$D/long8k.ids"
for C in short 8k; do
  if [ $C = short ]; then P=logs/parity/prose.prompt.ids; X=4096; else P=$D/long8k.ids; X=16384; fi
  SAFE_TIMEOUT=2400 scripts/safe_run.sh ./build/quasar --tokens $P --gen 48 --no-stop --max-ctx $X --repeat-gen \
    > "$D/upload_${C}_warm.log" 2>&1
  SAFE_TIMEOUT=2400 scripts/safe_run.sh ./build/quasar --tokens $P --gen 48 --no-stop --max-ctx $X --repeat-gen \
    --expert-slots 264 > "$D/upload_${C}_tiny.log" 2>&1
  echo "== $C"; grep -h "repeat-gen: pass" "$D/upload_${C}_warm.log" "$D/upload_${C}_tiny.log"
done
