#!/usr/bin/env bash
# Run a GPU binary safely (port of inkling-gfx1200 scripts/safe_run.sh):
#   * HIP_VISIBLE_DEVICES=0 (the RX 9060 XT; device 1 = iGPU/display is never touched)
#   * refuse to start when GPU0 is at or above SAFE_MAX_TEMP (default 88 C)
#   * hard timeout SAFE_TIMEOUT seconds (default 600), SIGKILL 5 s after SIGTERM
# Never uses sudo, never writes /sys, never changes clocks.
set -euo pipefail
export HIP_VISIBLE_DEVICES=0
TIMEOUT_SEC="${SAFE_TIMEOUT:-600}"
MAX_TEMP="${SAFE_MAX_TEMP:-88}"

TEMP=$(rocm-smi -d 0 --showtemp --json 2>/dev/null \
  | jq -r '[.. | objects | to_entries[] | select(.key | test("Temperature.*\\(C\\)")) | (.value | tonumber?)] | max // 0' \
  | cut -d. -f1 || true)

if [ -n "${TEMP:-}" ] && [ "$TEMP" -ge "$MAX_TEMP" ]; then
  echo "[ABORT] GPU0 temp ${TEMP}C >= ${MAX_TEMP}C limit. Cooling down required." >&2
  exit 125
fi

echo "[SAFE_RUN] GPU0(gfx1200) max temp=${TEMP:-unknown}C | timeout=${TIMEOUT_SEC}s | cmd=$*"
exec timeout --kill-after=5s "${TIMEOUT_SEC}s" "$@"
