#!/usr/bin/env bash
# Run a GPU binary safely (port of inkling-gfx1200 scripts/safe_run.sh):
#   * HIP_VISIBLE_DEVICES=0 (the RX 9060 XT; device 1 = iGPU/display is never touched)
#   * refuse to start when GPU0 is at or above SAFE_MAX_TEMP (default 88 C)
#   * hard timeout SAFE_TIMEOUT seconds (default 600; 0 = none, for the server), SIGKILL 5 s after SIGTERM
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
# Thermal governor (lossless): pause the workload with SIGSTOP when the hottest GPU0 sensor
# reaches SAFE_PAUSE_TEMP (default 90 C), resume with SIGCONT once it is back at or below
# SAFE_RESUME_TEMP (default 78 C). Pausing changes no numerics, only wall-clock time.
PAUSE_TEMP="${SAFE_PAUSE_TEMP:-90}"
RESUME_TEMP="${SAFE_RESUME_TEMP:-78}"
read_temp() {
  rocm-smi -d 0 --showtemp --json 2>/dev/null \
    | jq -r '[.. | objects | to_entries[] | select(.key | test("Temperature.*\\(C\\)")) | (.value | tonumber?)] | max // 0' \
    | cut -d. -f1 || echo 0
}
# stdin is passed through explicitly (a background job's stdin is /dev/null otherwise): `quasar --serve` reads its
# protocol from it. SAFE_TIMEOUT=0 = no timeout (the long-lived server; the thermal governor still applies).
timeout --kill-after=5s "${TIMEOUT_SEC}s" "$@" <&0 &
TPID=$!
(
  paused=0
  while kill -0 "$TPID" 2>/dev/null; do
    t=$(read_temp); t=${t:-0}
    if [ "$paused" -eq 0 ] && [ "$t" -ge "$PAUSE_TEMP" ]; then
      pkill -STOP -P "$TPID" 2>/dev/null || true; paused=1
      echo "[SAFE_RUN] thermal pause at ${t}C" >&2
    elif [ "$paused" -eq 1 ] && [ "$t" -le "$RESUME_TEMP" ]; then
      pkill -CONT -P "$TPID" 2>/dev/null || true; paused=0
      echo "[SAFE_RUN] thermal resume at ${t}C" >&2
    fi
    sleep 5
  done
) &
GPID=$!
trap 'pkill -CONT -P "$TPID" 2>/dev/null; kill "$TPID" 2>/dev/null; kill "$GPID" 2>/dev/null' INT TERM
set +e
wait "$TPID"; RC=$?
kill "$GPID" 2>/dev/null; wait "$GPID" 2>/dev/null
exit "$RC"
