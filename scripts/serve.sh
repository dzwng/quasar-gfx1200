#!/usr/bin/env bash
# OpenAI-compatible server for quasar-gfx1200 (Phase 6 + control panel):
#   scripts/serve.sh                                   # 127.0.0.1:8080; defaults --max-ctx 262144 --spec mtp+pld --vision
#   scripts/serve.sh --max-ctx 1048576 --spec dflash2+pld   # full 1M context, DFlash2 drafter
#   scripts/serve.sh --prefix-bank prefix_bank/live    # + NVMe prefix bank for long shared prompts
#   scripts/serve.sh --no-vision                       # no image inputs (no sidecar RAM headroom kept)
#   scripts/serve.sh --model ~/Documents/Models/qwen4-35b-a3b/base--radixark--nvfp4   # or pick it in /ui
# Control panel: http://127.0.0.1:8080/ui (live telemetry; every runtime setting incl. the model; Apply & Restart
# Engine; Stop / Start Engine).
# Settings precedence: built-in defaults < logs/server_ui_config.json (saved by /ui) < flags given here.
# Any option of scripts/quasar_server.py (--help). Sampling defaults = the model card / generation_config.json
# (temperature 1.0, top_p 0.95, top_k 20); max_tokens 8192 when the request has none.
# The engine child runs through scripts/safe_run.sh with SAFE_TIMEOUT=0 (no hard timeout; the thermal governor still
# pauses it at >= 90 C and the server waits with new requests while the GPU is >= SAFE_MAX_TEMP). Engine log:
# logs/server_engine.log. Stop with Ctrl-C (the engine gets QUIT and exits cleanly).
set -euo pipefail
cd "$(dirname "$0")/.."
export HIP_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false
export SAFE_MAX_TEMP="${SAFE_MAX_TEMP:-88}"
PY="${QUASAR_PYTHON:-$(command -v python3)}"
[ -x build/quasar ] || { echo "build/quasar missing: scripts/build.sh" >&2; exit 2; }
if pgrep -x quasar >/dev/null; then
  echo "[serve] another quasar engine is running (one GPU process at a time): stop it first" >&2; exit 3
fi
# --max-ctx / --spec / --vision are NOT passed here: their defaults live in quasar_server.py so that the values
# saved by the control panel apply (a flag given on this command line still overrides them)
exec "$PY" scripts/quasar_server.py --host 127.0.0.1 --port 8080 "$@"
