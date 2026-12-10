#!/usr/bin/env bash
# Performance (information): per-kernel GB/s (kernel_bench), decode tok/s at short context and >= 8K,
# prefill tok/s, VRAM peak, expert-upload share. Output: logs/p2/bench*.log, logs/p2/perf_*.log
set -uo pipefail
cd "$(dirname "$0")/.."
D=logs/p2; mkdir -p "$D"
SAFE_TIMEOUT=900 scripts/safe_run.sh ./build/kernel_bench 100 > "$D/bench.log" 2>&1
[ -f logs/parity/prose.prompt.ids ] || python3 scripts/tok.py chat "Explain in a few sentences why the sky is blue." \
  --effort off --out logs/parity/prose.prompt.ids > /dev/null
[ -f "$D/long8k.ids" ] || scripts/long_prompt.sh 8300 "$D/long8k.ids"
GEN="${GEN:-128}"
# short context: cold experts (single pass) and warm experts (repeat-gen pass B)
SAFE_TIMEOUT=1200 scripts/safe_run.sh ./build/quasar --tokens logs/parity/prose.prompt.ids --gen "$GEN" --no-stop \
  --max-ctx 4096 --repeat-gen > "$D/perf_short.log" 2>&1
# >= 8K context (sparse attention active, paged KV default tiers), prefill chunk 512
SAFE_TIMEOUT=2400 scripts/safe_run.sh ./build/quasar --tokens "$D/long8k.ids" --gen "$GEN" --no-stop \
  --max-ctx 16384 --repeat-gen > "$D/perf_8k.log" 2>&1
SAFE_TIMEOUT=2400 scripts/safe_run.sh ./build/quasar --tokens "$D/long8k.ids" --gen "$GEN" --no-stop \
  --max-ctx 16384 --repeat-gen --kv-mode contiguous > "$D/perf_8k_contig.log" 2>&1
for f in perf_short perf_8k perf_8k_contig; do
  echo "== $f"; grep -E "prompt .* tok in|repeat-gen|VRAM device used at end|experts:|kv:" "$D/$f.log"
done
scripts/run_upload_share.sh
