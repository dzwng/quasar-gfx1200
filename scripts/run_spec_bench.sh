#!/usr/bin/env bash
# Phase-4 benchmark: decode tok/s for --spec off / dflash2 / mtp on three short chat prompts (prose, code,
# cybersecurity explanation), GEN tokens (--no-stop, T=0), adaptive draft width. Each spec run's output is
# also compared with spec-off (tokens). Extra rows: dflash2 with every draft corrupted (worst-case drafter:
# the adaptive width must keep it within a few % of spec-off) and forced widths.
# Output: logs/p4/bench/<mode>_<prompt>.log, summary logs/p4/bench/summary.log (one line per run).
#   GEN=256  MODES="off dflash2 mtp"  PROMPTS="prose code cyber"
set -uo pipefail
cd "$(dirname "$0")/.."
D=logs/p4/bench; mkdir -p "$D"
SUM="$D/summary.log"; : > "$SUM"
GEN="${GEN:-256}"
cp logs/parity/prose.prompt.ids "$D/prose.ids"
cp logs/parity/code.prompt.ids "$D/code.ids"
[ -f "$D/cyber.ids" ] || python3 scripts/tok.py chat \
  "Explain how a SQL injection attack works, why parameterised queries prevent it, and how to detect attempts in web server logs." \
  --out "$D/cyber.ids" > /dev/null
gpu_temp() { rocm-smi -d 0 --showtemp --json 2>/dev/null \
  | jq -r '[.. | objects | to_entries[] | select(.key | test("Temperature.*\\(C\\)")) | (.value | tonumber?)] | max // 0' | cut -d. -f1; }
run() {  # name prompt flags...
  local n=$1 p=$2; shift 2
  for _ in $(seq 30); do [ "$(gpu_temp)" -lt "${COOL_C:-70}" ] && break; sleep 10; done
  SAFE_TIMEOUT=1800 scripts/safe_run.sh build/quasar --tokens "$D/$p.ids" --gen "$GEN" --no-stop --max-ctx 4096 \
    --out-tokens "$D/${n}_$p.tok" "$@" > "$D/${n}_$p.log" 2>&1
  local rc=$? same=""
  [ "$n" != off ] && { cmp -s "$D/off_$p.tok" "$D/${n}_$p.tok" && same="tokens==off" || same="TOKENS-DIFFER"; }
  local l="$D/${n}_$p.log"
  echo "$n $p rc=$rc $same $(grep -o 'decode_tps=[0-9.]*\|dec_misses_per_tok=[0-9.]*\|vram_peak_gib=[0-9.]*\|rss_gib=[0-9.]*' "$l" | tr '\n' ' ')$(grep -o 'mean emitted/step [0-9.]*\|ms/step: draft [0-9.]* verify [0-9.]* rollback [0-9.]* sample [0-9.]*' "$l" | tr '\n' ' ')" | tee -a "$SUM"
  grep -h "accepted-drafts histogram" "$l" | sed 's/^/    /' | tee -a "$SUM"
}
for p in ${PROMPTS:-prose code cyber}; do
  for m in ${MODES:-off dflash2 mtp}; do run "$m" "$p" --spec "$m"; done
done
run dflash2_bad code --spec dflash2 --spec-debug-corrupt 1.0
run dflash2_w7 code --spec dflash2 --spec-widths 7
run mtp_w3 code --spec mtp --spec-widths 3
