#!/usr/bin/env bash
# Phase-5 long-context needle recall + prefix bank at scale.
#   DIR=logs/p5/needle256k (made by scripts/needle_prompt.py: prefix.ids, q{i}.ids, needles.tsv, prefix.len)
#   MAXCTX=262144  SPEC=dflash2  GEN=48  QS="0 1 2 3"  BANK=prefix_bank/needle256k  EXTRA=""
# Run 1 (fresh): q0 -> the whole prompt is prefilled; the prefix (context, prefix.len tokens) is checkpointed into
# the bank on the way. Then every question (q0 again, q1, q2, ...) restores the prefix and prefills only its
# question. q0-fresh vs q0-restored: generated tokens, logits rows and the full final state (md5 through a FIFO:
# no multi-GiB dump file) must be byte-identical -- the prefix-bank gate at this scale.
# A MemAvailable watchdog stops the engine (SIGTERM) if MemAvailable drops below WATCH_MIB (2048).
# Summary: $DIR/summary.log
set -uo pipefail
cd "$(dirname "$0")/.."
DIR="${DIR:-logs/p5/needle256k}"
MAXCTX="${MAXCTX:-262144}"
SPEC="${SPEC:-dflash2}"
GEN="${GEN:-48}"
QS="${QS:-0 1 2 3}"
BANK="${BANK:-prefix_bank/needle256k}"
EXTRA="${EXTRA:-}"
WATCH_MIB="${WATCH_MIB:-2048}"
FRESH="${FRESH:-1}"
SUM="$DIR/summary.log"
PL=$(cat "$DIR/prefix.len")
BIN="${BIN:-build/quasar}"
[ "$FRESH" = 1 ] && : > "$SUM"
echo "[needle] $(date) dir=$DIR prefix=$PL max-ctx=$MAXCTX spec=$SPEC gen=$GEN bank=$BANK extra=$EXTRA" | tee -a "$SUM"
echo "[needle] disk free: $(df -h --output=avail . | tail -1)  MemAvailable: $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB" | tee -a "$SUM"

watchdog() {  # $1 = log
  local minv=999999
  while pgrep -x quasar > /dev/null || [ ! -f "$1.done" ]; do
    local a; a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    [ "$a" -lt "$minv" ] && minv=$a
    echo "$minv" > "$1.memmin"
    if [ "$a" -lt "$WATCH_MIB" ] && pgrep -x quasar > /dev/null; then
      echo "[watchdog] MemAvailable $a MiB < $WATCH_MIB MiB: stopping the engine" | tee -a "$1"
      pkill -TERM -x quasar
    fi
    [ -f "$1.done" ] && break
    sleep 2
  done
}

run() {  # name ids extra...
  local n=$1 ids=$2; shift 2
  local L="$DIR/$n.log"
  rm -f "$L.done" "$DIR/$n.state.fifo"
  mkfifo "$DIR/$n.state.fifo"
  (md5sum < "$DIR/$n.state.fifo" | cut -c1-32 > "$DIR/$n.state.md5") &
  local MD=$!
  watchdog "$L" &
  local WD=$!
  SAFE_TIMEOUT="${SAFE_TIMEOUT:-7200}" scripts/safe_run.sh "$BIN" --tokens "$ids" --gen "$GEN" --max-ctx "$MAXCTX" \
    --spec "$SPEC" --out-tokens "$DIR/$n.tok" --dump-logits "$DIR/$n.lg" --dump-state "$DIR/$n.state.fifo" \
    --prefix-bank "$BANK" $EXTRA "$@" > "$L" 2>&1
  local rc=$?
  touch "$L.done"
  # the engine opens the FIFO only at the end: if it failed earlier, unblock the reader
  [ -p "$DIR/$n.state.fifo" ] && { timeout 2 bash -c "exec 3>'$DIR/$n.state.fifo'" 2>/dev/null || true; }
  wait $MD 2>/dev/null; wait $WD 2>/dev/null
  rm -f "$DIR/$n.state.fifo"
  md5sum < "$DIR/$n.lg" | cut -c1-32 > "$DIR/$n.lg.md5"
  local np; np=$(wc -w < "$ids")
  python3 -c "
import sys
t=open('$DIR/$n.tok').read().split()[$np:]
open('$DIR/$n.gen.ids','w').write(' '.join(t))" 2>/dev/null
  local ans; ans=$(python3 scripts/tok.py decode "$DIR/$n.gen.ids" 2>/dev/null | tr '\n' ' ' | cut -c1-200)
  echo "[$n] rc=$rc $(grep -o 'prefix bank: [0-9]* prompt tokens restored ([0-9.]* s), [0-9]* prefilled' "$L") | $(grep -o 'prompt_tok=[0-9]* prefill_s=[0-9.]* prefill_tps=[0-9.]* gen_tok=[0-9]* gen_s=[0-9.]* decode_tps=[0-9.]*' "$L") | $(grep -o 'vram_peak_gib=[0-9.]* rss_gib=[0-9.]*' "$L") | MemAvailable min $(cat "$L.memmin" 2>/dev/null) MiB | $(grep -o 'warm_alloc_blocks=[0-9]* warm_cap_blocks=[0-9]* cold_writes=[0-9]* cold_reads=[0-9]*' "$L")" | tee -a "$SUM"
  grep -h "\[bank\] checkpoint\|\[bank\] hit\|\[bank\] miss\|SAFE_RUN\] thermal\|watchdog\|error" "$L" | sed 's/^/    /' | tee -a "$SUM"
  echo "    answer: $ans" | tee -a "$SUM"
}

if [ "$FRESH" = 1 ]; then
  rm -rf "$BANK"
  run q0_fresh "$DIR/q0.ids" --prefix-save "$PL"
fi
for q in $QS; do
  run "q${q}_rest" "$DIR/q$q.ids" --prefix-readonly
done
# q0 fresh vs restored
if [ -f "$DIR/q0_fresh.tok" ] && [ -f "$DIR/q0_rest.tok" ]; then
  t=DIFFERENT; s=DIFFERENT; l=DIFFERENT
  cmp -s "$DIR/q0_fresh.tok" "$DIR/q0_rest.tok" && t=IDENTICAL
  cmp -s "$DIR/q0_fresh.state.md5" "$DIR/q0_rest.state.md5" && s=IDENTICAL
  cmp -s "$DIR/q0_fresh.lg.md5" "$DIR/q0_rest.lg.md5" && l=IDENTICAL
  echo "q0 restored vs fresh: tokens $t, logits (last prompt row) $l, final state $s (md5 $(cat "$DIR/q0_rest.state.md5"))" | tee -a "$SUM"
fi
# recall
hit=0; tot=0
while IFS=$'\t' read -r k d p key q len; do
  [ -f "$DIR/q${k}_rest.gen.ids" ] || continue
  tot=$((tot + 1))
  a=$(python3 scripts/tok.py decode "$DIR/q${k}_rest.gen.ids" 2>/dev/null)
  if echo "$a" | grep -qiF "$key"; then hit=$((hit + 1)); r=RECALLED; else r=MISSED; fi
  echo "needle $k (depth $d%, position $p, key '$key'): $r" | tee -a "$SUM"
done < "$DIR/needles.tsv"
echo "NEEDLE RECALL $hit/$tot" | tee -a "$SUM"
