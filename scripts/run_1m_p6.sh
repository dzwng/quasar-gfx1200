#!/usr/bin/env bash
# Phase 6 full 1M-context run (deliverable D). --max-ctx 1048576, prompt = the largest needle prompt that leaves 128
# generated tokens (scripts/needle_prompt.py 1048624 DIR --depths 5,25,50,75,95: question prompts 1,048,441-1,048,444
# tokens, prefix 1,048,412), DEFAULT tier sizing (the Phase 6 automatic warm-tier rule; no --kv-warm-mib).
#   1. q0 fresh: the whole prompt is prefilled; the prefix (all context, 1,048,412 tokens) is saved into the prefix
#      bank on the way; question 0 (needle at 5 %) is answered; 128 tokens decoded (--no-stop) with SPEC.
#   2. QS (default "2 4": needles at 50 % and 95 %): restore the prefix from the bank, prefill only the question,
#      answer (stop at end of turn, GEN_Q tokens max).
#   3. optional DECODE_MODES (e.g. "off mtp+pld"): restore + question 0 + 128 tokens --no-stop per mode, tokens
#      compared with the fresh run's.
# Watchdogs: MemAvailable (2 s; SIGTERM to the engine below WATCH_MIB=2048), vmstat (10 s), rocm-smi VRAM (10 s).
# The prefix bank (~21 GiB) and the cold KV file are deleted at the end (KEEP_BANK=1 keeps the bank).
#   DIR=logs/p6/final/onem  SPEC=dflash2  QS="2 4"  GEN_Q=48  DECODE_MODES=""  SAFE_TIMEOUT=12600
set -uo pipefail
cd "$(dirname "$0")/.."
DIR="${DIR:-logs/p6/final/onem}"
SPEC="${SPEC:-dflash2}"
QS="${QS:-2 4}"
GEN_Q="${GEN_Q:-48}"
WATCH_MIB="${WATCH_MIB:-2048}"
BANK="${BANK:-prefix_bank/p6_1m}"
BIN="${BIN:-build/quasar}"
SUM="$DIR/summary.log"
PL=$(cat "$DIR/prefix.len")
[ "${FRESH:-1}" = 1 ] && : > "$SUM"
say() { echo "$*" | tee -a "$SUM"; }
say "[1m] $(date) bin $(md5sum "$BIN" | cut -c1-32) prefix $PL tokens, q0 $(wc -w < "$DIR/q0.ids") tokens, max-ctx 1048576, spec $SPEC"
say "[1m] needles: $(cut -f2,4 "$DIR/needles.tsv" | tr '\t\n' ': ' )"
say "[1m] disk free $(df -h --output=avail . | tail -1 | tr -d ' '), MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB"

samplers() {  # $1 = log prefix; runs until $1.done
  local L=$1 minv=999999
  ( while [ ! -f "$L.done" ]; do vmstat -S M 10 2 | tail -1; done > "$L.vmstat" 2>&1 ) &
  ( while [ ! -f "$L.done" ]; do rocm-smi -d 0 --showmeminfo vram --showtemp --json 2>/dev/null | tr -d '\n'; echo; sleep 10; done > "$L.vram" ) &
  while [ ! -f "$L.done" ]; do
    local a; a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$a" -lt "$minv" ]; then minv=$a; echo "$minv $(date +%T)" > "$L.memmin"; fi
    if [ "$a" -lt "$WATCH_MIB" ] && pgrep -x quasar > /dev/null; then
      echo "[watchdog] $(date +%T) MemAvailable $a MiB < $WATCH_MIB MiB: stopping the engine" | tee -a "$L" "$SUM"
      pkill -TERM -x quasar
    fi
    sleep 2
  done
  wait
}

report() {  # name
  local n=$1 L="$DIR/$1.log" np
  np=$(wc -w < "$DIR/$2.ids")
  python3 -c "
t=open('$DIR/$n.tok').read().split()[$np:]
open('$DIR/$n.gen.ids','w').write(' '.join(t))" 2>/dev/null
  say "[$n] rc=$3 wall $4 s"
  grep -h "\[stats\]" "$L" | tr ' ' '\n' | grep -E "prompt_tok|prefill_s|prefill_tps|gen_tok|gen_s|decode_tps|vram_peak|rss_gib|hwm|memavail|warm_alloc|warm_cap|cold_writes|cold_reads|slots=" | tr '\n' ' ' | sed 's/^/    /' | tee -a "$SUM"; echo | tee -a "$SUM"
  grep -h "^\[host\]\|prefix bank: \|\[bank\] checkpoint\|\[bank\] hit\|SAFE_RUN\] thermal\|watchdog\|mean emitted\|verify steps\|error\|FATAL" "$L" | cut -c1-400 | sed 's/^/    /' | tee -a "$SUM"
  say "    MemAvailable minimum (2 s sampler): $(cat "$L.memmin" 2>/dev/null) MiB"
  python3 - "$L.vmstat" "$L.vram" <<'PY' | tee -a "$SUM"
import json, sys
rows = [l.split() for l in open(sys.argv[1]) if l.split() and l.split()[0].isdigit()]
si = [int(r[6]) for r in rows]; so = [int(r[7]) for r in rows]
big = sum(1 for a, b in zip(si, so) if a + b > 20)
vr, tp = 0, 0.0
for line in open(sys.argv[2]):
    try:
        js = json.loads(line)
    except Exception:
        continue
    for card in js.values():
        if isinstance(card, dict):
            vr = max(vr, int(card.get("VRAM Total Used Memory (B)", 0) or 0))
            for k, v in card.items():
                if "Temperature" in k:
                    try:
                        tp = max(tp, float(v))
                    except ValueError:
                        pass
print(f"    vmstat 10 s samples: {len(rows)}, swap-in max {max(si, default=0)} mean {sum(si)/max(1,len(si)):.1f}, swap-out max "
      f"{max(so, default=0)} mean {sum(so)/max(1,len(so)):.1f} (MiB/s), samples with si+so > 20: {big}; rocm-smi device VRAM "
      f"peak {vr/2**30:.3f} GiB, max sensor temperature {tp:.0f} C")
PY
  say "    answer: $(python3 scripts/tok.py decode "$DIR/$n.gen.ids" 2>/dev/null | tr '\n' ' ' | cut -c1-300)"
}

run() {  # name ids gen extra...
  local n=$1 ids=$2 gen=$3; shift 3
  local L="$DIR/$n.log" t0 rc
  rm -f "$L.done"
  samplers "$L" &
  local SP=$!
  t0=$(date +%s)
  SAFE_TIMEOUT="${SAFE_TIMEOUT:-12600}" scripts/safe_run.sh "$BIN" --tokens "$DIR/$ids.ids" --gen "$gen" \
    --max-ctx 1048576 --kv-cold-dir kv_cold --prefix-bank "$BANK" --out-tokens "$DIR/$n.tok" "$@" > "$L" 2>&1
  rc=$?
  touch "$L.done"; wait $SP 2>/dev/null
  report "$n" "$ids" "$rc" "$(( $(date +%s) - t0 ))"
}

if [ "${FRESH:-1}" = 1 ]; then
  rm -rf "$BANK"
  run q0_fresh q0 128 --no-stop --spec "$SPEC" --prefix-save "$PL"
  du -sh "$BANK" 2>/dev/null | sed 's/^/    bank on disk: /' | tee -a "$SUM"
fi
for q in $QS; do run "q${q}_rest" "q$q" "$GEN_Q" --spec "$SPEC" --prefix-readonly; done
for m in ${DECODE_MODES:-}; do
  run "q0_dec_$m" q0 128 --no-stop --spec "$m" --prefix-readonly
  cmp -s "$DIR/q0_fresh.tok" "$DIR/q0_dec_$m.tok" && say "    q0 restored ($m) tokens == q0 fresh ($SPEC)" || say "    q0 restored ($m) TOKENS DIFFER from q0 fresh"
done
hit=0; tot=0
while IFS=$'\t' read -r k d p key q len; do
  for f in "$DIR/q${k}_fresh.gen.ids" "$DIR/q${k}_rest.gen.ids"; do
    [ -f "$f" ] || continue
    tot=$((tot + 1))
    if python3 scripts/tok.py decode "$f" 2>/dev/null | grep -qiF "$key"; then hit=$((hit + 1)); r=RECALLED; else r=MISSED; fi
    say "needle $k (depth $d%, position $p, key '$key') $(basename "$f" .gen.ids): $r"
  done
done < "$DIR/needles.tsv"
say "1M NEEDLE RECALL $hit/$tot"
if [ "${KEEP_BANK:-0}" != 1 ]; then rm -rf "$BANK"; say "[1m] bank deleted"; fi
rm -f kv_cold/kv_cold_*.bin
say "[1m] end $(date); disk free $(df -h --output=avail . | tail -1 | tr -d ' ')"
