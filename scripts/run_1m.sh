#!/usr/bin/env bash
# Phase-5 1M-context smoke: --max-ctx 1048576, a needle prompt of N tokens (scripts/needle_prompt.py; the
# largest that prefills in ~90 min), default tiers (hot VRAM / warm pinned RAM / cold NVMe), decode >= 64 tokens
# with dflash2 (--no-stop), one needle question. MemAvailable watchdog (stops the engine below WATCH_MIB), VRAM /
# RSS / tier numbers from the engine's stats line, MemAvailable minimum from a 2 s sampler, GPU temperature from
# safe_run. The cold KV file is deleted afterwards (the engine also unlinks it at exit).
#   N=720000  DIR=logs/p5/smoke1m  GEN=64  SPEC=dflash2  WATCH_MIB=2048  WARM=3072 (MiB)
set -uo pipefail
cd "$(dirname "$0")/.."
N="${N:-720000}"
DIR="${DIR:-logs/p5/smoke1m}"
GEN="${GEN:-64}"
SPEC="${SPEC:-dflash2}"
WATCH_MIB="${WATCH_MIB:-2048}"
WARM="${WARM:-3072}"  # warm tier 3 GiB (not the 6 GiB auto cap): with the auto 6 GiB cap (5 GiB used) + DFlash2 the 256K run thrashed (BLOCKERS B5.6)
mkdir -p "$DIR"
SUM="$DIR/summary.log"; : > "$SUM"
[ -f "$DIR/q0.ids" ] || python3 scripts/needle_prompt.py "$N" "$DIR" --depths 50 > "$DIR/prep.log" 2>&1
NP=$(wc -w < "$DIR/q0.ids")
echo "[1m] $(date) prompt $NP tokens (needle: $(cut -f2-4 "$DIR/needles.tsv" | tr '\t' ' ')), max-ctx 1048576, spec $SPEC, gen $GEN" | tee -a "$SUM"
echo "[1m] disk free $(df -h --output=avail . | tail -1), MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB" | tee -a "$SUM"
L="$DIR/run.log"
rm -f "$L.done"
(
  minv=999999
  while [ ! -f "$L.done" ]; do
    a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    [ "$a" -lt "$minv" ] && minv=$a && echo "$minv" > "$L.memmin"
    if [ "$a" -lt "$WATCH_MIB" ] && pgrep -x quasar > /dev/null; then
      echo "[watchdog] MemAvailable $a MiB < $WATCH_MIB MiB: stopping the engine" >> "$SUM"
      pkill -TERM -x quasar
    fi
    sleep 2
  done
) &
WD=$!
t0=$(date +%s)
SAFE_TIMEOUT="${SAFE_TIMEOUT:-9000}" scripts/safe_run.sh build/quasar --tokens "$DIR/q0.ids" --gen "$GEN" --no-stop \
  --max-ctx 1048576 --spec "$SPEC" --kv-cold-dir kv_cold --kv-warm-mib "$WARM" --out-tokens "$DIR/q0.tok" ${EXTRA:-} \
  > "$L" 2>&1
rc=$?
touch "$L.done"; wait $WD 2>/dev/null
t1=$(date +%s)
python3 -c "
t=open('$DIR/q0.tok').read().split()[$NP:]
open('$DIR/q0.gen.ids','w').write(' '.join(t))" 2>/dev/null
ans=$(python3 scripts/tok.py decode "$DIR/q0.gen.ids" 2>/dev/null | tr '\n' ' ')
key=$(cut -f4 "$DIR/needles.tsv")
echo "[1m] rc=$rc wall $((t1 - t0)) s" | tee -a "$SUM"
grep -h "\[stats\]" "$L" | tr ' ' '\n' | grep -E "prompt_tok|prefill_s|prefill_tps|gen_tok|decode_tps|vram_peak|rss_gib|memavail|warm_alloc|warm_cap|cold_writes|cold_reads|slots=" | tr '\n' ' ' | sed 's/^/    /' | tee -a "$SUM"; echo | tee -a "$SUM"
echo "    MemAvailable minimum (2 s sampler): $(cat "$L.memmin" 2>/dev/null) MiB" | tee -a "$SUM"
grep -h "SAFE_RUN\]\|thermal\|\[kv\]\|KV paged\|spec\] verify\|mean emitted" "$L" | cut -c1-300 | sed 's/^/    /' | tee -a "$SUM"
echo "    answer: $ans" | tee -a "$SUM"
echo "$ans" | grep -qiF "$key" && echo "1M NEEDLE: RECALLED ('$key')" | tee -a "$SUM" || echo "1M NEEDLE: MISSED ('$key')" | tee -a "$SUM"
ls -la kv_cold/ | tee -a "$SUM"
rm -f kv_cold/kv_cold_*.bin
