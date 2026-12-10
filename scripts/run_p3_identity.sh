#!/usr/bin/env bash
# Phase-3 gate 1: the expert cache is placement only. For the same token inputs, the residuals of all 40
# layers and the logits of EVERY position (prompt and generated) must be bit-identical between the Phase-2
# binary (commit bc7f21e, built into build/p2) and the Phase-3 engine under:
#   tiny16  : 16 slots (constant eviction; a layer's distinct experts are sub-batched)
#   auto    : auto slot count (defaults: LRU, next-layer prefetch for prefill forwards only)
#   prof    : auto + hot profile preloaded
#   lfu     : auto, LFU          lfu_prof : LFU + profile
#   nopref  : auto, no prefetch  pfall    : auto, prefetch on every forward (decode too)
#   page    : first 8 arena layers pageable (staged copies), 400 slots
# Two prompts: chat prose (35 tokens) and a 2,600-token plain-text prompt (top-512 block selection active),
# 64 generated tokens each (--no-stop). "dump" runs process the prompt in 8-row forwards and hash every
# position (scripts/qdump_hash.py reads the dump through a FIFO). "big" runs use 512-row prefill chunks
# (prefill path: 256 distinct experts per layer) and compare logits (last prompt + 64 generated) and the
# full state after the prompt and at the end (GDN/conv/PLE, KV units, indexer keys) byte for byte.
# Logs: logs/p3/identity/*. Summary: logs/p3/identity/summary.log
set -uo pipefail
cd "$(dirname "$0")/.."
D=logs/p3/identity; mkdir -p "$D"
SUM="$D/summary.log"; : > "$SUM"
P2=build/p2/quasar; P3="${P3:-build/quasar}"
[ -x "$P2" ] || { echo "missing $P2 (build commit bc7f21e into build/p2)"; exit 1; }
GEN="${GEN:-64}"
cp logs/parity/prose.prompt.ids "$D/short.ids"
scripts/long_prompt.sh 2600 "$D/long.ids"
# profile for the "prof" configs, built from OTHER prompts
PROF="$D/profile.qprof"
[ -f "$PROF" ] || scripts/build_profile.sh "$PROF" 64 >> "$SUM" 2>&1

declare -A CFG
CFG[p2]=""
CFG[tiny16]="--expert-slots 16"
CFG[auto]=""
CFG[prof]="--expert-profile PROFCOPY --no-profile-save"
CFG[lfu]="--cache-policy lfu"
CFG[lfu_prof]="--cache-policy lfu --expert-profile PROFCOPY --no-profile-save"
CFG[nopref]="--prefetch none"
CFG[pfall]="--prefetch router"
CFG[page]="--arena-pageable-layers 8 --expert-slots 400"
NAMES="${NAMES:-p2 tiny16 auto prof lfu lfu_prof nopref pfall page}"

flags() {  # config name -> flags (profile copied so the gate never modifies its input)
  local f="${CFG[$1]}"
  if [[ "$f" == *PROFCOPY* ]]; then cp "$PROF" "$D/prof_$1.qprof"; f="${f//PROFCOPY/$D/prof_$1.qprof}"; fi
  echo "$f"
}
bin() { [ "$1" = p2 ] && echo "$P2" || echo "$P3"; }

dump_run() {  # name prompt
  local n=$1 p=$2 fifo="$D/$1_$2.fifo"
  rm -f "$fifo"; mkfifo "$fifo"
  python3 scripts/qdump_hash.py "$fifo" "$D/$1_$2.hash" > "$D/$1_$2.hashlog" 2>&1 &
  local hp=$!
  # shellcheck disable=SC2046
  SAFE_TIMEOUT=2400 scripts/safe_run.sh $(bin $n) --tokens "$D/$p.ids" --gen "$GEN" --no-stop --max-ctx 4096 \
    --dump-layers "$fifo" --dump-from 0 $(flags $n) > "$D/$1_$2.log" 2>&1
  local rc=$?
  if kill -0 $hp 2>/dev/null; then timeout 10 bash -c ": > '$fifo'" 2>/dev/null; fi
  wait $hp
  rm -f "$fifo"
  echo "[$n/$p dump] rc=$rc positions=$(wc -l < "$D/$1_$2.hash") $(grep -o 'decode_tps=[0-9.]*' "$D/$1_$2.log")" | tee -a "$SUM"
}
big_run() {  # name
  local n=$1
  # shellcheck disable=SC2046
  SAFE_TIMEOUT=2400 scripts/safe_run.sh $(bin $n) --tokens "$D/long.ids" --gen "$GEN" --no-stop --max-ctx 4096 \
    --prefill-chunk 512 --dump-logits "$D/${n}_big.qlog" --dump-state-prefill "$D/${n}_big.pstate" \
    --dump-state "$D/${n}_big.state" $(flags $n) > "$D/${n}_big.log" 2>&1
  local rc=$?
  for x in qlog pstate state; do md5sum < "$D/${n}_big.$x" | cut -c1-32 > "$D/${n}_big.$x.md5"; done
  rm -f "$D/${n}_big.pstate" "$D/${n}_big.state" "$D/${n}_big.qlog"
  echo "[$n big] rc=$rc $(grep -o 'prefill_tps=[0-9.]*\|decode_tps=[0-9.]*\|pre_misses_per_tok=[0-9.]*' "$D/${n}_big.log" | tr '\n' ' ')" | tee -a "$SUM"
}

for n in $NAMES; do
  dump_run "$n" short
  dump_run "$n" long
  big_run "$n"
done

ok=1
for n in $NAMES; do
  [ "$n" = p2 ] && continue
  for p in short long; do
    if cmp -s "$D/p2_$p.hash" "$D/${n}_$p.hash"; then
      echo "$n vs p2 [$p, every position: 40 layer residuals + logits]: IDENTICAL ($(wc -l < "$D/${n}_$p.hash") positions)" | tee -a "$SUM"
    else
      echo "$n vs p2 [$p]: DIFFERENT ($(diff "$D/p2_$p.hash" "$D/${n}_$p.hash" | grep -c '^>') of $(wc -l < "$D/p2_$p.hash") lines differ)" | tee -a "$SUM"; ok=0
    fi
  done
  for x in qlog pstate state; do
    if cmp -s "$D/p2_big.$x.md5" "$D/${n}_big.$x.md5"; then echo "$n vs p2 [long, chunk 512, $x]: IDENTICAL" | tee -a "$SUM"
    else echo "$n vs p2 [long, chunk 512, $x]: DIFFERENT" | tee -a "$SUM"; ok=0; fi
  done
done
echo "P3 IDENTITY GATE $([ $ok = 1 ] && echo PASS || echo FAIL)" | tee -a "$SUM"
