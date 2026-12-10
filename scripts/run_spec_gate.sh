#!/usr/bin/env bash
# Phase-4 gate 1: speculation is lossless. For three prompts (chat prose, chat code, the 2,600-token plain-text
# prompt: context > 2048, indexer top-512 selection active) generate GEN (256) tokens with --no-stop at T=0 in
# --spec off / dflash2 / mtp: the token ids AND the final full-state dumps (GDN/conv/PLE states, committed KV
# units, indexer keys, frontier tokens, block keys, position) must be byte-identical across the three.
# Plus: dflash2 with tiny paged-KV tiers (hot eviction, warm overflow, cold file reads) vs spec-off, and one
# seeded T=0.7 run per spec mode vs spec-off (same sampler, same RNG stream).
# Phase 5: + prompt lookup (pld) and the hybrids dflash2+pld / mtp+pld, + a copy-heavy prompt (rewrite a module
# with type hints: long verbatim copies), + tiny tiers and T=0.7 for the PLD modes.
#   D=logs/p5/spec_gate (default; Phase-4 evidence stays in logs/p4/spec_gate)  MODES="dflash2 mtp pld dflash2+pld mtp+pld"
# Summary: $D/summary.log
set -uo pipefail
cd "$(dirname "$0")/.."
D="${D:-logs/p5/spec_gate}"; mkdir -p "$D/cold"
MODES="${MODES:-dflash2 mtp pld dflash2+pld mtp+pld}"
PROMPTS="${PROMPTS:-prose code long copy}"
SUM="$D/summary.log"; : > "$SUM"
BIN="${BIN:-build/quasar}"
GEN="${GEN:-256}"
cp logs/parity/prose.prompt.ids "$D/prose.ids"
cp logs/parity/code.prompt.ids "$D/code.ids"
[ -f "$D/long.ids" ] || scripts/long_prompt.sh 2600 "$D/long.ids"
cp logs/p5/prompts/copy.ids "$D/copy.ids"
ok=1

run() {  # name prompt extra...
  local n=$1 p=$2; shift 2
  SAFE_TIMEOUT=1800 scripts/safe_run.sh "$BIN" --tokens "$D/$p.ids" --gen "$GEN" --no-stop --max-ctx 4096 \
    --out-tokens "$D/$n.tok" --dump-state "$D/$n.state" "$@" > "$D/$n.log" 2>&1
  local rc=$?
  md5sum < "$D/$n.state" | cut -c1-32 > "$D/$n.state.md5"
  rm -f "$D/$n.state"
  echo "[$n] rc=$rc $(grep -o 'decode_tps=[0-9.]*' "$D/$n.log") $(grep -o 'mean emitted/step [0-9.]*' "$D/$n.log") $(grep -o 'cycles: model [0-9]*\|pld [0-9]* (drafted [0-9]* accepted [0-9]*' "$D/$n.log" | tr '\n' ' ')" \
    | tee -a "$SUM"
  [ $rc = 0 ] || ok=0
}
cmp_run() {  # ref name label
  local t s
  cmp -s "$D/$1.tok" "$D/$2.tok" && t=IDENTICAL || { t=DIFFERENT; ok=0; }
  cmp -s "$D/$1.state.md5" "$D/$2.state.md5" && s=IDENTICAL || { s=DIFFERENT; ok=0; }
  echo "$2 vs $1 [$3]: tokens $t ($(wc -w < "$D/$2.tok") ids incl. prompt), final state $s" | tee -a "$SUM"
}

for p in $PROMPTS; do
  run "off_$p" "$p" --spec off
  for m in $MODES; do
    n="${m/+/_}"
    run "${n}_$p" "$p" --spec "$m"
    cmp_run "off_$p" "${n}_$p" "$p, T=0"
  done
done

# tiny paged tiers (units = blocks x 10 QSA layers: 2,600 + 256 tokens = 714 blocks/layer = 7,140 units)
rm -rf "$D/cold"; mkdir -p "$D/cold"
run dflash2_long_tiny long --spec dflash2 --kv-mode paged --kv-hot-blocks 1536 --kv-warm-blocks 4096 \
  --kv-cold-dir "$D/cold"
grep -o "kv: hot hits [0-9]* misses [0-9]* evictions [0-9]*\|warm writes [0-9]* fetches(warm->hot) [0-9]* evictions [0-9]*\|cold writes [0-9]* fetches(cold->warm) [0-9]*" \
  "$D/dflash2_long_tiny.log" | tr '\n' ' ' | sed 's/^/  tiers: /' | tee -a "$SUM"; echo | tee -a "$SUM"
cmp_run off_long dflash2_long_tiny "long, paged tiny tiers vs spec-off default"
for m in pld dflash2+pld; do
  rm -rf "$D/cold"; mkdir -p "$D/cold"
  n="${m/+/_}"
  run "${n}_long_tiny" long --spec "$m" --kv-mode paged --kv-hot-blocks 1536 --kv-warm-blocks 4096 --kv-cold-dir "$D/cold"
  cmp_run off_long "${n}_long_tiny" "long, $m, paged tiny tiers vs spec-off default"
done

# seeded sampling, T = 0.7 (top-k 20, top-p 0.95)
for p in code prose copy; do
  run "off_${p}_t07" "$p" --spec off --temperature 0.7 --seed 4242
  for m in $MODES; do
    n="${m/+/_}"
    run "${n}_${p}_t07" "$p" --spec "$m" --temperature 0.7 --seed 4242
    cmp_run "off_${p}_t07" "${n}_${p}_t07" "$p, T=0.7 seed 4242"
  done
done
rm -rf "$D/cold"
echo "SPEC GATE $([ $ok = 1 ] && echo PASS || echo FAIL)" | tee -a "$SUM"
