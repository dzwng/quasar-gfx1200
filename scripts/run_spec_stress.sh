#!/usr/bin/env bash
# Phase-4 gate 2: forced rejections. Random corruption (below) plus --spec-debug-oracle: drafts taken from the
# spec-off output with exactly one wrong token at a scheduled index, cycling all 36 (M, kept) pairs; 4+ cycles of
# 121 tokens cover all 4 alignments. --spec-debug-corrupt P replaces each draft token, with probability P, by a
# random wrong token (debug RNG, separate from the sampler); --spec-widths cycles forced widths 0..7 (verify rows
# M = 1..8). Every (rows kept, M, position mod 4) combination must be exercised (144 in total, union over the
# runs) and every run must equal spec-off: generated tokens AND the final full-state dump byte for byte.
# Phase 5: + PLD. --pld-force makes every lookup match a PLD cycle (no rate test), with random corruption, for pld
# alone and the hybrids (extensions forced too); --spec pld with the oracle schedule (PLD cycles carry the oracle
# drafts: every (M, kept) pair with no model drafter); and a copy-heavy prompt where the lookup matches long runs.
#   D=logs/p5/spec_stress (default; Phase-4 evidence stays in logs/p4/spec_stress)
# Summary: $D/summary.log
set -uo pipefail
cd "$(dirname "$0")/.."
D="${D:-logs/p5/spec_stress}"; mkdir -p "$D"
SUM="$D/summary.log"; : > "$SUM"
BIN="${BIN:-build/quasar}"
GEN="${GEN:-512}"
cp logs/parity/code.prompt.ids "$D/code.ids"
cp logs/parity/prose.prompt.ids "$D/prose.ids"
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
  [ $rc = 0 ] || ok=0
  echo "[$n] rc=$rc $(grep -o 'coverage (kept, M, p0%4) [0-9]*/144' "$D/$n.log")" | tee -a "$SUM"
}
cmp_run() {
  local t s
  cmp -s "$D/$1.tok" "$D/$2.tok" && t=IDENTICAL || { t=DIFFERENT; ok=0; }
  cmp -s "$D/$1.state.md5" "$D/$2.state.md5" && s=IDENTICAL || { s=DIFFERENT; ok=0; }
  echo "$2 vs $1: tokens $t, final state $s" | tee -a "$SUM"
}
W=0,1,2,3,4,5,6,7,7,6,5,4,3,2,1
for p in code prose long copy; do
  run "off_$p" "$p" --spec off
  i=0
  for c in 0.15 0.35 0.6; do
    i=$((i + 1))
    run "df_${p}_$i" "$p" --spec dflash2 --spec-widths "$W" --spec-debug-corrupt "$c" --spec-debug-seed "$((7 * i + 3))"
    cmp_run "off_$p" "df_${p}_$i"
  done
  run "mtp_$p" "$p" --spec mtp --spec-widths 1,2,3,4,5,6,7,0 --spec-debug-corrupt 0.3 --spec-debug-seed 11
  cmp_run "off_$p" "mtp_$p"
  # forced schedule: every (M, kept) pair, a 1-row step per cycle shifts the alignment (121 tokens per cycle)
  run "orc_df_$p" "$p" --spec dflash2 --spec-debug-oracle "$D/off_$p.tok"
  cmp_run "off_$p" "orc_df_$p"
  run "orc_mtp_$p" "$p" --spec mtp --spec-debug-oracle "$D/off_$p.tok"
  cmp_run "off_$p" "orc_mtp_$p"
  # PLD
  run "pld_$p" "$p" --spec pld --pld-force --spec-debug-corrupt 0.25 --spec-debug-seed 21
  cmp_run "off_$p" "pld_$p"
  run "dfpld_$p" "$p" --spec dflash2+pld --pld-force --spec-widths "$W" --spec-debug-corrupt 0.2 --spec-debug-seed 23
  cmp_run "off_$p" "dfpld_$p"
  run "mtppld_$p" "$p" --spec mtp+pld --pld-force --pld-nmin 2 --spec-debug-corrupt 0.2 --spec-debug-seed 25
  cmp_run "off_$p" "mtppld_$p"
  run "orc_pld_$p" "$p" --spec pld --spec-debug-oracle "$D/off_$p.tok"
  cmp_run "off_$p" "orc_pld_$p"
done
# union coverage over all runs
U=$(grep -ho "coverage triples (kept/M/p0mod4):.*" "$D"/*.log | sed 's/.*://' | tr ' ' '\n' | grep -v '^$' | sort -u | wc -l)
echo "union coverage (rows kept, M, position mod 4): $U/144" | tee -a "$SUM"
[ "$U" = 144 ] || ok=0
echo "SPEC STRESS GATE $([ $ok = 1 ] && echo PASS || echo FAIL)" | tee -a "$SUM"
