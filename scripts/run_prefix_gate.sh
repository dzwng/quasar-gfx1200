#!/usr/bin/env bash
# Phase-5 gate 2: prefix bank. restore-then-continue == fresh run: the logits rows (last prompt row + every
# generated row, --dump-logits) and the complete final state (--dump-state: GDN/conv/PLE states, every committed
# KV unit, indexer block keys, frontier K/V + raw keys, frontier block keys, token history, position) must be
# byte-identical to a run that computed the whole prompt.
#   short     : a 17-token prefix of the chat code prompt (min-tokens 1)
#   mod4_r    : a > 2048-token prefix (indexer top-512 active) ending at 2048, 2049, 2050, 2051 (pos mod 4 = 0..3)
#   partial   : a stored path 0 -> 2100 -> 2400; a prompt that shares only 2300 tokens restores the 2100 checkpoint
#               and stores its branch point 2300; a third prompt sharing 2300 restores the branch node
#   tiny      : save with tiny paged tiers (cold tier engaged), restore into default tiers, and the reverse
#   contig    : restore into --kv-mode contiguous
#   spec      : restore with --spec dflash2 / mtp / dflash2+pld (drafter state from the saving run) vs spec-off
#   cap       : a bank cap that forces LRU deletion of whole leaf nodes; corrupted node file -> refused
# Logs: logs/p5/prefix_gate/*. Summary: logs/p5/prefix_gate/summary.log
set -uo pipefail
cd "$(dirname "$0")/.."
D="${D:-logs/p5/prefix_gate}"; mkdir -p "$D"
SUM="$D/summary.log"; : > "$SUM"
BIN="${BIN:-build/quasar}"
GEN="${GEN:-64}"
B="$D/bank"; rm -rf "$B" "$D/cold"
cp logs/parity/code.prompt.ids "$D/code.ids"
[ -f "$D/long.ids" ] || scripts/long_prompt.sh 2600 "$D/long.ids"
ok=1
cut_ids() { python3 -c "import sys; t=open('$1').read().split(); open('$3','w').write(' '.join(t[:$2])+'\n')"; }
# prompt = first $2 tokens of $1 followed by tokens [$4:$5) of $3
splice_ids() { python3 -c "
a=open('$1').read().split()[:$2]; b=open('$3').read().split()[$4:$5]
open('$6','w').write(' '.join(a+b)+'\n')"; }
run() {  # name prompt extra...   (no-stop, GEN tokens, logits + final state)
  local n=$1 p=$2; shift 2
  SAFE_TIMEOUT=1200 scripts/safe_run.sh "$BIN" --tokens "$D/$p.ids" --gen "$GEN" --no-stop --max-ctx 4096 \
    --out-tokens "$D/$n.tok" --dump-logits "$D/$n.lg" --dump-state "$D/$n.state" "$@" > "$D/$n.log" 2>&1
  local rc=$?
  for f in lg state; do md5sum < "$D/$n.$f" | cut -c1-32 > "$D/$n.$f.md5"; rm -f "$D/$n.$f"; done
  echo "[$n] rc=$rc $(grep -o '\[bank\] hit: longest stored prefix [0-9]*\|\[bank\] miss' "$D/$n.log" | head -1) $(grep -o 'restored [0-9]* tokens from [0-9]* node(s), [0-9.]* GiB in [0-9.]* s; [a-z0-9 ]*' "$D/$n.log")" | tee -a "$SUM"
  grep -h "\[bank\] checkpoint" "$D/$n.log" | sed 's/^/    /' | tee -a "$SUM"
  [ $rc = 0 ] || ok=0
}
save() {  # name prompt extra...   (store only; 1 token generated)
  local n=$1 p=$2; shift 2
  SAFE_TIMEOUT=1200 scripts/safe_run.sh "$BIN" --tokens "$D/$p.ids" --gen 1 --max-ctx 4096 "$@" > "$D/$n.log" 2>&1
  local rc=$?
  echo "[$n] rc=$rc $(grep -o '\[bank\] hit: longest stored prefix [0-9]*\|\[bank\] miss' "$D/$n.log" | head -1)" | tee -a "$SUM"
  grep -h "\[bank\] checkpoint" "$D/$n.log" | sed 's/^/    /' | tee -a "$SUM"
  [ $rc = 0 ] || ok=0
}
cmp_run() {  # ref name label [expect_restored]   (NOLOGITS=1: spec runs dump only the last prompt row)
  local l s t r=""
  if [ -n "${NOLOGITS:-}" ]; then l="(spec run: last prompt row only)"; else
    cmp -s "$D/$1.lg.md5" "$D/$2.lg.md5" && l=IDENTICAL || { l=DIFFERENT; ok=0; }; fi
  cmp -s "$D/$1.state.md5" "$D/$2.state.md5" && s=IDENTICAL || { s=DIFFERENT; ok=0; }
  cmp -s "$D/$1.tok" "$D/$2.tok" && t=IDENTICAL || { t=DIFFERENT; ok=0; }
  if [ -n "${4:-}" ]; then
    grep -q "\[bank\] hit: longest stored prefix $4 " "$D/$2.log" && r=" restored $4: yes" || { r=" restored $4: NO"; ok=0; }
  fi
  echo "$2 vs $1 [$3]: logits $l, final state $s, tokens $t$r" | tee -a "$SUM"
}

# ---- short prefix
cut_ids "$D/code.ids" 17 "$D/code17.ids"
run fresh_code code
save save_code17 code17 --prefix-bank "$B" --prefix-min-tokens 1
run rest_code code --prefix-bank "$B" --prefix-readonly
cmp_run fresh_code rest_code "short prefix 17 of $(wc -w < "$D/code.ids")" 17

# ---- > 2048-token prefixes at every position mod 4
run fresh_long long
for L in 2048 2049 2050 2051; do
  rm -rf "$B"
  cut_ids "$D/long.ids" "$L" "$D/long$L.ids"
  save "save_$L" "long$L" --prefix-bank "$B"
  run "rest_$L" long --prefix-bank "$B" --prefix-readonly
  cmp_run fresh_long "rest_$L" "prefix $L (mod 4 = $((L % 4))) of 2600" "$L"
done

# ---- partial prefix: stored 0 -> 2100 -> 2400, prompts sharing 2300 tokens
rm -rf "$B"
cut_ids "$D/long.ids" 2400 "$D/long2400.ids"
splice_ids "$D/long.ids" 2300 "$D/code.ids" 0 300 "$D/branchA.ids"           # 2300 shared + the code prompt
splice_ids "$D/long.ids" 2300 "$D/long.ids" 100 400 "$D/branchB.ids"         # 2300 shared + other text
save save_2400 long2400 --prefix-bank "$B" --prefix-save 2100,end --prefix-min-tokens 64
run fresh_brA branchA
run rest_brA branchA --prefix-bank "$B" --prefix-min-tokens 64               # restores 2100, stores 2300
cmp_run fresh_brA rest_brA "partial: shares 2300 of the stored 2400 -> checkpoint 2100" 2100
run fresh_brB branchB
run rest_brB branchB --prefix-bank "$B" --prefix-readonly                    # restores the branch node 2300
cmp_run fresh_brB rest_brB "branch node 2300 created by the previous run" 2300

# ---- paged tiny tiers (hot 1536 / warm 4096 blocks: cold tier engaged at 2,600 tokens = 6,500 units)
rm -rf "$B"; mkdir -p "$D/cold"
TINY="--kv-mode paged --kv-hot-blocks 1536 --kv-warm-blocks 4096 --kv-cold-dir $D/cold"
cut_ids "$D/long.ids" 2599 "$D/long2599.ids"
save save_tiny long2599 --prefix-bank "$B" $TINY                             # export reads cold blocks
grep -o "cold writes [0-9]* fetches(cold->warm) [0-9]*" "$D/save_tiny.log" | sed 's/^/    tiers (save): /' | tee -a "$SUM"
run rest_tiny_def long --prefix-bank "$B" --prefix-readonly                  # tiny save -> default restore
cmp_run fresh_long rest_tiny_def "saved with tiny tiers, restored default" 2599
run rest_def_tiny long --prefix-bank "$B" --prefix-readonly $TINY            # -> tiny-tier restore (cold import)
grep -o "cold writes [0-9]* fetches(cold->warm) [0-9]*" "$D/rest_def_tiny.log" | sed 's/^/    tiers (restore): /' | tee -a "$SUM"
cmp_run fresh_long rest_def_tiny "restored into tiny tiers" 2599
run rest_contig long --prefix-bank "$B" --prefix-readonly --kv-mode contiguous
cmp_run fresh_long rest_contig "restored into --kv-mode contiguous" 2599

# ---- spec on after restore (drafter state stored by a spec run)
for m in dflash2 mtp; do
  rm -rf "$B"
  save "save_spec_$m" long2049 --prefix-bank "$B" --spec "$m"
  run "fresh_spec_$m" long --spec "$m"
  run "rest_spec_$m" long --prefix-bank "$B" --prefix-readonly --spec "$m"
  NOLOGITS=1 cmp_run fresh_long "rest_spec_$m" "restore + --spec $m vs spec-off fresh" 2049
  echo "    acceptance fresh $m: $(grep -o 'accepted-drafts histogram:[ 0-9:]*' "$D/fresh_spec_$m.log")" | tee -a "$SUM"
  echo "    acceptance rest  $m: $(grep -o 'accepted-drafts histogram:[ 0-9:]*' "$D/rest_spec_$m.log")" | tee -a "$SUM"
  # the restored drafter state == the fresh one: with a forced width (the adaptive width depends on wall-clock
  # timings) every draft, hence the acceptance histogram, must match
  run "fresh_specw_$m" long --spec "$m" --spec-widths 2
  run "rest_specw_$m" long --prefix-bank "$B" --prefix-readonly --spec "$m" --spec-widths 2
  ha=$(grep -o 'accepted-drafts histogram:[ 0-9:]*' "$D/fresh_specw_$m.log")
  hb=$(grep -o 'accepted-drafts histogram:[ 0-9:]*' "$D/rest_specw_$m.log")
  if [ -n "$ha" ] && [ "$ha" = "$hb" ] && cmp -s "$D/fresh_specw_$m.tok" "$D/rest_specw_$m.tok"; then
    echo "    restored $m drafter == fresh (forced width 2): drafts/acceptance IDENTICAL ($ha)" | tee -a "$SUM"
  else
    echo "    restored $m drafter vs fresh (forced width 2): DIFFERENT ($ha | $hb)" | tee -a "$SUM"; ok=0
  fi
done
run rest_spec_hyb long --prefix-bank "$B" --prefix-readonly --spec mtp+pld
NOLOGITS=1 cmp_run fresh_long rest_spec_hyb "restore + --spec mtp+pld vs spec-off fresh" 2049

# ---- cap: LRU deletion of whole leaf nodes; a corrupted node is refused
rm -rf "$B"
for o in 0 200 400; do
  splice_ids "$D/long.ids" 0 "$D/long.ids" "$o" "$((o + 2050))" "$D/cap$o.ids"
  save "cap_$o" "cap$o" --prefix-bank "$B" --prefix-bank-cap-gib 0.25
done
echo "    bank after 3 saves (104 MiB each) under a 0.25 GiB cap: $(grep -c '^node' "$B/index.txt") node(s), $(ls "$B"/*.qpb | wc -l) node files, deletions logged: $(grep -h 'cap: deleting' "$D"/cap_*.log | wc -l)" | tee -a "$SUM"
[ "$(ls "$B"/*.qpb | wc -l)" = 2 ] && [ "$(grep -c '^node' "$B/index.txt")" = 2 ] || ok=0
rm -rf "$B"
save save_corrupt long2049 --prefix-bank "$B"
f=$(ls "$B"/*.qpb | head -1)
python3 -c "
f=open('$f','r+b'); f.seek(4096+12345); b=f.read(1); f.seek(4096+12345); f.write(bytes([b[0]^1])); f.close()"
SAFE_TIMEOUT=600 scripts/safe_run.sh "$BIN" --tokens "$D/long.ids" --gen 4 --max-ctx 4096 --prefix-bank "$B" \
  --prefix-readonly > "$D/corrupt.log" 2>&1
rc=$?
if [ $rc != 0 ] && grep -q "hash mismatch" "$D/corrupt.log"; then
  echo "corrupted node (1 bit flipped in the KV section): refused (rc=$rc, $(grep -o 'prefix bank: [a-zA-Z ]*hash mismatch' "$D/corrupt.log" | head -1))" | tee -a "$SUM"
else
  echo "corrupted node: NOT refused (rc=$rc)" | tee -a "$SUM"; ok=0
fi
rm -rf "$B" "$D/cold"
echo "PREFIX GATE $([ $ok = 1 ] && echo PASS || echo FAIL)" | tee -a "$SUM"
