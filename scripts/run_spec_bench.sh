#!/usr/bin/env bash
# Phase-4/5 benchmark: decode tok/s for each --spec mode on short chat prompts (prose, code, cybersecurity
# explanation, copy-heavy rewrite), GEN tokens (--no-stop, T=0), adaptive draft width. Each spec run's output is
# also compared with spec-off (tokens). Optional 64K row (LONG=1): the Phase-4 64K chat prompt, whose first
# (len - 4096) tokens come from the prefix bank (saved once), so each mode prefills only the 4096-token suffix
# (enough to rebuild the drafters' windows from scratch: no drafter state is restored).
# Output: $D/<mode>_<prompt>.log, summary $D/summary.log (one line per run).
#   D=logs/p5/bench  BIN=build/quasar  GEN=256  MODES="off dflash2 mtp pld dflash2+pld mtp+pld"
#   PROMPTS="prose code cyber copy"  EXTRA=""  LONG=0  P4ROWS=0 (Phase-4 worst-case/forced-width rows)
set -uo pipefail
cd "$(dirname "$0")/.."
D="${D:-logs/p5/bench}"; mkdir -p "$D"
BIN="${BIN:-build/quasar}"
SUM="$D/summary.log"; : > "$SUM"
GEN="${GEN:-256}"
EXTRA="${EXTRA:-}"
MODES="${MODES:-off dflash2 mtp pld dflash2+pld mtp+pld}"
cp logs/parity/prose.prompt.ids "$D/prose.ids"
cp logs/parity/code.prompt.ids "$D/code.ids"
cp logs/p5/prompts/copy.ids "$D/copy.ids"
[ -f "$D/cyber.ids" ] || cp logs/p4/bench/cyber.ids "$D/cyber.ids" 2>/dev/null || python3 scripts/tok.py chat \
  "Explain how a SQL injection attack works, why parameterised queries prevent it, and how to detect attempts in web server logs." \
  --out "$D/cyber.ids" > /dev/null
echo "[spec_bench] $(date) bin=$BIN gen=$GEN extra=$EXTRA" | tee -a "$SUM"
gpu_temp() { rocm-smi -d 0 --showtemp --json 2>/dev/null \
  | jq -r '[.. | objects | to_entries[] | select(.key | test("Temperature.*\\(C\\)")) | (.value | tonumber?)] | max // 0' | cut -d. -f1; }
run() {  # name prompt maxctx flags...
  local n=$1 p=$2 mc=$3; shift 3
  for _ in $(seq 30); do [ "$(gpu_temp)" -lt "${COOL_C:-70}" ] && break; sleep 10; done
  SAFE_TIMEOUT=3600 scripts/safe_run.sh "$BIN" --tokens "$D/$p.ids" --gen "$GEN" --no-stop --max-ctx "$mc" \
    --out-tokens "$D/${n}_$p.tok" $EXTRA "$@" > "$D/${n}_$p.log" 2>&1
  local rc=$? same=""
  [ "$n" != off ] && { cmp -s "$D/off_$p.tok" "$D/${n}_$p.tok" && same="tokens==off" || same="TOKENS-DIFFER"; }
  local l="$D/${n}_$p.log"
  echo "$n $p rc=$rc $same $(grep -o 'decode_tps=[0-9.]*\|dec_misses_per_tok=[0-9.]*\|vram_peak_gib=[0-9.]*\|rss_gib=[0-9.]*' "$l" | tr '\n' ' ')$(grep -o 'mean emitted/step [0-9.]*\|ms/step: draft [0-9.]* verify [0-9.]* rollback [0-9.]* sample [0-9.]*' "$l" | tr '\n' ' ')" | tee -a "$SUM"
  grep -h "accepted-drafts histogram\|^\[pld\]\|cycles:" "$l" | sed 's/^/    /' | tee -a "$SUM"
}
for p in ${PROMPTS:-prose code cyber copy}; do
  for m in $MODES; do run "$m" "$p" 4096 --spec "$m"; done
done
if [ "${P4ROWS:-0}" = 1 ]; then
  run dflash2_bad code 4096 --spec dflash2 --spec-debug-corrupt 1.0
  run dflash2_w7 code 4096 --spec dflash2 --spec-widths 7
  run mtp_w3 code 4096 --spec mtp --spec-widths 3
fi
if [ "${LONG:-0}" = 1 ]; then
  # 64K chat: the Phase-4 prompt (logs/p4/ctx64k_chat/chat64k.ids, 63,039 tokens: licence / README / Python
  # sources in one chat turn asking for a technical explanation), prefix banked
  [ -f "$D/long64k.ids" ] || cp logs/p4/ctx64k_chat/chat64k.ids "$D/long64k.ids"
  NL=$(wc -w < "$D/long64k.ids")
  CP=$(( (NL - 4096) ))
  BK="${BANK64:-prefix_bank/bench64k}"
  echo "[spec_bench] 64K prompt: $NL tokens, banked prefix $CP" | tee -a "$SUM"
  [ -d "$BK" ] || SAFE_TIMEOUT=3600 scripts/safe_run.sh "$BIN" --tokens "$D/long64k.ids" --gen 1 --max-ctx 69632 \
    --prefix-bank "$BK" --prefix-save "$CP" > "$D/save64k.log" 2>&1
  grep -h "\[bank\] checkpoint" "$D/save64k.log" | sed 's/^/    /' | tee -a "$SUM"
  for m in $MODES; do run "$m" long64k 69632 --spec "$m" --prefix-bank "$BK" --prefix-readonly; done
fi
