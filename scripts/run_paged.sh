#!/usr/bin/env bash
# Gate 3c: paged == contiguous, logits of every generated position (bitwise), >= 64 generated tokens after a
# >= 6K prompt, tiers forced tiny so hot eviction, warm overflow (-> cold file) and cold reads all occur.
set -uo pipefail
cd "$(dirname "$0")/.."
D=logs/p2/paged; mkdir -p "$D/cold"
N="${PROMPT_LEN:-6200}"; GEN="${GEN:-80}"
scripts/long_prompt.sh "$N" "$D/prompt.ids"
COMMON=(--tokens "$D/prompt.ids" --gen "$GEN" --no-stop --max-ctx 8192)
SAFE_TIMEOUT=3000 scripts/safe_run.sh ./build/quasar "${COMMON[@]}" --kv-mode contiguous --dump-logits "$D/contig.qlog" \
  > "$D/contig.log" 2>&1
SAFE_TIMEOUT=3000 scripts/safe_run.sh ./build/quasar "${COMMON[@]}" --kv-mode paged --kv-hot-blocks 1536 \
  --kv-warm-blocks 4096 --kv-cold-dir "$D/cold" --dump-logits "$D/tiny.qlog" > "$D/tiny.log" 2>&1
SAFE_TIMEOUT=3000 scripts/safe_run.sh ./build/quasar "${COMMON[@]}" --kv-mode paged --dump-logits "$D/default.qlog" \
  > "$D/default.log" 2>&1
for f in contig tiny default; do echo "== $f"; grep -E "KV |prompt .* tok in|kv:|finite" "$D/$f.log"; done
ok=1
for f in tiny default; do
  if cmp -s "$D/contig.qlog" "$D/$f.qlog"; then
    echo "paged($f) vs contiguous: logits IDENTICAL ($(( ($(stat -c %s "$D/$f.qlog") - 16) / (4 + 4 * 248320) )) positions)"
  else echo "paged($f) vs contiguous: logits DIFFERENT"; ok=0; fi
done
grep -q "generated ids" "$D/tiny.log" && diff <(grep "generated ids" "$D/contig.log") <(grep "generated ids" "$D/tiny.log") \
  > /dev/null && echo "generated tokens identical" || { echo "generated tokens differ"; ok=0; }
echo "PAGED GATE $([ $ok = 1 ] && echo PASS || echo FAIL)"
rm -f "$D"/*.qlog
