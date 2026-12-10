#!/usr/bin/env bash
# Gate 3b: chunked prefill == token-by-token (bitwise) on a prompt > 2048 tokens (top-512 selection active):
# logits (last prompt position + every generated position) and the full state after the prompt and at the
# end (GDN FP32 states, conv states, PLE state, every committed KV unit, indexer block keys, frontier).
set -uo pipefail
cd "$(dirname "$0")/.."
D=logs/p2/chunked; mkdir -p "$D"
N="${PROMPT_LEN:-2600}"
scripts/long_prompt.sh "$N" "$D/prompt.ids"
for C in 1 512 7 64; do
  SAFE_TIMEOUT=2400 scripts/safe_run.sh ./build/quasar --tokens "$D/prompt.ids" --gen 16 --no-stop --max-ctx 4096 \
    --prefill-chunk $C --dump-logits "$D/c$C.qlog" --dump-state-prefill "$D/c$C.pstate" --dump-state "$D/c$C.state" \
    > "$D/c$C.log" 2>&1
  grep -E "prompt .* tok in" "$D/c$C.log" | sed "s/^/[chunk $C] /"
done
ok=1
for C in 512 7 64; do
  for x in qlog pstate state; do
    if cmp -s "$D/c1.$x" "$D/c$C.$x"; then echo "chunk $C vs token-by-token: $x IDENTICAL ($(stat -c %s "$D/c$C.$x") bytes)"
    else echo "chunk $C vs token-by-token: $x DIFFERENT"; ok=0; fi
  done
done
echo "CHUNKED-PREFILL GATE $([ $ok = 1 ] && echo PASS || echo FAIL)"
rm -f "$D"/*.pstate "$D"/*.state
