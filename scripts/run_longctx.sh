#!/usr/bin/env bash
# Extra (beyond the Phase-1 gate): context > 2048 tokens so the QSA top-512 block selection is active
# (positions >= 2051 have > 512 complete blocks). Prompt = first PROMPT_LEN tokens of the Apache-2.0
# license text shipped with the model (LICENSE.upstream). Compares positions >= DUMP_FROM + greedy tokens.
set -uo pipefail
cd "$(dirname "$0")/.."
D=logs/longctx
mkdir -p "$D"
PROMPT_LEN="${PROMPT_LEN:-2200}"
GEN="${GEN:-24}"
DUMP_FROM="${DUMP_FROM:-2120}"
M="${MODEL:-/home/zwng/Documents/Models/qwen4-35b-a3b/uncens--dealignai--nvfp4}"
python3 scripts/tok.py encode "$(cat "$M/LICENSE.upstream")" --out "$D/license.ids" > /dev/null
python3 -c "
ids=open('$D/license.ids').read().split()[:$PROMPT_LEN]
open('$D/long.prompt.ids','w').write(' '.join(ids)+'\n')"
python3 ref/run_ref.py --tokens "$D/long.prompt.ids" --gen "$GEN" --dump "$D/ref_long.qdmp" --dump-from "$DUMP_FROM" \
  --out-tokens "$D/long.seq.ids" --json-out "$D/ref_long.json" > "$D/ref_long.log" 2>&1
SAFE_TIMEOUT=3000 scripts/safe_run.sh ./build/quasar --tokens "$D/long.seq.ids" --dump-layers "$D/eng_long.qdmp" \
  --dump-from "$DUMP_FROM" --max-ctx 4096 > "$D/eng_tf_long.log" 2>&1
SAFE_TIMEOUT=3000 scripts/safe_run.sh ./build/quasar --tokens "$D/long.prompt.ids" --gen "$GEN" --max-ctx 4096 \
  > "$D/eng_gen_long.log" 2>&1
python3 ref/compare.py "$D/ref_long.qdmp" "$D/eng_long.qdmp" --json "$D/cmp_long.json" --label long > "$D/cmp_long.log" 2>&1
python3 ref/greedy_cmp.py "$D/ref_long.json" "$D/eng_gen_long.log" --label long > "$D/greedy_long.log" 2>&1
grep -E "GATE|min cos|top-1|positions" "$D/cmp_long.log"
cat "$D/greedy_long.log"
grep -E "generated text|total" "$D/ref_long.log"
grep -E "prompt .* tok in|VRAM device used at end|finite" "$D/eng_gen_long.log"
