#!/usr/bin/env bash
# long_prompt.sh N OUT : first N tokens of a long plain-text document built from the model directory's text files
# (Apache-2.0 license, README, the HF processing/tokenization sources), for the long-context gates.
set -euo pipefail
cd "$(dirname "$0")/.."
N="$1"; OUT="$2"
M="${MODEL:-/home/zwng/Documents/Models/qwen4-35b-a3b/uncens--dealignai--nvfp4}"
TMP="$(dirname "$OUT")/.long_src.ids"
python3 scripts/tok.py encode "$(cat "$M/LICENSE.upstream" "$M/README.md" "$M/processing_qwen4.py" \
  "$M/tokenization_qwen4.py" "$M/encoding_qwen4.py")" --out "$TMP" > /dev/null
python3 -c "
import sys
ids=open('$TMP').read().split()
if len(ids) < $N: sys.exit(f'only {len(ids)} tokens available')
open('$OUT','w').write(' '.join(ids[:$N])+'\n')"
rm -f "$TMP"
