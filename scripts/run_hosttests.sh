#!/usr/bin/env bash
# Host-only loader checks vs the Python reference (no GPU): safetensors header, PLE ids + rows
# (io_uring and pread, byte-identical to ref), expert record packer. Log: logs/hosttest/hosttests.log
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/hosttest
OUT=logs/hosttest/hosttests.log
: > "$OUT"
fails=0
TOK=logs/hosttest/ple_tokens.ids
if [ ! -f "$TOK" ]; then  # prose + EOS-separated segments + edge ids (0, 248319)
  python3 scripts/tok.py encode "It was the best of times, it was the worst of times, it was the age of wisdom." --out logs/hosttest/a.ids >/dev/null
  python3 -c "
a=open('logs/hosttest/a.ids').read().split()
seq=a[:10]+['248044']+a[10:14]+['248044','248044']+a[14:18]+['248044','7','248044']+a[:8]+['0','248319','248046']
open('$TOK','w').write(' '.join(seq)+'\n')"
fi
./build/hosttest header >> "$OUT" 2>&1 || fails=$((fails+1))
for be in uring pread; do
  ./build/hosttest ple "$TOK" logs/hosttest/ple_$be.bin $be >> "$OUT" 2>&1 || fails=$((fails+1))
  python3 ref/test_host.py ple "$TOK" logs/hosttest/ple_$be.bin >> "$OUT" 2>&1 || fails=$((fails+1))
done
for le in "0 0" "3 77" "17 200" "39 255"; do
  set -- $le
  ./build/hosttest pack $1 $2 logs/hosttest/pack.bin >> "$OUT" 2>&1 || fails=$((fails+1))
  python3 ref/test_host.py pack $1 $2 logs/hosttest/pack.bin >> "$OUT" 2>&1 || fails=$((fails+1))
done
grep -E "PASS|FAIL|backend|shards" "$OUT"
echo "host tests: $fails failure(s)"
exit $fails
