#!/usr/bin/env bash
# Gate 3a: bitwise multi-row == single-row for every kernel class, NVFP4/FP64 cross-checks,
# paged-vs-contiguous KvStore staging with tiny tiers; plus the indexer selection test vs the Python rule.
set -uo pipefail
cd "$(dirname "$0")/.."
D=logs/p2; mkdir -p "$D/kvcold_test" logs/kerneltest
SAFE_TIMEOUT=1200 scripts/safe_run.sh ./build/kernel_tests "$D/kvcold_test" > "$D/kernel_tests.log" 2>&1
echo "kernel_tests rc=$?"
grep -E "FAIL|kernel_tests:" "$D/kernel_tests.log"
SAFE_TIMEOUT=600 scripts/safe_run.sh ./build/select_test logs/kerneltest/select.bin > "$D/select.log" 2>&1
python3 ref/test_select.py logs/kerneltest/select.bin > "$D/select_py.log" 2>&1
grep -E "^select:|memguard" "$D/select_py.log"
