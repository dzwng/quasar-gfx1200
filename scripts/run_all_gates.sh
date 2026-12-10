#!/usr/bin/env bash
# Every Phase-2 gate in sequence (GPU and CPU-reference steps never overlap). Logs: logs/p2/*.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/p2
for s in run_kernel_tests run_chunked_prefill run_paged run_bench run_replay_parity run_gen; do
  echo "##### $s $(date +%T)"
  scripts/$s.sh > "logs/p2/${s}.out" 2>&1
  echo "##### $s done rc=$? $(date +%T)"
done
