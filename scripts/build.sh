#!/usr/bin/env bash
# Configure + build (Release, hipcc, gfx1200). Output goes to logs/build.log; prints the tail only.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs build
GEN="Unix Makefiles"
command -v ninja >/dev/null 2>&1 && GEN="Ninja"
{
  cmake -S . -B build -G "$GEN" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=hipcc
  cmake --build build -j "$(nproc)"
} > logs/build.log 2>&1 || { grep -i -E "error" logs/build.log | head -n 40; tail -n 20 logs/build.log; exit 1; }
tail -n 3 logs/build.log
