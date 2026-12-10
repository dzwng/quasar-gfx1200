#!/usr/bin/env bash
# Configure + build (Release, hipcc, gfx1200). Output goes to logs/build.log; prints the tail only.
set -euo pipefail
cd "$(dirname "$0")/.."
B="${BUILD_DIR:-build}"   # Phase 5: BUILD_DIR=build_dev builds a second tree while a gate runs the main binary
mkdir -p logs "$B"
GEN="Unix Makefiles"
command -v ninja >/dev/null 2>&1 && GEN="Ninja"
{
  cmake -S . -B "$B" -G "$GEN" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=hipcc
  cmake --build "$B" -j 4
} > "logs/build_$B.log" 2>&1 || { grep -i -E "error" "logs/build_$B.log" | head -n 40; tail -n 20 "logs/build_$B.log"; exit 1; }
tail -n 3 "logs/build_$B.log"
