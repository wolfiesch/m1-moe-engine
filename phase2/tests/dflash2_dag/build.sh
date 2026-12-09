#!/bin/bash
# Builds and runs the host-only DFlash2 tests (dependency scheduler, greedy walk); no Metal device.
#   bash phase2/tests/dflash2_dag/build.sh NEW_OUTPUT_DIRECTORY
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ $# != 1 || -e $1 ]]; then printf 'usage: bash phase2/tests/dflash2_dag/build.sh NEW_OUTPUT_DIRECTORY\n' >&2; exit 2; fi
mkdir -p "$1"; out=$(cd "$1" && pwd -P)
for t in test_dag test_walk; do
    xcrun -sdk macosx clang -std=c11 -O2 -Wall -Wextra -Werror -Isrc/draft phase2/tests/dflash2_dag/$t.c -lm -o "$out/$t"
    "$out/$t"
done
