#!/bin/bash
# Build and run the slab prefetch policy test locally (no pack, no engine).
set -euo pipefail
cd "$(dirname "$0")/../../.."
out=$(mktemp -d); trap 'rm -rf -- "$out"' EXIT
xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE= -fobjc-arc -O1 -g -Wall -Wextra -Werror \
    -iquote src/cache -iquote src/packfmt -framework Foundation -framework Metal -lz \
    phase2/tests/cache_prefetch/slab_prefetch_test.m src/packfmt/{internal,packfmt,bitplanes}.c src/cache/budget.c -o "$out/slab_prefetch_test"
"$out/slab_prefetch_test"
