#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)
cd -- "$root"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/m1moe-bitplane-io.XXXXXXXX")
trap 'rm -r -- "$tmp"' EXIT
uv run --offline --no-project --with numpy python -B phase2/tests/bitplane_io/stage.py "$root" "$tmp"
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c src/kernels/moe.metal -o "$tmp/moe.air"
xcrun -sdk macosx metallib "$tmp/moe.air" -o "$tmp/moe.metallib"
xcrun -sdk macosx clang -std=c11 -O2 -Wall -Wextra -Werror -fobjc-arc \
    src/kernels/moe.m src/cache/{bitcache,slab}.m src/cache/budget.c \
    src/packfmt/{bitplanes,packfmt,internal}.c phase2/diff/fixture.c phase2/tests/bitplane_io/check.m \
    -framework Foundation -framework Metal -lz -o "$tmp/check"
MTL_DEBUG_LAYER=1 "$tmp/check" "$tmp/moe.metallib" "$tmp/base" "$tmp/split" \
    phase2/fixtures/L00 phase2/oracle/results/L00
