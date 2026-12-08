#!/bin/sh
set -eu
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != "--compile-only" ]; }; then
    printf 'usage: %s [--compile-only]\n' "$0" >&2
    exit 2
fi
cd "$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)"
build=$(mktemp -d "${TMPDIR:-/tmp}/m1moe-edges.XXXXXXXX")
trap 'rm -r -- "$build"' EXIT
xcrun -sdk macosx metal -c -fno-fast-math src/kernels/affine.metal -o "$build/affine.air"
xcrun -sdk macosx metal -c -fno-fast-math src/kernels/hc_engram.metal -o "$build/hc.air"
xcrun -sdk macosx metal -c -fno-fast-math src/runtime/edges.metal -o "$build/edges.air"
xcrun -sdk macosx metallib "$build/affine.air" "$build/hc.air" "$build/edges.air" -o "$build/edges.metallib"
clang -O2 -Wall -Wextra -Werror -fobjc-arc -o "$build/check" \
    phase2/tests/edges/check.m src/runtime/edges.m src/kernels/hc_engram.m src/kernels/affine.m \
    src/engram.c src/packfmt/packfmt.c src/packfmt/internal.c phase2/diff/fixture.c \
    -framework Foundation -framework Metal -lz
[ "$#" -eq 0 ] || exit 0
python3 -B phase2/tests/edges/make_packs.py "$build"
"$build/check" "$build/edges.metallib" "$build/real" "$build/logits"
