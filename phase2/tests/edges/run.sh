#!/bin/sh
set -eu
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
python3 -B phase2/tests/edges/make_packs.py "$build"
"$build/check" "$build/edges.metallib" "$build/real" "$build/logits"
