#!/bin/sh
set -eu
cd "$(CDPATH='' cd -- "$(dirname -- "$0")/../../.." && pwd)"
build=$(mktemp -d "${TMPDIR:-/tmp}/m1moe-hc.XXXXXXXX")
trap 'rm -r -- "$build"' EXIT
for kernel in affine hc_engram; do
    xcrun -sdk macosx metal -c -fno-fast-math "src/kernels/$kernel.metal" -o "$build/$kernel.air"
done
xcrun -sdk macosx metallib "$build/affine.air" "$build/hc_engram.air" -o "$build/hc_engram.metallib"
clang -O2 -Wall -Wextra -Werror -fobjc-arc -o "$build/check" \
    phase2/tests/hc_engram/check.m src/kernels/hc_engram.m src/kernels/affine.m \
    src/engram.c src/packfmt/packfmt.c src/packfmt/internal.c phase2/diff/fixture.c phase2/diff/diff.c \
    -framework Foundation -framework Metal -lz
python3 -B phase2/tests/hc_engram/make_edge_pack.py "$build/pack"
"$build/check" "$build/hc_engram.metallib" "$build/pack"
