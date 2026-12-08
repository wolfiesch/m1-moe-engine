#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
work=$(mktemp -d)
trap 'rm -f "$work/affine.air" "$work/sparse_attn.air" "$work/sparse_attn.metallib" "$work/sparse_attn_test"; rmdir "$work"' EXIT
xcrun -sdk macosx metal -fno-fast-math -c src/kernels/affine.metal -o "$work/affine.air"
xcrun -sdk macosx metal -fno-fast-math -c src/kernels/sparse_attn.metal -o "$work/sparse_attn.air"
xcrun -sdk macosx metallib "$work/affine.air" "$work/sparse_attn.air" -o "$work/sparse_attn.metallib"
xcrun -sdk macosx clang -fobjc-arc -O2 -Wall -Wextra -Werror \
    -framework Foundation -framework Metal \
    src/kernels/{affine,sparse_attn}.m phase2/tests/sparse_attn/test.m \
    phase2/diff/fixture.c src/packfmt/internal.c -o "$work/sparse_attn_test"
"$work/sparse_attn_test" "$work/sparse_attn.metallib" \
    phase2/fixtures/L03 phase2/oracle/results/L03
