#!/usr/bin/env bash
# Wide (GEMM-attended) prefill tiles against the per-row kernel path, on L03 weights.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
work=$(mktemp -d)
trap 'rm -f "$work/affine.air" "$work/affine_mma.air" "$work/sparse_attn.air" "$work/wide.metallib" "$work/wide_test"; rmdir "$work"' EXIT
for k in affine affine_mma sparse_attn; do
    xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c src/kernels/$k.metal -o "$work/$k.air"
done
xcrun -sdk macosx metallib "$work"/{affine,affine_mma,sparse_attn}.air -o "$work/wide.metallib"
xcrun -sdk macosx clang -fobjc-arc -O2 -Wall -Wextra -Werror \
    -framework Foundation -framework Metal -framework MetalPerformanceShaders \
    src/kernels/{affine,sparse_attn,dense_affine}.m phase2/tests/sparse_attn/wide_test.m \
    phase2/diff/fixture.c src/packfmt/internal.c -iquote src/kernels -I . -o "$work/wide_test"
"$work/wide_test" "$work/wide.metallib" phase2/fixtures/L03
