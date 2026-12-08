#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
work=$(mktemp -d "${TMPDIR:-/tmp}/q4-txn.XXXXXX")
trap 'rm -f -- "$work/affine.air" "$work/deltanet.air" "$work/sparse_attn.air" "$work/txn.metallib" "$work/txn-test"; rmdir -- "$work"' EXIT
for kernel in affine deltanet sparse_attn; do
    xcrun -sdk macosx metal -fno-fast-math -Wall -Wextra -Werror -c "src/kernels/$kernel.metal" -o "$work/$kernel.air"
done
xcrun -sdk macosx metallib "$work"/{affine,deltanet,sparse_attn}.air -o "$work/txn.metallib"
xcrun -sdk macosx clang -std=c11 -fobjc-arc -O2 -Wall -Wextra -Werror -framework Foundation -framework Metal \
    src/runtime/txn.m src/kernels/{affine,deltanet,sparse_attn}.m phase2/diff/fixture.c src/packfmt/internal.c \
    phase2/tests/txn/test.m -o "$work/txn-test"
"$work/txn-test" "$work/txn.metallib" phase2/fixtures/L03 phase2/oracle/results/L03
