#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --build-only ) ]]; then
    printf 'Usage: %s [--build-only]\n' "$0" >&2
    exit 2
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/q4-affine-selector.XXXXXX")
trap 'rm -f -- "$work/affine.air" "$work/affine.metallib" "$work/selector"; rmdir -- "$work"' EXIT
xcrun -sdk macosx metal -std=metal3.2 -fno-fast-math -O3 -Wall -Wextra -Werror -c src/kernels/affine.metal -o "$work/affine.air"
xcrun -sdk macosx metallib "$work/affine.air" -o "$work/affine.metallib"
xcrun -sdk macosx clang -std=c11 -fobjc-arc -O2 -Wall -Wextra -Werror -framework Foundation -framework Metal \
    src/kernels/affine.m phase2/tests/batched_affine/selector.m -o "$work/selector"
if [[ $# -eq 0 ]]; then
    "$work/selector" "$work/affine.metallib"
fi
