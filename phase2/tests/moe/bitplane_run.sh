#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)
cd -- "$root"
mode=${1:-test}
if [[ $# -gt 1 || ( "$mode" != build && "$mode" != pack && "$mode" != test ) ]]; then
    printf 'usage: %s [build | pack | test]\n' "$0" >&2
    exit 2
fi

build=$(mktemp -d /tmp/m1moe-bitplane.XXXXXX)
trap 'rm -f -- "$build/"{moe.air,moe.metallib,bitplane-test}; rmdir -- "$build"' EXIT
xcrun -sdk macosx clang -std=c11 -O3 -fobjc-arc -Wall -Wextra -Werror \
    -framework Foundation -framework Metal src/kernels/moe.m phase2/tests/moe/bitplane_test.m \
    phase2/diff/fixture.c src/packfmt/internal.c -o "$build/bitplane-test"
if [[ "$mode" == pack ]]; then
    "$build/bitplane-test" pack phase2/fixtures/L00
    exit 0
fi
xcrun -sdk macosx metal -std=metal3.0 -O3 -fno-fast-math -Wall -Wextra -Werror -c src/kernels/moe.metal -o "$build/moe.air"
xcrun -sdk macosx metallib "$build/moe.air" -o "$build/moe.metallib"
if [[ "$mode" == test ]]; then
    MTL_DEBUG_LAYER=1 "$build/bitplane-test" "$build/moe.metallib" phase2/fixtures/L00 phase2/oracle/results/L00
fi
