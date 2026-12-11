#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
build_only=0
if [ "${1:-}" = "--build-only" ]; then
    build_only=1
    shift
fi
if [ "$#" -ne 0 ] && [ "$#" -ne 2 ]; then
    printf 'Usage: %s [--build-only] [L00-fixture-dir L00-packed-oracle-dir]\n' "$0" >&2
    exit 2
fi
weights=${1:-$root/phase2/fixtures/L00}
oracle=${2:-$root/phase2/oracle/results/L00}
build=$(mktemp -d "${TMPDIR:-/tmp}/q4-deltanet.XXXXXX")
cleanup() {
    rm -f -- "$build/deltanet.air" "$build/affine.air" "$build/deltanet.metallib" "$build/test-deltanet"
    rmdir -- "$build"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
src=$root/src/kernels
for kernel in deltanet affine; do
    xcrun metal -Wall -Wextra -Werror -fno-fast-math -c "$src/$kernel.metal" -o "$build/$kernel.air"
done
xcrun metallib "$build/deltanet.air" "$build/affine.air" -o "$build/deltanet.metallib"
xcrun clang -std=c11 -O2 -Wall -Wextra -Werror -fobjc-arc \
    -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework Accelerate \
    -o "$build/test-deltanet" \
    "$root/phase2/tests/deltanet/test.m" "$src/deltanet.m" "$src/affine.m" "$src/dense_affine.m" \
    "$root/src/runtime/cpu_assist.m" "$root/src/runtime/cpu_z.m" \
    "$root/phase2/diff/fixture.c" "$root/src/packfmt/internal.c"
if [ "$build_only" -eq 1 ]; then exit 0; fi
"$build/test-deltanet" "$build/deltanet.metallib" "$weights" "$oracle"
