#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)
cd -- "$root"
if [[ $# -gt 1 ]]; then
    printf 'usage: %s [frozen-pack-directory]\n' "$0" >&2
    exit 2
fi
base=${1:-"$HOME/m1moe/models/8efc6d133ee4afebcfb5b526ab2cf6c7"}
tests=phase2/tests/moe
build=$(mktemp -d /tmp/m1moe-air-shader.XXXXXX)
trap 'rm -f -- "$build/"*; rmdir -- "$build"' EXIT

uv run --offline --no-project --with numpy python -B "$tests/air_oracle.py" "$build" "$base"
for variant in optimized scalar-control bench-stages; do
    common=()
    metal=()
    case "$variant" in
        scalar-control) metal+=(-DM1MOE_MOE_CHAIN_SCALAR_CONTROL) ;;
        bench-stages) common+=(-DM1MOE_MOE_BENCH_STAGES) ;;
    esac
    printf 'Metal variant: %s\n' "$variant"
    xcrun -sdk macosx clang -std=c11 -O3 -fobjc-arc -Wall -Wextra -Werror \
        ${common[@]+"${common[@]}"} -framework Foundation -framework Metal \
        src/kernels/moe.m "$tests/air_test.m" -o "$build/air-test"
    xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -Wall -Wextra -Werror -DM1MOE_MOE_TEST_SPLIT \
        ${common[@]+"${common[@]}"} ${metal[@]+"${metal[@]}"} -c src/kernels/moe.metal -o "$build/moe.air"
    xcrun -sdk macosx metallib "$build/moe.air" -o "$build/moe.metallib"
    MTL_DEBUG_LAYER=1 "$build/air-test" "$build/moe.metallib" "$build"
done
