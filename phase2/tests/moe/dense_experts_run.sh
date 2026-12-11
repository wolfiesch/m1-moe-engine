#!/usr/bin/env bash
# Dense FP16 routed experts of the streaming prefill against the grouped tile path, on L03 weights.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
work=$(mktemp -d)
trap 'rm -f "$work/moe.air" "$work/moe.metallib" "$work/dense_experts_test"; rmdir "$work"' EXIT
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -Wall -Wextra -Werror -c src/kernels/moe.metal -o "$work/moe.air"
xcrun -sdk macosx metallib "$work/moe.air" -o "$work/moe.metallib"
xcrun -sdk macosx clang -fobjc-arc -O2 -Wall -Wextra -Werror \
    -framework Foundation -framework Metal -framework MetalPerformanceShaders \
    src/kernels/{moe,dense_experts}.m phase2/tests/moe/dense_experts_test.m \
    phase2/diff/fixture.c src/packfmt/internal.c -iquote src/kernels -I . -o "$work/dense_experts_test"
MTL_DEBUG_LAYER=1 "$work/dense_experts_test" "$work/moe.metallib" phase2/fixtures/L03
