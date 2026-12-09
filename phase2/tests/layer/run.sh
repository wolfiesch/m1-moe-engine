#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=$(mktemp -d); trap 'rm -rf -- "$d"' EXIT
kernels=(affine deltanet sparse_attn hc_engram moe)
air=(); host=()
for k in "${kernels[@]}"; do
  xcrun -sdk macosx metal -std=metal3.2 -fno-fast-math -Wall -Wextra -Werror -c "src/kernels/$k.metal" -o "$d/$k.air"
  air+=("$d/$k.air"); host+=("src/kernels/$k.m")
done
xcrun -sdk macosx metallib "${air[@]}" -o "$d/layer.metallib"
clang -fobjc-arc -O2 -Wall -Wextra -Werror -framework Foundation -framework Metal "${host[@]}" src/layer.m src/engram.c src/packfmt/{packfmt,internal}.c phase2/diff/fixture.c phase2/tests/layer/check.m -o "$d/layer" -lz
MTL_DEBUG_LAYER=1 "$d/layer" "$d/layer.metallib"
