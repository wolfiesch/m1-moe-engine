#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=$(mktemp -d "${TMPDIR:-/tmp}/m1moe-taps.XXXXXXXX"); trap 'rm -r -- "$d"' EXIT
kernels=(affine deltanet sparse_attn hc_engram moe)
air=(); host=()
for k in "${kernels[@]}"; do
  xcrun -sdk macosx metal -std=metal3.0 -fno-fast-math -Wall -Wextra -Werror -c "src/kernels/$k.metal" -o "$d/$k.air"
  air+=("$d/$k.air"); host+=("src/kernels/$k.m")
done
xcrun -sdk macosx metallib "${air[@]}" -o "$d/taps.metallib"
clang -fobjc-arc -O2 -Wall -Wextra -Werror -framework Foundation -framework Metal \
  "${host[@]}" src/runtime/{bind,edges,txn}.m src/layer.m src/engram.c src/packfmt/{packfmt,internal,bitplanes}.c src/cache/{slab.m,bitcache.m,budget.c} \
  phase2/diff/fixture.c phase2/tests/dflash2_taps/check.m -o "$d/check" -lz
MTL_DEBUG_LAYER=1 "$d/check" "$d/taps.metallib"
