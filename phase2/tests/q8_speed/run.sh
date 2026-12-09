#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
mode=${1:-parity}
d=$(mktemp -d "${TMPDIR:-/tmp}/q8-speed.XXXXXX")
trap 'rm -rf -- "$d"' EXIT
for k in affine deltanet sparse_attn hc_engram; do
    if [[ $k == affine ]]; then
        xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -Wall -Wextra -Werror -DM1MOE_PACKED_AFFINE -c "src/kernels/$k.metal" -o "$d/$k.air"
    else
        xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -Wall -Wextra -Werror -c "src/kernels/$k.metal" -o "$d/$k.air"
    fi
done
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -Wall -Wextra -Werror -c src/kernels/affine_mma.metal -o "$d/affine_mma.air"
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -Wall -Wextra -Werror -c src/runtime/edges.metal -o "$d/edges.air"
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -Wall -Wextra -Werror -c src/draft/dflash2.metal -o "$d/dflash2.air"
xcrun -sdk macosx metallib "$d"/*.air -o "$d/q8.metallib"
xcrun -sdk macosx clang -std=c11 -fobjc-arc -O2 -Wall -Wextra -Werror -framework Foundation -framework Metal \
    src/kernels/{affine,deltanet,sparse_attn,hc_engram}.m phase2/tests/q8_speed/check_q8.m -o "$d/check_q8"
if [[ $mode == --bench ]]; then
    "$d/check_q8" "$d/q8.metallib" --bench
else
    MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 "$d/check_q8" "$d/q8.metallib"
fi
