#!/bin/bash
# Build the real DFlash2 + target speculative driver (needs the staged pack and DFlash2 weights to RUN, not to build).
#   bash phase2/tests/dflash2_decode/build_full.sh NEW_OUTPUT_DIRECTORY [--packed-affine]
# Optional packed projections reassociate FP32 dot products. Omit for scalar-order FP32.
# Output: dflash2_run, decoder.metallib (trunk kernels + edges + dflash2.metal), config.json, prompt_tokens.json,
# generation_config.json. It does not touch the repo's other build outputs.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ $# -lt 1 || $# -gt 2 || -e $1 || ( $# == 2 && $2 != --packed-affine ) ]]; then
    printf 'usage: bash phase2/tests/dflash2_decode/build_full.sh NEW_OUTPUT_DIRECTORY [--packed-affine]\n' >&2
    exit 2
fi
mkdir -p "$1"; out=$(cd "$1" && pwd -P)
d=$(mktemp -d); trap 'rm -rf -- "$d"' EXIT
kernels=(affine deltanet sparse_attn hc_engram moe)
air=(); host=()
for k in "${kernels[@]}"; do
    host+=("src/kernels/$k.m")
    if [[ $k == affine && ${2:-} == --packed-affine ]]; then
        xcrun -sdk macosx metal -std=metal3.0 -O3 -fno-fast-math -DM1MOE_PACKED_AFFINE -c "src/kernels/$k.metal" -o "$d/$k.air"
    else
        xcrun -sdk macosx metal -std=metal3.0 -O3 -fno-fast-math -c "src/kernels/$k.metal" -o "$d/$k.air"
    fi
    air+=("$d/$k.air")
done
xcrun -sdk macosx metal -std=metal3.0 -O3 -fno-fast-math -c src/runtime/edges.metal -o "$d/edges.air"
xcrun -sdk macosx metal -std=metal3.0 -O3 -fno-fast-math -c src/draft/dflash2.metal -o "$d/dflash2.air"
xcrun -sdk macosx metallib "${air[@]}" "$d/edges.air" "$d/dflash2.air" -o "$out/decoder.metallib"
cp phase2/fixtures/common/config.json phase2/fixtures/common/prompt_tokens.json phase2/fixtures/common/generation_config.json "$out/"
sources=("${host[@]}" src/runtime/{decoder,bind,edges,txn,mtp_decode,dflash2_decode}.m src/draft/dflash2.m src/draft/dflash2_weights.m src/draft/spec_{verify,state,loop}.c
         src/layer.m src/engram.c src/packfmt/{internal,packfmt,bitplanes}.c src/cache/{slab.m,bitcache.m,budget.c})
objects=()
for src in "${sources[@]}"; do
    obj="$d/${src//\//_}.o"; objects+=("$obj")
    xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE= -fobjc-arc -O2 -Wall -Wextra -Werror -c "$src" -o "$obj"
done
xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE -fobjc-arc -O2 -Wall -Wextra -Werror -framework Foundation -framework Metal -lz -lm \
    "${objects[@]}" phase2/tests/dflash2_decode/dflash2_run.m -o "$out/dflash2_run"
