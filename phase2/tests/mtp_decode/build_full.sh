#!/bin/bash
# Build the real MTP + target speculative driver (needs the staged pack and MTP weights to RUN, not to build).
#   bash phase2/tests/mtp_decode/build_full.sh NEW_OUTPUT_DIRECTORY
# Output: mtp_run, decoder.metallib (trunk kernels + edges + mtp.metal), config.json, prompt_tokens.json,
# generation_config.json. It does not touch the repo's other build outputs.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ $# != 1 || -e $1 ]]; then printf 'usage: bash phase2/tests/mtp_decode/build_full.sh NEW_OUTPUT_DIRECTORY\n' >&2; exit 2; fi
mkdir -p "$1"; out=$(cd "$1" && pwd -P)
d=$(mktemp -d); trap 'rm -rf -- "$d"' EXIT
kernels=(affine deltanet sparse_attn hc_engram moe)
air=(); host=()
for k in "${kernels[@]}"; do
    host+=("src/kernels/$k.m")
    xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c "src/kernels/$k.metal" -o "$d/$k.air"
    air+=("$d/$k.air")
done
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c src/runtime/edges.metal -o "$d/edges.air"
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c src/draft/mtp.metal -o "$d/mtp.air"
xcrun -sdk macosx metallib "${air[@]}" "$d/edges.air" "$d/mtp.air" -o "$out/decoder.metallib"
cp phase2/fixtures/common/config.json phase2/fixtures/common/prompt_tokens.json phase2/fixtures/common/generation_config.json "$out/"
sources=("${host[@]}" src/runtime/cpu_assist.m src/kernels/moe_cpu_shared.m src/runtime/{decoder,bind,edges,txn,mtp_decode}.m src/draft/mtp.m src/draft/mtp_weights.c src/draft/spec_{verify,state,loop}.c
         src/layer.m src/engram.c src/packfmt/{internal,packfmt,bitplanes}.c src/cache/{slab.m,bitcache.m,budget.c})
objects=()
for src in "${sources[@]}"; do
    obj="$d/${src//\//_}.o"; objects+=("$obj")
    xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE= -fobjc-arc -O2 -Wall -Wextra -Werror -c "$src" -o "$obj"
done
xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE -fobjc-arc -O2 -Wall -Wextra -Werror -framework Foundation -framework Accelerate -framework Metal -lz -lm \
    "${objects[@]}" phase2/tests/mtp_decode/mtp_run.m -o "$out/mtp_run"
