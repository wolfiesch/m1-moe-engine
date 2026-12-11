#!/bin/bash
# Build the full resident golden CLI. The portable tokenizer-only build stays independent of Metal.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ $# != 1 || -e $1 ]]; then printf 'usage: bash phase2/tests/runtime/build.sh NEW_OUTPUT_DIRECTORY\n' >&2; exit 2; fi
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
xcrun -sdk macosx metallib "${air[@]}" "$d/edges.air" -o "$out/decoder.metallib"
cp phase2/fixtures/common/config.json "$out/config.json"
sources=("${host[@]}" src/runtime/cpu_assist.m src/kernels/moe_cpu_shared.m src/runtime/{decoder,bind,edges,txn,engine}.m src/layer.m src/engram.c src/packfmt/{internal,packfmt,bitplanes}.c src/cache/{slab.m,bitcache.m,budget.c} src/tok/{util,sha256,utf8,ucd,json,bpe,chat,prompts,golden,goldrun}.c)
objects=()
for src in "${sources[@]}"; do
    obj="$d/${src//\//_}.o"; objects+=("$obj")
    xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE= -fobjc-arc -O2 -Wall -Wextra -Werror -c "$src" -o "$obj"
done
for target in 'm1moe:src/main.c' 'generate:phase2/tests/runtime/generate.m'; do
    xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE -fobjc-arc -O2 -Wall -Wextra -Werror -framework Foundation -framework Accelerate -framework Metal -lz "${objects[@]}" "${target#*:}" -o "$out/${target%%:*}"
done
