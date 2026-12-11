#!/bin/bash
# Build the real DFlash2 + target speculative driver (needs the staged pack and DFlash2 weights to RUN, not to build).
#   bash phase2/tests/dflash2_decode/build_full.sh NEW_OUTPUT_DIRECTORY [--packed-affine] [--timing] [--fixtures DIR]
# Use --packed-affine for both sides of a packed-vs-selected final-tail pair.
# --timing adds the native ID-ready hooks to private build copies, not src/.
# --fixtures supplies config.json and, when available, prompt_tokens.json and generation_config.json.
usage() { printf 'usage: bash phase2/tests/dflash2_decode/build_full.sh NEW_OUTPUT_DIRECTORY [--packed-affine] [--timing] [--fixtures DIR]\n' >&2; exit 2; }
set -euo pipefail
[[ $# -ge 1 && ! -e $1 ]] || usage
requested_out=$1; shift
packed=0; timing=0; fixtures=
while (($#)); do
    case $1 in
        --packed-affine) packed=1; shift ;;
        --timing) timing=1; shift ;;
        --fixtures) [[ $# -ge 2 ]] || usage; fixtures=$(cd "$2" && pwd -P); shift 2 ;;
        *) usage ;;
    esac
done
mkdir -p "$requested_out"; out=$(cd "$requested_out" && pwd -P)
cd "$(dirname "$0")/../../.."
repo=$(pwd -P)
fixtures=${fixtures:-phase2/fixtures/common}
d=$(mktemp -d); trap 'rm -rf -- "$d"' EXIT
kernels=(affine deltanet sparse_attn hc_engram moe)
air=(); host=()
for k in "${kernels[@]}"; do
    host+=("src/kernels/$k.m")
    if [[ $k == affine && $packed == 1 ]]; then
        xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -DM1MOE_PACKED_AFFINE -c "src/kernels/$k.metal" -o "$d/$k.air"
    else
        xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c "src/kernels/$k.metal" -o "$d/$k.air"
    fi
    air+=("$d/$k.air")
done
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c src/runtime/edges.metal -o "$d/edges.air"
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c src/draft/dflash2.metal -o "$d/dflash2.air"
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c src/kernels/affine_mma.metal -o "$d/affine_mma.air"
xcrun -sdk macosx metallib "${air[@]}" "$d/edges.air" "$d/dflash2.air" "$d/affine_mma.air" -o "$out/decoder.metallib"
cp "$fixtures/config.json" "$out/"
for name in prompt_tokens generation_config; do
    if [[ -f $fixtures/$name.json ]]; then cp "$fixtures/$name.json" "$out/"; fi
done
driver_flags=(-UM1MOE_ORDERED_TIMING)
if ((timing)); then
    python3 phase2/tests/dflash2_decode/timing_sources.py "$repo" "$d/timed"
    driver_flags=(-DM1MOE_ORDERED_TIMING)
fi
sources=("${host[@]}" src/kernels/dense_{affine,experts}.m src/runtime/cpu_assist.m src/kernels/moe_cpu_shared.m src/runtime/{decoder,bind,edges,txn,mtp_decode,dflash2_decode,self_spec_decode}.m src/draft/dflash2.m src/draft/dflash2_weights.m src/draft/spec_{verify,state,loop}.c
         src/layer.m src/engram.c src/packfmt/{internal,packfmt,bitplanes}.c src/cache/{slab.m,bitcache.m,budget.c,pressure.m,pressure_policy.c,xtrace.c})
objects=()
for src in "${sources[@]}"; do
    obj="$d/${src//\//_}.o"; objects+=("$obj")
    input=$src
    if [[ -f $d/timed/$src ]]; then input="$d/timed/$src"; fi
    xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE= -fobjc-arc -O2 -Wall -Wextra -Werror \
        -iquote "$repo/${src%/*}" -c "$input" -o "$obj"
done
xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE -fobjc-arc -O2 -Wall -Wextra -Werror -framework Foundation -framework Accelerate -framework Metal -framework MetalPerformanceShaders -lz -lm \
    "${objects[@]}" phase2/tests/dflash2_decode/dflash2_run.m "${driver_flags[@]}" -o "$out/dflash2_run"
