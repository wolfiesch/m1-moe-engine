#!/bin/bash
# Q4MTP (blk.40 on Metal) against the CPU double oracle. Builds in a fresh temp directory and runs once.
#   bash phase2/tests/draft/run_mtp.sh [PACK_DIR [MTP_DIR]]
# Needs the staged native pack and the MTP safetensors; prints SKIP (exit 0) when either is absent.
set -euo pipefail
cd "$(dirname "$0")/../../.."
pack=${1:-$HOME/m1moe/models/8efc6d133ee4afebcfb5b526ab2cf6c7}
mtp=${2:-$HOME/m1moe/models/mtp-e45bb952}
if [[ ! -f $pack/resident.bin || ! -f $mtp/mtp.safetensors ]]; then printf 'SKIP test_mtp_gpu: no pack or MTP weights\n'; exit 0; fi
d=$(mktemp -d); trap 'rm -rf -- "$d"' EXIT
kernels=(affine deltanet sparse_attn hc_engram moe)
air=(); host=()
for k in "${kernels[@]}"; do
    host+=("src/kernels/$k.m")
    xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c "src/kernels/$k.metal" -o "$d/$k.air"
    air+=("$d/$k.air")
done
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c src/draft/mtp.metal -o "$d/mtp.air"
xcrun -sdk macosx metallib "${air[@]}" "$d/mtp.air" -o "$d/mtp.metallib"
sources=("${host[@]}" src/runtime/cpu_assist.m src/kernels/moe_cpu_shared.m src/runtime/{decoder,bind,edges,txn}.m src/draft/mtp.m src/draft/mtp_weights.c src/draft/mtp_oracle.c
         src/layer.m src/engram.c src/packfmt/{internal,packfmt,bitplanes}.c src/cache/{slab.m,bitcache.m,budget.c})
# decoder.m links the edges kernels, so the test library carries them too.
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c src/runtime/edges.metal -o "$d/edges.air"
xcrun -sdk macosx metallib "${air[@]}" "$d/edges.air" "$d/mtp.air" -o "$d/mtp.metallib"
objects=()
for src in "${sources[@]}"; do
    obj="$d/${src//\//_}.o"; objects+=("$obj")
    xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE= -fobjc-arc -O2 -Wall -Wextra -Werror -c "$src" -o "$obj"
done
xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE -fobjc-arc -O2 -Wall -Wextra -Werror -framework Foundation -framework Accelerate -framework Metal -lz -lm -lpthread \
    "${objects[@]}" phase2/tests/draft/test_mtp_gpu.m -o "$d/test_mtp_gpu"
"$d/test_mtp_gpu" "$d/mtp.metallib" phase2/fixtures/common/config.json "$pack" "$mtp" phase2/fixtures/L03
