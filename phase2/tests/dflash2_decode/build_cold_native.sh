#!/bin/bash
# Build the cold decoder's CPU-only regression without fixtures or device allocation.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ $# != 1 || -e $1 ]]; then printf 'usage: bash phase2/tests/dflash2_decode/build_cold_native.sh NEW_OUTPUT_DIRECTORY\n' >&2; exit 2; fi
mkdir -p "$1"; out=$(cd "$1" && pwd -P)
xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE= -fobjc-arc -O2 -Wall -Wextra -Werror \
    -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework Accelerate -lz -lm \
    src/kernels/{affine,deltanet,sparse_attn,hc_engram,moe,dense_experts,moe_cpu_shared}.m \
    src/runtime/{cpu_assist,cpu_z,bind,edges,txn}.m \
    src/layer.m src/engram.c src/packfmt/{internal,packfmt,bitplanes}.c \
    src/cache/{slab.m,bitcache.m,budget.c,pressure.m,pressure_policy.c,xtrace.c} \
    phase2/tests/dflash2_decode/test_cold_native.m -o "$out/test_cold_native"
