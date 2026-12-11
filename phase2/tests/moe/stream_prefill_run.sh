#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)
cd -- "$root"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/m1moe-stream-prefill.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

uv run --offline --with numpy python3 phase2/tests/moe/stream_prefill_stage.py "$tmp/synth"

for k in affine deltanet sparse_attn hc_engram moe; do
    xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -Wall -Wextra -Werror \
        -c "src/kernels/$k.metal" -o "$tmp/$k.air"
done
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -Wall -Wextra -Werror \
    -c src/runtime/edges.metal -o "$tmp/edges.air"
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -Wall -Wextra -Werror \
    -c src/kernels/affine_mma.metal -o "$tmp/affine_mma.air"
xcrun -sdk macosx metallib "$tmp"/*.air -o "$tmp/stream.metallib"

asan_flags=()
if [[ "${1:-}" == "--asan" ]]; then
    asan_flags=(-fsanitize=address -fno-omit-frame-pointer -g)
fi

xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE= -fobjc-arc -O2 -Wall -Wextra -Werror \
    ${asan_flags[@]+"${asan_flags[@]}"} \
    -framework Foundation -framework Accelerate -framework Metal -framework MetalPerformanceShaders -lz -lm \
    src/kernels/{affine,deltanet,sparse_attn,hc_engram,moe,moe_cpu_shared}.m \
    src/runtime/edges.m src/runtime/cpu_assist.m src/layer.m src/engram.c \
    src/packfmt/{internal,packfmt,bitplanes}.c \
    src/cache/{slab.m,bitcache.m,budget.c} \
    phase2/tests/moe/stream_prefill_test.m \
    -o "$tmp/stream_prefill_test"

# split: exact lo2 sidecar. split_v3: fitted 3-bit gate_up beside base-exact down. split_v4: hybrid head v3 / tail v1.
for sidecar in split split_v3 split_v4; do
    NSZombieEnabled=YES MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 \
        "$tmp/stream_prefill_test" "$tmp/stream.metallib" "$tmp/synth/config.json" "$tmp/synth/pack" "$tmp/synth/$sidecar"
done
