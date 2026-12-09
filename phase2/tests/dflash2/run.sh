#!/bin/bash
# Q4DFlash2 device witness: GPU pass (check) + independent float64 comparison (compare.py).
#   bash phase2/tests/dflash2/run.sh [build|gen|check|verify|all] [WORKDIR [PACK_DIR [DFLASH2_DIR]]]
# Steps share WORKDIR (default: a fresh mktemp dir, printed and KEPT). Only `check` touches the GPU; `verify` is CPU
# numpy over the real checkpoint and pack (a few minutes, ~3 GB RSS). verify_sha=1: the 790 MB checkpoint is hashed.
# Needs the staged native pack and the DFlash2 safetensors; prints SKIP (exit 0) when either is absent.
set -euo pipefail
cd "$(dirname "$0")/../../.."
step=${1:-all}
work=${2:-$(mktemp -d)}
pack=${3:-$HOME/m1moe/models/8efc6d133ee4afebcfb5b526ab2cf6c7}
model=${4:-$HOME/m1moe/models/dflash2-162f0a55}
if [[ ! -f $pack/resident.bin || ! -f $model/model.safetensors ]]; then printf 'SKIP dflash2 witness: no pack or DFlash2 weights\n'; exit 0; fi
mkdir -p "$work"
printf 'workdir %s\n' "$work"
py() { uv run --no-project --with numpy python "$@"; }

build() {
    xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c src/kernels/affine.metal -o "$work/affine.air"
    xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c src/draft/dflash2.metal -o "$work/dflash2.air"
    xcrun -sdk macosx metallib "$work/affine.air" "$work/dflash2.air" -o "$work/df2.metallib"
    local objects=() src obj
    for src in src/kernels/affine.m src/draft/dflash2.m src/draft/dflash2_weights.m src/packfmt/{internal,packfmt,bitplanes}.c; do
        obj="$work/${src//\//_}.o"; objects+=("$obj")
        xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE= -fobjc-arc -O2 -Wall -Wextra -Werror -c "$src" -o "$obj"
    done
    xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE= -fobjc-arc -O2 -Wall -Wextra -Werror -framework Foundation -framework Metal -lz -lm \
        "${objects[@]}" phase2/tests/dflash2/check.m -o "$work/check"
}
gen() { py phase2/tests/dflash2/compare.py gen "$work/data"; }
# Optional packed draft (DFLASH2_PACKED_DIR + DFLASH2_PACKED_BITS=4|8) also runs the fused gate/up checks on packed weights.
check() {
    local packed=()
    if [[ -n ${DFLASH2_PACKED_DIR:-} ]]; then packed=(default "$DFLASH2_PACKED_DIR" "${DFLASH2_PACKED_BITS:?set DFLASH2_PACKED_BITS with DFLASH2_PACKED_DIR}"); fi
    "$work/check" "$work/df2.metallib" "$pack" "$model" "$work/data" "$work/out" 1 ${packed[@]+"${packed[@]}"} | tee "$work/check.log"
}
verify() { py phase2/tests/dflash2/compare.py verify "$work/data" "$work/out" "$pack" "$model" --report "$work/report.json"; }

case $step in
    build) build ;;
    gen) gen ;;
    check) check ;;
    verify) verify ;;
    all) build; gen; check; verify ;;
    *) printf 'usage: run.sh [build|gen|check|verify|all] [WORKDIR [PACK [DFLASH2]]]\n' >&2; exit 2 ;;
esac
