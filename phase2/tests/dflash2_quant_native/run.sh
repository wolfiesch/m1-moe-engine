#!/bin/bash
# Only `check` runs on the GPU. `verify` uses the independent float64 oracle on the CPU.
# The caller supplies the real target pack, pinned BF16 checkpoint and both compact payloads.
set -euo pipefail
cd "$(dirname "$0")/../../.."
testdir=phase2/tests/dflash2_quant_native
if [[ $# -lt 2 ]]; then
    printf 'usage: %s build|prepare WORKDIR\n       %s check|verify|all WORKDIR TARGET_PACK BF16_DIR Q4_DIR Q8_DIR\n' "$0" "$0" >&2
    exit 2
fi
step=$1
work=$2
mkdir -p "$work"

build() {
    xcrun -sdk macosx metal -std=metal3.0 -O3 -fno-fast-math -c src/kernels/affine.metal -o "$work/affine.air"
    xcrun -sdk macosx metal -std=metal3.0 -O3 -fno-fast-math -c src/draft/dflash2.metal -o "$work/dflash2.air"
    xcrun -sdk macosx metallib "$work/affine.air" "$work/dflash2.air" -o "$work/df2.metallib"
    local src obj
    local objects=()
    for src in src/kernels/affine.m src/draft/dflash2.m src/draft/dflash2_weights.m src/packfmt/{internal,packfmt,bitplanes}.c; do
        obj="$work/${src//\//_}.o"
        objects+=("$obj")
        xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE= -fobjc-arc -O2 -Wall -Wextra -Werror -c "$src" -o "$obj"
    done
    xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE= -fobjc-arc -O2 -Wall -Wextra -Werror \
        -framework Foundation -framework Metal -lz -lm "${objects[@]}" "$testdir/check.m" -o "$work/check"
}
prepare() {
    uv run --no-project --with numpy python "$testdir/compare.py" prepare "$work"
}
check() {
    "$work/check" "$work/df2.metallib" "$@" "$work" | tee "$work/check.log"
}
verify() {
    uv run --no-project --with numpy python "$testdir/compare.py" verify "$work" "$@"
}
case $step in
    build|prepare) "$step" ;;
    check|verify|all)
        if [[ $# != 6 ]]; then printf 'expected WORKDIR TARGET_PACK BF16_DIR Q4_DIR Q8_DIR\n' >&2; exit 2; fi
        shift 2
        if [[ $step == all ]]; then build; prepare; check "$@"; verify "$@"; else "$step" "$@"; fi ;;
    *) printf 'unknown step: %s\n' "$step" >&2; exit 2 ;;
esac
