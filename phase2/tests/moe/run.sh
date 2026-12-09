#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)
cd -- "$root"
mode=${1:-test}
usage() {
    printf 'usage: %s [test [SOURCE_FIXTURE [PACKED_ORACLE]] | bench | profile | check | chain | build-bench | build-chain]\n' "$0" >&2
    exit 2
}
case "$mode" in
    test) [[ $# -le 3 ]] || usage ;;
    bench|profile|check|chain|build-bench|build-chain) [[ $# -eq 1 ]] || usage ;;
    *) usage ;;
esac

build=$(mktemp -d /tmp/m1moe-moe.XXXXXX)
trap 'rm -f -- "$build/"{moe.air,moe.metallib,scalar.air,scalar.metallib,fixture-test,moe-bench}; rmdir -- "$build"' EXIT
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c src/kernels/moe.metal -o "$build/moe.air"
xcrun -sdk macosx metallib "$build/moe.air" -o "$build/moe.metallib"
if [[ "$mode" == chain || "$mode" == build-chain ]]; then
    xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -DM1MOE_MOE_CHAIN_SCALAR_CONTROL \
        -c src/kernels/moe.metal -o "$build/scalar.air"
    xcrun -sdk macosx metallib "$build/scalar.air" -o "$build/scalar.metallib"
fi
cc=(xcrun -sdk macosx clang -std=c11 -O3 -fobjc-arc -Wall -Wextra -Werror
    -framework Foundation -framework Metal src/kernels/moe.m)
tests=phase2/tests/moe

if [[ "$mode" == test ]]; then
    "${cc[@]}" "$tests/fixture_test.m" phase2/diff/{fixture,diff}.c src/packfmt/internal.c -o "$build/fixture-test"
    "$build/fixture-test" "$build/moe.metallib" "${2:-phase2/fixtures/L00}" "${3:-phase2/oracle/results/L00}"
else
    "${cc[@]}" -DM1MOE_MOE_BENCH_STAGES "$tests/bench.m" -o "$build/moe-bench"
    if [[ "$mode" == build-bench || "$mode" == build-chain ]]; then
        exit 0
    fi
    if [[ "$mode" != check && ( "${MTL_DEBUG_LAYER:-0}" != 0 || "${MTL_SHADER_VALIDATION:-0}" != 0 ) ]]; then
        printf 'Benchmark requires Metal validation layers disabled.\n' >&2
        exit 2
    fi
    printf 'timestamp_utc=%s machine=%s arch=%s macos=%s\n' \
        "$(date -u +%FT%TZ)" "$(sysctl -n hw.model)" "$(uname -m)" "$(sw_vers -productVersion)"
    printf 'build=fresh-local release=-O3 metal_standard=metal3.2 fast_math=off variant=paired-down-half2 mode=%s\n' "$mode"
    printf 'clang=%s\n' "$(xcrun -sdk macosx clang -dumpversion)"
    printf 'metal=%s\n' "$(xcrun -sdk macosx metal --version | awk '/^Apple metal version / {print $4}')"
    printf 'source_sha256=%s\n' "$(shasum -a 256 include/q4_contract.h src/kernels/moe.{h,m,metal} \
        "$tests"/{support.h,seeded_check.h,chain.h,bench.m,run.sh} | shasum -a 256 | cut -d ' ' -f1)"
    printf 'binary_sha256=%s\n' "$(shasum -a 256 "$build/moe-bench" | cut -d ' ' -f1)"
    printf 'metallib_sha256=%s\n' "$(shasum -a 256 "$build/moe.metallib" | cut -d ' ' -f1)"
    if [[ "$mode" == chain ]]; then
        printf 'scalar_metallib_sha256=%s\n' "$(shasum -a 256 "$build/scalar.metallib" | cut -d ' ' -f1)"
        "$build/moe-bench" "$build/moe.metallib" "$build/scalar.metallib" chain
    elif [[ "$mode" == bench ]]; then
        "$build/moe-bench" "$build/moe.metallib"
    else
        "$build/moe-bench" "$build/moe.metallib" "$mode"
    fi
fi
