#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)
cd -- "$root"
mode=${1:-test}
if [[ $# -gt 1 || ! "$mode" =~ ^(cpu|build|split-test|test|bench|hybrid-test|hybrid-bench|attrib|split-bench)$ ]]; then
    printf 'usage: %s [cpu | build | split-test | test | bench | hybrid-test | hybrid-bench | attrib | split-bench]\n' "$0" >&2
    exit 2
fi
if [[ ( "$mode" == *bench || "$mode" == attrib ) &&
      ( "${MTL_DEBUG_LAYER:-0}" != 0 || "${MTL_SHADER_VALIDATION:-0}" != 0 ) ]]; then
    printf 'Benchmark requires Metal validation disabled\n' >&2
    exit 2
fi
build=$(mktemp -d /tmp/m1moe-batched.XXXXXX)
trap 'rm -f -- "$build/"{moe.air,moe.metallib,batched-test}; rmdir -- "$build"' EXIT
xcrun -sdk macosx clang -std=c11 -O3 -DM1MOE_MOE_BENCH_STAGES -fobjc-arc -Wall -Wextra -Werror -framework Foundation -framework Metal \
    src/kernels/moe.m phase2/tests/moe/batched_test.m phase2/diff/fixture.c src/packfmt/internal.c -o "$build/batched-test"
if [[ "$mode" == cpu ]]; then
    "$build/batched-test" cpu
    exit 0
fi
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -DM1MOE_MOE_BENCH_STAGES -Wall -Wextra -Werror -c src/kernels/moe.metal -o "$build/moe.air"
xcrun -sdk macosx metallib "$build/moe.air" -o "$build/moe.metallib"
if [[ "$mode" == build ]]; then exit 0; fi
if [[ "$mode" == split-test ]]; then
    MTL_DEBUG_LAYER=1 "$build/batched-test" "$mode" "$build/moe.metallib"
    exit 0
fi
printf 'timestamp_utc=%s machine=%s arch=%s macos=%s\n' "$(date -u +%FT%TZ)" "$(sysctl -n hw.model)" "$(uname -m)" "$(sw_vers -productVersion)"
printf 'build=fresh-local release=-O3 metal_standard=metal3.2 fast_math=off bench_stages=on mode=%s base_commit=%s\n' "$mode" "$(git rev-parse HEAD 2>/dev/null || cat SOURCE_COMMIT 2>/dev/null || echo unknown)"
printf 'clang=%s metal=%s\n' "$(xcrun -sdk macosx clang -dumpversion)" "$(xcrun -sdk macosx metal --version | awk '/^Apple metal version / {print $4}')"
printf 'source_sha256=%s\n' "$(shasum -a 256 include/{q4_contract,q4_bitplanes}.h src/kernels/moe.{h,m,metal} \
    phase2/tests/moe/{support.h,batched_test.m,batched_cpu.h,batched_split.h,split_checks.h,batched_run.sh} \
    phase2/diff/fixture.{h,c} src/packfmt/internal.{h,c} phase2/{fixtures,oracle/results}/L00/index.json | shasum -a 256 | cut -d' ' -f1)"
printf 'binary_sha256=%s\n' "$(shasum -a 256 "$build/batched-test" | cut -d' ' -f1)"
printf 'metallib_sha256=%s\n' "$(shasum -a 256 "$build/moe.metallib" | cut -d' ' -f1)"
if [[ "$mode" == test ]]; then export MTL_DEBUG_LAYER=1; fi
"$build/batched-test" "$mode" "$build/moe.metallib" phase2/fixtures/L00 phase2/oracle/results/L00
