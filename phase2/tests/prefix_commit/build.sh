#!/usr/bin/env bash
# Build the independent prefix-commit regression binary from an isolated copy of the current source tree.
#   bash phase2/tests/prefix_commit/build.sh NEW_OUTPUT_DIRECTORY
# Output: prefix_check, decoder.metallib, config.json, source-files.sha256, artifact.sha256, build.json.
# Compiles only; it never opens the GPU or the model pack.
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
if [[ $# != 1 || -e $1 ]]; then printf 'usage: %s NEW_OUTPUT_DIRECTORY\n' "$0" >&2; exit 2; fi
mkdir -p -- "$1"
out=$(cd -- "$1" && pwd -P)
work=$(mktemp -d "${TMPDIR:-/tmp}/m1moe-prefix-commit.XXXXXXXX")
trap 'rm -r -- "$work"' EXIT
recipe=phase2/tests/prefix_commit
mkdir -p -- "$work/$recipe"
cp -R -- src include "$work/"
cp -- "$recipe/check.m" "$recipe/build.sh" "$work/$recipe/"
cp -- phase2/fixtures/common/config.json "$work/config.json"
cd -- "$work"
# Only source and the text configuration are copied; never copy the model.
find src include "$recipe" -type f -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256 > "$out/source-files.sha256"
shasum -a 256 config.json >> "$out/source-files.sha256"
kernels=(affine deltanet sparse_attn hc_engram moe)
air=(); host=()
for k in "${kernels[@]}"; do
    xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c "src/kernels/$k.metal" -o "$k.air"
    air+=("$k.air"); host+=("src/kernels/$k.m")
done
xcrun -sdk macosx metal -std=metal3.2 -O3 -fno-fast-math -c src/runtime/edges.metal -o edges.air
xcrun -sdk macosx metallib "${air[@]}" edges.air -o "$out/decoder.metallib"
xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE= -fobjc-arc -O2 -Wall -Wextra -Werror \
    "${host[@]}" src/runtime/cpu_assist.m src/kernels/moe_cpu_shared.m src/runtime/{decoder,bind,edges,txn}.m src/layer.m src/engram.c \
    src/cache/{bitcache,slab}.m src/cache/budget.c src/packfmt/{bitplanes,internal,packfmt}.c \
    "$recipe/check.m" -framework Foundation -framework Accelerate -framework Metal -lz -lm -o "$out/prefix_check"
cp -- config.json "$out/config.json"
(cd -- "$out"; shasum -a 256 prefix_check decoder.metallib source-files.sha256 config.json > artifact.sha256)
jq -n --arg source "$(shasum -a 256 "$out/source-files.sha256" | cut -d ' ' -f1)" \
    --arg binary "$(shasum -a 256 "$out/prefix_check" | cut -d ' ' -f1)" \
    --arg library "$(shasum -a 256 "$out/decoder.metallib" | cut -d ' ' -f1)" \
    --arg utc "$(date -u +%FT%TZ)" --arg clang "$(xcrun -sdk macosx clang -dumpversion)" \
    --arg metal "$(xcrun -sdk macosx metal --version | awk '/^Apple metal version /{print $4}')" \
    '{source_sha256:$source,binary_sha256:$binary,metallib_sha256:$library,build_utc:$utc,clang:$clang,metal:$metal,
      reuse:"fresh isolated source copy",host_flags:"O2 ARC std=c11",metal_flags:"O3 no-fast-math metal3.2"}' > "$out/build.json"
