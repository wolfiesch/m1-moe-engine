#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH= cd -- "$here/../../.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/q4-bitcache-test.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

python3 "$here/stage.py" "$repo" "$tmp/base"
uv run --offline --with numpy python3 "$repo/phase1/pack/split.py" convert \
    --pack "$tmp/base" --out "$tmp/split" --layers 0,1 --experts 21,25,48 --min-free-gib 0
xcrun clang -std=c11 -Wall -Wextra -Werror -O2 -fobjc-arc \
    "$here/test_bitcache.m" "$repo/src/cache/bitcache.m" "$repo/src/cache/slab.m" "$repo/src/cache/budget.c" \
    "$repo/src/packfmt/bitplanes.c" "$repo/src/packfmt/packfmt.c" "$repo/src/packfmt/internal.c" \
    -framework Foundation -framework Metal -lz -o "$tmp/test_bitcache"
MTL_DEBUG_LAYER=1 "$tmp/test_bitcache" "$tmp/base" "$tmp/split"
