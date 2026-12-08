#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH= cd -- "$here/../../.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/q4-slab-test.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

python3 "$here/stage.py" "$repo" "$tmp/pack"
xcrun clang -std=c11 -Wall -Wextra -Werror -pedantic -O2 \
    -c "$repo/src/cache/budget.c" -o "$tmp/budget.o"
xcrun clang -std=c11 -Wall -Wextra -Werror -O2 -fobjc-arc \
    "$here/test_slab.m" "$repo/src/cache/slab.m" "$tmp/budget.o" \
    "$repo/src/packfmt/packfmt.c" "$repo/src/packfmt/internal.c" \
    -framework Foundation -framework Metal -lz -o "$tmp/test_slab"
MTL_DEBUG_LAYER=1 "$tmp/test_slab" "$tmp/pack"
