#!/bin/sh
# Usage: sh build.sh /absolute/path/to/new-build-dir
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
out=${1:?pass a fresh output build directory}
mkdir -p "$out"
clang() {
    xcrun -sdk macosx clang -std=c11 -fobjc-arc -fblocks -O3 -Wall -Wextra -Werror \
        -framework Foundation "$root/src/draft/dflash2_weights.m" "$@"
}
clang "$root/src/draft/mtp_weights.c" "$here/pack.m" -o "$out/pack"
clang "$here/test_pack.m" -o "$out/test_pack"
