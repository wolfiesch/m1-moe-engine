#!/bin/sh
# Builds the provider test driver (CPU only; no Metal framework linked).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:-/tmp/dflash2_oracle_build}
mkdir -p "$out"
xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE -fobjc-arc -O2 -Wall -Wextra -Werror \
    -framework Foundation "$root/src/draft/dflash2_weights.m" "$here/test_weights.m" -o "$out/test_weights"
echo "$out/test_weights"
