#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
d=$(mktemp -d); trap 'rm -rf -- "$d"' EXIT
xcrun -sdk macosx metal -c src/kernels/affine.metal -o "$d/affine.air"
xcrun -sdk macosx metallib "$d/affine.air" -o "$d/affine.metallib"
clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation -framework Metal src/kernels/affine.m phase2/tests/affine/check.m phase2/diff/fixture.c src/packfmt/internal.c -o "$d/check"
"$d/check" "$d/affine.metallib"
