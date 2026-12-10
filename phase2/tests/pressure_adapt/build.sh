#!/bin/bash
# Build and run the pressure-adaptive cache tests (no model pack needed; Metal only provides host-visible buffers).
#   bash phase2/tests/pressure_adapt/build.sh NEW_OUTPUT_DIRECTORY
#   policy_test           pure C: level -> target slot policy, regrow pacing, script parser, config validation
#   slab_resize_test      shrink/grow/reclaim of the real slab code against an LRU model, 4000-step fuzz, GPU read-back
#   slab_footprint_test   phys_footprint really drops after shrink + reclaim and comes back after regrow (needs a Metal device)
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ $# != 1 || -e $1 ]]; then printf 'usage: bash phase2/tests/pressure_adapt/build.sh NEW_OUTPUT_DIRECTORY\n' >&2; exit 2; fi
mkdir -p "$1"; out=$(cd "$1" && pwd -P)
flags=(-std=c11 -D_DARWIN_C_SOURCE= -fobjc-arc -O2 -Wall -Wextra -Werror -iquote src/cache -iquote src)
xcrun -sdk macosx clang "${flags[@]}" phase2/tests/pressure_adapt/policy_test.c src/cache/pressure_policy.c -o "$out/policy_test"
for t in slab_resize_test slab_footprint_test; do
    xcrun -sdk macosx clang "${flags[@]}" -Wno-unused-function -framework Foundation -framework Metal -lz -lm \
        "phase2/tests/pressure_adapt/$t.m" src/cache/budget.c src/packfmt/{internal,packfmt,bitplanes}.c -o "$out/$t"
done
"$out/policy_test"; "$out/slab_resize_test"; "$out/slab_footprint_test"
