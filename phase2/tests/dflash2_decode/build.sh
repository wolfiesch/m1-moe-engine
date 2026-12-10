#!/bin/bash
# Build the DFlash2 runner's host-only unit tests (no trunk, weights or Metal device).
#   bash phase2/tests/dflash2_decode/build.sh NEW_OUTPUT_DIRECTORY && NEW_OUTPUT_DIRECTORY/test_runner
# Run NEW_OUTPUT_DIRECTORY/test_causal_cache for the deterministic plain-C fixture.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ $# != 1 || -e $1 ]]; then printf 'usage: bash phase2/tests/dflash2_decode/build.sh NEW_OUTPUT_DIRECTORY\n' >&2; exit 2; fi
mkdir -p "$1"; out=$(cd "$1" && pwd -P)
xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE -fobjc-arc -O2 -Wall -Wextra -Werror -framework Foundation -framework Metal \
    src/runtime/dflash2_decode.m src/runtime/mtp_decode.m src/draft/spec_{verify,state,loop}.c phase2/tests/dflash2_decode/test_runner.m -o "$out/test_runner"
xcrun -sdk macosx clang -std=c11 -O2 -Wall -Wextra -Werror \
    src/draft/spec_{verify,state,loop}.c phase2/tests/dflash2_decode/test_causal_cache.c -o "$out/test_causal_cache"
xcrun -sdk macosx clang -std=c11 -D_DARWIN_C_SOURCE -fobjc-arc -O2 -Wall -Wextra -Werror -framework Foundation -framework Metal \
    src/runtime/self_spec_decode.m src/draft/spec_verify.c phase2/tests/dflash2_decode/test_self_spec.m -o "$out/test_self_spec"
