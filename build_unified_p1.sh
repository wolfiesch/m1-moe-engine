#!/bin/bash
# Build the unified P1 dflash2_run binary + decoder.metallib (CombinedLane2 + 2175905 grouped batched split MoE + 618b7ad/e915bc7 opt-in trunk dense MMA & --target-batched-moe).
#   bash build_unified_p1.sh NEW_OUTPUT_DIRECTORY [--timing] [--fixtures DIR]
set -euo pipefail
if [[ $# -lt 1 ]]; then
    printf 'usage: bash build_unified_p1.sh NEW_OUTPUT_DIRECTORY [--packed-affine] [--timing] [--fixtures DIR]\n' >&2
    exit 2
fi
out=$1; shift
args=(--packed-affine)
while (($#)); do
    case $1 in
        --packed-affine) shift ;;
        --timing) args+=(--timing); shift ;;
        --fixtures) [[ $# -ge 2 ]] || { printf 'missing --fixtures DIR\n' >&2; exit 2; }; args+=(--fixtures "$2"); shift 2 ;;
        *) printf 'unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done
root=$(cd "$(dirname "$0")" && pwd -P)
exec bash "$root/phase2/tests/dflash2_decode/build_full.sh" "$out" "${args[@]}"
