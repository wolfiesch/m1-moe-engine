#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/../../.." && pwd -P)
if [[ $# != 1 || -e $1 || -L $1 ]]; then printf 'usage: %s NEW_OUTPUT_DIRECTORY\n' "$0" >&2; exit 2; fi
out=$(cd -- "$(dirname -- "$1")" && printf '%s/%s' "$PWD" "$(basename -- "$1")")
work=$(mktemp -d "${TMPDIR:-/tmp}/m1moe-split-target.XXXXXXXX")
trap 'rm -r -- "$work"' EXIT
recipe=phase2/tests/decode_step
mkdir -p -- "$work/$recipe" "$work/phase2/fixtures/common"
cp -R -- "$root/src" "$root/include" "$work/"
cp -- "$root/$recipe/build.sh" "$work/$recipe/"
cp -- "$root/phase2/tests/split_target/check.m" "$work/$recipe/check.m"
cp -- "$root/phase2/fixtures/common/config.json" "$work/phase2/fixtures/common/"
cp -- "$root/phase2/tests/split_target/prereg.json" "$work/prereg.json"
bash "$work/$recipe/build.sh" "$out"
cp -- "$work/prereg.json" "$out/prereg.json"
(cd -- "$out"; shasum -a 256 prereg.json >> artifact.sha256)
