#!/bin/bash
# Render (or, with --check, re-verify) the locked generation inputs of the tool-quality gate. No GPU, no network, no Metal:
# builds the tokenizer-only m1moe into a temp dir, re-derives cases.json from phase1/reference/prompts.py, renders every
# cell with the C-native ChatML renderer and cross-checks against the pinned Python encoder (needs tiktoken, numpy,
# tokenizers, jinja2: run through uv when the system python lacks them).
#   bash phase2/tests/tool_quality/make_inputs.sh            # rewrite cases/messages/inputs/lock (only when the gate is being re-frozen)
#   bash phase2/tests/tool_quality/make_inputs.sh --check    # fail if anything on disk differs from a fresh render
set -euo pipefail
cd "$(dirname "$0")/../../.."
check=${1:-}
case "$check" in ''|--check) ;; *) printf 'usage: bash %s [--check]\n' "$0" >&2; exit 2;; esac
d=$(mktemp -d); trap 'rm -rf "$d"' EXIT
make -s -C phase2/tests/tok BUILD="$d" all
py=(python3)
if ! python3 -c 'import tiktoken, numpy, tokenizers, jinja2' >/dev/null 2>&1; then
    py=(uv run --quiet --no-project --with tiktoken,numpy,tokenizers,jinja2 python3)
fi
export PYTHONPATH=$PWD
"${py[@]}" phase2/tests/tool_quality/derive_cases.py $check
"${py[@]}" phase2/tests/tool_quality/make_inputs.py --m1moe "$d/m1moe" --require-reference $check
