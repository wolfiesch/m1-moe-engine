#!/bin/bash
# Re-runnable entrypoint for everything that needs no GPU: locked inputs match a fresh C render, then the scorer unit tests
# (missing/wrong call, invalid JSON, truncation, EOS handling, paired compare, run_gate plumbing with a stub generator).
#   bash phase2/tests/tool_quality/run_tests.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
bash phase2/tests/tool_quality/make_inputs.sh --check
py=(python3)
if ! python3 -c 'import tiktoken, numpy, tokenizers, jinja2' >/dev/null 2>&1; then
    py=(uv run --quiet --no-project --with tiktoken,numpy,tokenizers,jinja2 python3)
fi
exec "${py[@]}" -m unittest discover -v -s phase2/tests/tool_quality -p 'test_gate.py'
