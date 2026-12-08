#!/bin/sh
# Re-runnable entrypoint: build ./build/m1moe, then run the differential suite (tokenizer vs tiktoken, ChatML vs
# Qwen4ChatEncoder, response parser, locked prompts, golden runner, runtime --mem-budget).
#   PY=/path/to/python3   interpreter with the reference dependencies; otherwise use python3 or uv
#   TOK_FUZZ=N            random tokenizer cases (default 3000)   TOK_SEED=N   rng seed (default 20260607)
#   run.sh -k PATTERN     run only tests whose name matches PATTERN (unittest -k)
set -eu
here=$(cd "$(dirname "$0")" && pwd)
make -s -C "$here" all
PY=${PY:-}
if [ -z "$PY" ] && python3 -c 'import tiktoken, numpy, tokenizers, jinja2' >/dev/null 2>&1; then PY=python3; fi
if [ -z "$PY" ]; then
  cd "$here"
  exec uv run --no-project --with tiktoken --with numpy --with tokenizers --with jinja2 python -m unittest -v test_tok "$@"
fi
cd "$here"
exec "$PY" -m unittest -v test_tok "$@"
