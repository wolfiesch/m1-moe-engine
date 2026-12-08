#!/usr/bin/env bash
# Phase 0 pipeline on pc-worker. Stages are idempotent; run one or several:
#   run_pc.sh build | corpus | smoke | trace | sim | analyze
# Layout (override with M1MOE_ROOT): $ROOT/{llama.cpp,models,src,corpus,traces,results,logs,tmp}
set -euo pipefail

ROOT=${M1MOE_ROOT:-$HOME/m1moe}
SRC=$ROOT/src/phase0
LLAMA=$ROOT/llama.cpp
MODEL=$ROOT/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
MODEL2=${MODEL/00001-of-00002/00002-of-00002}
TRACE=$ROOT/traces/ud-q4kxl
RESULTS=$ROOT/results
BIN=$ROOT/bin
THREADS=${THREADS:-16}
export TMPDIR=$ROOT/tmp
mkdir -p "$TMPDIR" "$TRACE" "$RESULTS" "$BIN" "$ROOT/logs"

stage_build() {
  g++ -O2 -std=c++17 -Wno-deprecated-declarations \
    -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
    "$SRC/trace/trace_router.cpp" -L"$LLAMA/build/bin" -lllama -lggml -lggml-base \
    -Wl,-rpath,"$LLAMA/build/bin" -o "$BIN/trace_router"
  g++ -O3 -march=native -std=c++17 "$SRC/sim/cachesim.cpp" -o "$BIN/cachesim"
  echo "built: $(ls "$BIN")"
}

stage_corpus() {
  uv run --script "$SRC/corpus/build_corpus.py" --out "$ROOT/corpus" --code-root "${CODE_ROOT:-$HOME/Projects/wolfsuite}"
}

stage_smoke() {
  head -n 2 "$ROOT/corpus/manifest.tsv" > "$ROOT/corpus/smoke.tsv"
  rm -rf "$ROOT/traces/smoke" && mkdir -p "$ROOT/traces/smoke"
  "$BIN/trace_router" -m "$MODEL" --manifest "$ROOT/corpus/smoke.tsv" --out "$ROOT/traces/smoke" \
    --threads "$THREADS" --ctx 32768 --ubatch 2048 --dump-router --x-docs "$(head -n1 "$ROOT/corpus/smoke.tsv" | cut -f1)"
  PYTHONPATH=$LLAMA/gguf-py uv run --script "$SRC/analysis/analyze.py" pregate --trace "$ROOT/traces/smoke" --out "$ROOT/traces/smoke/pregate.json"
}

stage_trace() {
  # router inputs for the first two docs of every domain (pre-gating study)
  local xdocs
  xdocs=$(awk -F'\t' '{n[$2]++; if (n[$2] <= 2) printf "%s,", $1}' "$ROOT/corpus/manifest.tsv")
  "$BIN/trace_router" -m "$MODEL" --manifest "$ROOT/corpus/manifest.tsv" --out "$TRACE" \
    --threads "$THREADS" --ctx 32768 --ubatch 2048 --dump-router --x-docs "$xdocs"
}

stage_sim() {
  local caps=512,1024,1536,2048,2560,3072,3584,4096,5120,6144,8192
  for mw in 0 0.02 0.05; do
    "$BIN/cachesim" --trace "$TRACE" --caps "$caps" --min-weight "$mw" --pinned-caps 1500,3600 \
      > "$RESULTS/sim-minw$mw.json"
  done
}

stage_analyze() {
  export PYTHONPATH=$LLAMA/gguf-py
  uv run --script "$SRC/analysis/analyze.py" params --gguf "$MODEL" --gguf "$MODEL2" --out "$RESULTS/params.json"
  uv run --script "$SRC/analysis/analyze.py" pregate --trace "$TRACE" --out "$RESULTS/pregate.json"
  uv run --script "$SRC/analysis/analyze.py" speed --params "$RESULTS/params.json" \
    --sim "$RESULTS/sim-minw0.json" --sim "$RESULTS/sim-minw0.02.json" --sim "$RESULTS/sim-minw0.05.json" \
    --out "$RESULTS/speed.json"
}

for s in "$@"; do "stage_$s"; done
