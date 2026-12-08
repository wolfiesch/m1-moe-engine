#!/usr/bin/env bash
# Phase 0 pipeline on pc-worker. Stages are idempotent; run one or several:
#   run_pc.sh build | corpus | wait_model | smoke | self | trace | sim | analyze | project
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
  PYTHONPATH=$LLAMA/gguf-py uv run --script "$SRC/analysis/analyze.py" pregate --trace "$ROOT/traces/smoke" --gguf "$MODEL" \
    --out "$ROOT/traces/smoke/pregate.json"
}

stage_wait_model() {
  until [[ -f $MODEL && -f $MODEL2 ]]; do sleep 30; done
  echo "model present: $(du -shc "$MODEL" "$MODEL2" | tail -1)"
}

stage_self() {
  # The model's own reasoning output: decode-time routing is mostly self-generated tokens.
  if grep -q $'\tself\t' "$ROOT/corpus/manifest.tsv"; then echo "self docs already in manifest"; return; fi
  "$LLAMA/build/bin/llama-server" -m "$MODEL" --jinja --host 127.0.0.1 --port 18080 \
    -t "$THREADS" -c 8192 --parallel 2 --no-repack > "$ROOT/logs/self-server.log" 2>&1 &
  local pid=$!
  trap 'kill $pid 2>/dev/null || true' RETURN
  until curl -sf http://127.0.0.1:18080/health > /dev/null; do
    kill -0 $pid || { tail -20 "$ROOT/logs/self-server.log"; return 1; }
    sleep 5
  done
  # 8192 / 2 slots = 4096 tokens per slot: prompt plus 2048 generated tokens fit
  uv run --script "$SRC/corpus/gen_self.py" --corpus "$ROOT/corpus" --max-tokens 2048 --parallel 2
  cat "$ROOT/corpus/manifest_self.tsv" >> "$ROOT/corpus/manifest.tsv"
}

stage_trace() {
  # router inputs for the first two docs of every domain (pre-gating study)
  local xdocs
  # long docs skipped: 16K tokens x 40 layers x 2048 fp16 is 2.6 GB per document
  xdocs=$(awk -F'\t' '$2 != "long" {n[$2]++; if (n[$2] <= 2) printf "%s,", $1}' "$ROOT/corpus/manifest.tsv")
  "$BIN/trace_router" -m "$MODEL" --manifest "$ROOT/corpus/manifest.tsv" --out "$TRACE" \
    --threads "$THREADS" --ctx 32768 --ubatch 2048 --dump-router --x-docs "$xdocs"
}

stage_sim() {
  # Largest modeled cache: (16e9 - 1447995600 - 0.8e9 - 0.3e9) / 1769472 = 7602 slots.
  local caps=512,1024,1536,2048,2560,3072,3584,4096,5120,6144,8192
  for mw in 0 0.02 0.05; do
    "$BIN/cachesim" --trace "$TRACE" --caps "$caps" --min-weight "$mw" --pinned-caps 1500,3600 \
      > "$RESULTS/sim-minw$mw.json"
  done
}

stage_analyze() {
  export PYTHONPATH=$LLAMA/gguf-py
  uv run --script "$SRC/analysis/analyze.py" params --gguf "$MODEL" --gguf "$MODEL2" --out "$RESULTS/params.json"
  uv run --script "$SRC/analysis/analyze.py" pregate --trace "$TRACE" --gguf "$MODEL" --out "$RESULTS/pregate.json"
  stage_project
}

# Re-run just the hardware projections/report when a probe or budget changes.
stage_project() {
  local p=$SRC/probe/results
  uv run --script "$SRC/analysis/analyze.py" speed --params "$RESULTS/params.json" \
    --sim "$RESULTS/sim-minw0.json" --sim "$RESULTS/sim-minw0.02.json" --sim "$RESULTS/sim-minw0.05.json" \
    --probe "$p/m1-probe.json" --cohorts "$p/m1-cohorts.json" \
    --m4-probe "$p/m4-probe.json" --m4-cohorts "$p/m4-cohorts.json" \
    --out "$RESULTS/speed.next.json"
  mv "$RESULTS/speed.next.json" "$RESULTS/speed.json"
  uv run --script "$SRC/analysis/report.py" --results "$RESULTS" \
    --probe "$p/m1-probe.json" --m4-probe "$p/m4-probe.json" \
    --receipt "Model=Qwen4-35B-A3B UD-Q4_K_XL, two GGUF shards" \
    --receipt "Trace runtime=llama.cpp $(git -C "$LLAMA" rev-parse --short HEAD), CPU, no repack" \
    --out "$RESULTS/RESULTS.next.md"
  mv "$RESULTS/RESULTS.next.md" "$RESULTS/RESULTS.md"
}

for s in "$@"; do "stage_$s"; done
