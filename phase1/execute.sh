#!/usr/bin/env bash
# Called inside the supervised worker after all source hashes pass.
set -euo pipefail
src=${1:?pinned source directory}; run=${2:?private run directory}
py=$run/venv/bin/python
here=$(dirname "$(realpath "$0")")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export TMPDIR="$run/tmp" HF_HOME="$run/hf"
mkdir -p "$TMPDIR" "$HF_HOME"
run_stage() {
  local name=$1; shift
  printf '%s\t%s\tstart\n' "$(date -u +%FT%TZ)" "$name" >> "$run/stages.tsv"
  "$py" -u "$@" > "$run/$name.log" 2>&1 || {
    local rc=$?; printf '%s\t%s\texit:%d\n' "$(date -u +%FT%TZ)" "$name" "$rc" >> "$run/stages.tsv"; return "$rc";
  }
  printf '%s\t%s\tcomplete\n' "$(date -u +%FT%TZ)" "$name" >> "$run/stages.tsv"
}
# The BF16 oracle reads source tensors independently of the packer. A format
# failure must not silently skip the reference study, or vice versa.
rc=0
if run_stage convert "$here/pack/convert.py" --source "$src" --out "$run/packed"; then
  run_stage verify "$here/pack/verify.py" --source "$src" --out "$run/packed" --report "$run/pack-verification.json" || rc=1
else
  rc=1
fi
if run_stage golden "$here/reference/run.py" --source "$src" --out "$run/reference-output" --stage golden; then
  run_stage search "$here/reference/run.py" --source "$src" --out "$run/reference-output" --stage search || rc=1
else
  rc=1
fi
exit "$rc"
