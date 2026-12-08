#!/bin/bash
# M4-side stage driver: driver.sh models|build|bench|delete|mlx   (config in DIR/env.sh; launched via launch.py)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
# shellcheck disable=SC1091
source "$D/env.sh"
T="$D/tools/m4tool.py"; RAW="$D/raw"; mkdir -p "$RAW" "$D/run" "$D/models"
W() {  # W NAME [watch options] -- cmd...   (guarded + sampled; receipts land in raw/NAME.*)
  local name=$1; shift
  python3 "$T" watch --name "$name" --outdir "$RAW" --abort-file "$D/.cleanup_now" "$@"
}
safe_dir() { [[ ${D%/*} == "$HOME" && ${D##*/} =~ ^m4baseline\.[A-Za-z0-9]{6}$ ]] && [ "$(cat "$D/.owner" 2>/dev/null)" = "$TOKEN" ]; }
delete_weights() {
  safe_dir || { echo "refusing: unvalidated dir"; return 1; }
  local before after
  before=$(df -k /System/Volumes/Data | tail -1)
  local bytes; bytes=$(du -sk "$D/models" 2>/dev/null | cut -f1)
  rm -rf "$D/models"
  sync; sleep 5
  after=$(df -k /System/Volumes/Data | tail -1)
  local gone=yes; [ -e "$D/models" ] && gone=no
  python3 - "$RAW/weights_delete.json" "$before" "$after" "$gone" "${bytes:-0}" <<'PY'
import json, sys, datetime
out, before, after, gone, kib = sys.argv[1:6]
av = lambda l: int(l.split()[3])
json.dump({"t": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "models_dir_removed": gone == "yes", "models_dir_du_kib_before_rm": int(kib),
           "df_before": before, "df_after": after,
           "avail_kib_before": av(before), "avail_kib_after": av(after),
           "avail_gib_before": round(av(before) / 1048576, 2), "avail_gib_after": round(av(after) / 1048576, 2),
           "freed_gib_observed": round((av(after) - av(before)) / 1048576, 2)}, open(out, "w"), indent=1)
PY
  cat "$RAW/weights_delete.json"
}

stage_models() {
  python3 "$T" envsnap --out "$RAW/env_pre_models.json"
  # independent reference: sha256 of the pc-worker copies; env.sh carries the pinned digests both copies are checked against (no Hugging Face LFS comparison is made here)
  ( ssh -n -o BatchMode=yes pc-worker "cd '$PC_MODEL_DIR' && sha256sum *.gguf && stat -c '%n %s' *.gguf" > "$RAW/pc_sha256.txt" 2> "$RAW/pc_sha256.err" ) &
  local pcpid=$!
  W models_rsync --timeout 21600 --min-free-gib 8 --merge -- \
    rsync -a --partial --inplace --info=progress2,stats2 -e "ssh -o BatchMode=yes -c aes128-gcm@openssh.com" \
    "pc-worker:$PC_MODEL_DIR/" "$D/models/"
  local rc=$?
  wait "$pcpid" 2>/dev/null
  if [ $rc -ne 0 ]; then echo "models rsync rc=$rc"; delete_weights; return $rc; fi
  ls -l "$D/models" > "$RAW/models_ls.txt"
  W models_sha256 --timeout 3600 --merge -- python3 "$T" sha256 --out "$RAW/models_sha256.json" \
    --expect "$SHARD1=$SHARD1_SHA" --expect "$SHARD2=$SHARD2_SHA" "$D/models/$SHARD1" "$D/models/$SHARD2"
  rc=$?
  if [ $rc -ne 0 ]; then echo "checksum stage rc=$rc"; delete_weights; return $rc; fi
  return 0
}

stage_build() {
  mkdir -p "$D/src"
  W src_rsync --timeout 900 --merge -- rsync -a --exclude /build/ -e "ssh -o BatchMode=yes" "pc-worker:$PC_LLAMA/" "$D/src/llama.cpp/" || return 1
  ( cd "$D/src/llama.cpp" && echo "HEAD=$(git rev-parse HEAD)" && echo "describe=$(git describe --tags --always 2>&1)" && echo "porcelain_lines=$(git status --porcelain | wc -l | tr -d ' ')" ) > "$RAW/src_git.txt" 2>&1
  grep -q "^HEAD=$REV\$" "$RAW/src_git.txt" || { echo "llama.cpp revision mismatch"; cat "$RAW/src_git.txt"; return 2; }
  { clang --version | head -1; xcrun --find metal; xcrun -sdk macosx metal --version | head -1; cmake --version | head -1; sw_vers -productVersion; } > "$RAW/toolchain.txt" 2>&1
  W cmake_configure --timeout 900 --merge -- cmake -S "$D/src/llama.cpp" -B "$D/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DLLAMA_BUILD_TESTS=OFF || return 3
  W cmake_build --timeout 5400 --merge -- nice -n 10 cmake --build "$D/build" -j 6 --target llama-bench llama-completion || return 4
  ( cd "$D/build/bin" && shasum -a 256 llama-bench llama-completion && ls -l llama-bench llama-completion ) > "$RAW/binaries_sha256.txt" 2>&1
  "$D/build/bin/llama-bench" --help > "$RAW/llama_bench_help.txt" 2>&1
  "$D/build/bin/llama-completion" --help > "$RAW/llama_completion_help.txt" 2>&1
  "$D/build/bin/llama-bench" --list-devices > "$RAW/llama_bench_list_devices.txt" 2>&1
  grep -E "^(CMAKE_BUILD_TYPE|GGML_METAL|GGML_METAL_EMBED_LIBRARY|GGML_ACCELERATE|GGML_BLAS|GGML_NATIVE|BUILD_SHARED_LIBS)[:=]" "$D/build/CMakeCache.txt" > "$RAW/cmake_flags.txt" 2>&1
  return 0
}

stage_bench() { python3 "$D/tools/bench_suite.py" --root "$D" --config "$D/bench_config.json"; }
stage_mlx()   { python3 "$D/tools/mlx_check.py" --root "$D"; }

stage=${1:?stage}
echo "[$(date -u +%FT%TZ)] stage $stage start"
case "$stage" in
  models) stage_models ;;
  build)  stage_build ;;
  bench)  stage_bench ;;
  delete) delete_weights; rc=$?; python3 "$T" envsnap --out "$RAW/env_post_delete.json" >/dev/null 2>&1; (exit $rc) ;;
  mlx)    stage_mlx ;;
  *) echo "unknown stage"; exit 2 ;;
esac
rc=$?
echo "[$(date -u +%FT%TZ)] stage $stage rc=$rc"
exit $rc
