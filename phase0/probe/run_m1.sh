#!/usr/bin/env bash
# Build + run the Phase 0 hardware probe on m1-worker via m1-exec (falls back to ssh), fetch results, clean up.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RDIR='~/m1moe-probe'
if command -v m1-exec >/dev/null; then X() { m1-exec "$@"; }; else X() { ssh m1-worker "export PATH=/opt/homebrew/bin:\$PATH; $*"; }; fi
mkdir -p "$HERE/results"
X 'uptime; df -h /System/Volumes/Data | tail -1' | tee "$HERE/results/pre_state.txt"
X "mkdir -p $RDIR"
scp -q "$HERE/m1probe.m" "m1-worker:m1moe-probe/m1probe.m"
trap 'X "rm -rf $RDIR" || true; X "df -h /System/Volumes/Data | tail -1" | tee "$HERE/results/post_state.txt"' EXIT
X 'cd ~/m1moe-probe && clang -O2 -fobjc-arc -framework Metal -framework Foundation m1probe.m -o m1probe'
X 'cd ~/m1moe-probe && PROBE_HOST=m1-worker ./m1probe ~/m1moe-probe ~/m1moe-probe/m1-probe.json 1500000000' 2>&1 | tee "$HERE/results/run.log"
scp -q "m1-worker:m1moe-probe/m1-probe.json" "$HERE/results/m1-probe.json"
python3 -c "import json,sys; json.load(open('$HERE/results/m1-probe.json')); print('json ok')"
