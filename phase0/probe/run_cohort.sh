#!/usr/bin/env bash
# Build + run the fixed-cohort pread probe on m1-worker via m1-exec, fetch results, add disk/cleanup proof, clean up.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; R="$HERE/results"; mkdir -p "$R"
X() { m1-exec "$@"; }
D='~/m1moe-cohort'
X "test ! -e $D && echo 'dir absent before: ok'"
X 'uptime; df -k /System/Volumes/Data | tail -1' > "$R/cohort_pre_state.txt"; cat "$R/cohort_pre_state.txt"
X "mkdir -p $D"
# ls a path relative to the remote home so the recorded error carries no absolute home path.
cleanup() { X "rm -rf $D" || true; { X "cd && ls -d m1moe-cohort 2>&1 || true"; X 'df -k /System/Volumes/Data | tail -1'; } > "$R/cohort_post_state.txt"; cat "$R/cohort_post_state.txt"; }
trap cleanup EXIT
scp -q "$HERE/cohort.c" m1-worker:m1moe-cohort/cohort.c
LSHA=$(shasum -a 256 "$HERE/cohort.c" | cut -d' ' -f1)
X "cd $D && clang -O2 -o cohort cohort.c -lpthread && shasum -a 256 cohort.c cohort > sha.txt && clang --version | head -1 > cc.txt && cat sha.txt cc.txt"
RSHA=$(X "cd $D && sed -n 1p sha.txt | cut -d' ' -f1")
[ "$RSHA" = "$LSHA" ] || { echo "source sha mismatch"; exit 1; }
timeout 300 m1-exec "cd $D && PROBE_HOST=m1-worker COHORT_SRC_SHA=\$(sed -n 1p sha.txt | cut -d' ' -f1) COHORT_BIN_SHA=\$(shasum -a 256 cohort | cut -d' ' -f1) COHORT_COMPILER=\"\$(cat cc.txt)\" perl -e 'alarm 240; exec @ARGV' ./cohort $D $D/m1-cohorts.json 20261208 300 30" 2>&1 | tee "$R/cohort_run.log"
scp -q m1-worker:m1moe-cohort/m1-cohorts.json "$R/m1-cohorts.json"
trap - EXIT; cleanup
python3 - "$R" <<'PY'
import json,sys,re
R=sys.argv[1]; d=json.load(open(f"{R}/m1-cohorts.json"))
pre=open(f"{R}/cohort_pre_state.txt").read().splitlines()
post=open(f"{R}/cohort_post_state.txt").read().splitlines()
def avail(line): return int(line.split()[3])  # df -k Available column (KiB)
c=d["receipt"]["cleanup"]
c["remote_dir_removed"]=any("No such file" in l for l in post)
c["disk_before_df_line"]=pre[-1]; c["disk_after_df_line"]=post[-1]
c["avail_kib_before"]=avail(pre[-1]); c["avail_kib_after"]=avail(post[-1])
json.dump(d,open(f"{R}/m1-cohorts.json","w"))
print("json ok", c)
PY
