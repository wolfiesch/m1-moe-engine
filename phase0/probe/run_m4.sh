#!/usr/bin/env bash
# Build + run m1probe.m and cohort.c on the M4 (ssh m4), sequentially, each with a real 1,500,000,000-byte temp data file,
# in a unique mktemp dir that is removed on EXIT (also on error/signal) and verified gone. Raw receipts -> results/m4-receipts/.
# Final JSON assembly (gpu_cores/chip/gpu_max_clock_mhz + receipt) is done by m4_finalize.py.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; R="$HERE/results"; RR="$R/m4-receipts"; mkdir -p "$RR"
FILE_BYTES=1500000000
SEED=20261208; COHORTS=300; WARMUPS=30
PROBE_TIMEOUT=900; COHORT_TIMEOUT=300
SSH=(ssh -n -o BatchMode=yes -o ConnectTimeout=15 m4)
X() { "${SSH[@]}" "$@"; }

D=""
remove_dir() {  # idempotent: remove the unique temp dir, then verify it is gone and record free space
  if [ -n "$D" ]; then
    X "rm -rf '$D'" || true
    { echo "dir: $D"; X "if [ -e '$D' ]; then echo STILL_PRESENT; else echo REMOVED; fi"; X 'df -k /System/Volumes/Data | tail -1'; date -u +%FT%TZ; } > "$RR/post_state.txt" 2>&1 || true
    cat "$RR/post_state.txt"
    D=""
  fi
}
cleanup() { local rc=$?; remove_dir; exit $rc; }
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

# ---- identity of what is being run (local copies; remote copies are re-hashed after upload)
( cd "$HERE" && shasum -a 256 m1probe.m cohort.c metalfamily.m run_m4.sh m4_finalize.py ) > "$RR/local_source_sha256.txt"
cat "$RR/local_source_sha256.txt"

# ---- unique safe temp dir (under $HOME on the Data volume, never inside any cache dir)
candidate=$(X 'mktemp -d "$HOME/m4probe.XXXXXX"')
if [[ ! $candidate =~ ^/Users/[a-zA-Z0-9._-]+/m4probe\.[a-zA-Z0-9]{6}$ ]]; then
  echo "unexpected remote temp path; refusing cleanup" >&2
  exit 1
fi
D=$candidate
echo "$D" > "$RR/remote_dir.txt"
scp -q "$HERE/m1probe.m" "$HERE/cohort.c" "$HERE/metalfamily.m" "m4:$D/"

# ---- host info (read-only)
X 'echo "date_utc: $(date -u +%FT%TZ)"; hostname; uptime; sysctl machdep.cpu.brand_string hw.model hw.memsize hw.ncpu hw.physicalcpu hw.logicalcpu hw.perflevel0.logicalcpu hw.perflevel1.logicalcpu hw.perflevel0.name hw.perflevel1.name kern.osproductversion kern.osversion hw.pagesize hw.l2cachesize hw.cachelinesize; sw_vers' > "$RR/host_sysctl.txt" 2>&1
X 'system_profiler SPDisplaysDataType -json 2>/dev/null' | python3 -c 'import json,sys; d=json.load(sys.stdin)["SPDisplaysDataType"]; [x.pop("spdisplays_ndrvs",None) for x in d]; print(json.dumps(d,indent=1))' > "$RR/system_profiler_gpu.json"
X 'ioreg -r -c AGXAccelerator -l | grep -E "\"model\"|gpu-core-count|gpu-gen|IOClass\"" ' > "$RR/ioreg_agx.txt" 2>&1 || true
X 'ioreg -r -c AppleARMIODevice -n pmgr -l | grep -E "\"voltage-states[0-9]+(-sram)?\" ="' > "$RR/ioreg_pmgr_voltage_states.txt" 2>&1
X 'pmset -g batt; pmset -g therm; pmset -g | grep -i -E "lowpowermode|powermode|sleep"; echo; ps -Ao pcpu,pmem,comm -r | head -12' > "$RR/power_load_pre.txt" 2>&1 || true
X 'df -k /System/Volumes/Data | tail -1; vm_stat | head -4; memory_pressure -Q 2>/dev/null | tail -2' > "$RR/pre_state.txt" 2>&1 || true
cat "$RR/pre_state.txt"

# ---- build (remote), hash source+binaries, record compiler
X "cd '$D' && clang --version | head -1 > cc.txt \
 && clang -O2 -fobjc-arc -framework Metal -framework Foundation m1probe.m -o m1probe \
 && clang -O2 -DFILE_BYTES=${FILE_BYTES}ull -o cohort cohort.c -lpthread \
 && clang -O2 -fobjc-arc -framework Metal -framework Foundation metalfamily.m -o metalfamily \
 && shasum -a 256 m1probe.m cohort.c metalfamily.m m1probe cohort metalfamily > sha.txt && cat cc.txt sha.txt" | tee "$RR/build_remote_sha256.txt"
for f in m1probe.m cohort.c metalfamily.m; do
  l=$(shasum -a 256 "$HERE/$f" | cut -d' ' -f1); r=$(X "shasum -a 256 '$D/$f'" | cut -d' ' -f1)
  [ "$l" = "$r" ] || { echo "source sha mismatch: $f"; exit 1; }
done
X "cd '$D' && ./metalfamily" > "$RR/metal_family.json"; cat "$RR/metal_family.json"

# ---- run helper: sampler records max observed size of the temp data file + free space while the run is in flight
run_one() {  # name, data-file, command...
  local name=$1 datafile=$2; shift 2
  X "date -u +%FT%TZ; uptime" > "$RR/${name}_start.txt"
  local t0; t0=$(date +%s)
  X "( : > '$D/${name}_sizes.txt'; while sleep 1; do s=\$(stat -f %z '$D/$datafile' 2>/dev/null || echo 0); echo \"\$(date +%s) \$s \$(df -k /System/Volumes/Data | tail -1 | awk '{print \$4}')\" >> '$D/${name}_sizes.txt'; done ) > /dev/null 2>&1 & echo \$! > '$D/${name}_sampler.pid'"
  set +e
  "$@" > "$RR/${name}_run.log" 2>&1
  local rc=$?
  set -e
  X "kill \$(cat '$D/${name}_sampler.pid') 2>/dev/null; true"
  local t1; t1=$(date +%s)
  X "date -u +%FT%TZ; uptime; ps -Ao pcpu,pmem,comm -r | head -8" > "$RR/${name}_end.txt"
  X "cat '$D/${name}_sizes.txt'" > "$RR/${name}_sizes.txt"
  echo "$name rc=$rc wall_s=$((t1 - t0))" | tee "$RR/${name}_rc.txt"
  cat "$RR/${name}_run.log" | tail -25
  return $rc
}

# ---- 1. m1probe (same protocol as M1: args scratch_dir out.json 1500000000)
run_one probe probe.bin timeout $((PROBE_TIMEOUT + 30)) "${SSH[@]}" \
  "cd '$D' && PROBE_HOST=m4-mac perl -e 'alarm $PROBE_TIMEOUT; exec @ARGV' ./m1probe '$D' '$D/m4-probe.json' $FILE_BYTES"
scp -q "m4:$D/m4-probe.json" "$R/m4-probe.raw.json"
X "if [ -e '$D/probe.bin' ]; then echo PROBE_FILE_STILL_PRESENT; else echo probe.bin removed by program; fi" | tee "$RR/probe_file_removed.txt"

# ---- 2. cohort (same protocol as M1: seed 20261208, 300 cohorts/row, 30 warmups), sequential after probe
X 'df -k /System/Volumes/Data | tail -1; uptime' > "$RR/cohort_pre_state.txt"
run_one cohort cohort.bin timeout $((COHORT_TIMEOUT + 30)) "${SSH[@]}" \
  "cd '$D' && PROBE_HOST=m4-mac COHORT_SRC_SHA=\$(shasum -a 256 cohort.c | cut -d' ' -f1) COHORT_BIN_SHA=\$(shasum -a 256 cohort | cut -d' ' -f1) COHORT_COMPILER=\"\$(cat cc.txt)\" perl -e 'alarm $COHORT_TIMEOUT; exec @ARGV' ./cohort '$D' '$D/m4-cohorts.json' $SEED $COHORTS $WARMUPS"
scp -q "m4:$D/m4-cohorts.json" "$R/m4-cohorts.raw.json"
X "if [ -e '$D/cohort.bin' ]; then echo COHORT_FILE_STILL_PRESENT; else echo cohort.bin removed by program; fi" | tee "$RR/cohort_file_removed.txt"

# ---- remove + verify the temp dir now (EXIT trap repeats this idempotently on any failure path), then assemble locally
remove_dir
grep -q '^REMOVED$' "$RR/post_state.txt" || { echo "temp dir NOT removed"; exit 1; }
python3 "$HERE/m4_finalize.py" "$R" "$FILE_BYTES" "$PROBE_TIMEOUT" "$COHORT_TIMEOUT" "$SEED" "$COHORTS" "$WARMUPS"
