#!/bin/bash
# Combined M4 A/B matrix: one binary (TracePolicy + ExpertPrefetch + PressureAdaptive), one deduplicated grid.
#
#   bash m4_combined.sh SRC_DIR [OUT_DIR]             run the matrix
#   bash m4_combined.sh --summarize SRC_DIR OUT_DIR   re-run policy_sim + summary.md over an existing OUT_DIR (no engine runs)
#     SRC_DIR  checkout of branch Combined on the M4 (needs phase2/tests/dflash2_decode/build_full.sh, tools/expert_trace/,
#              tools/m4_combined/summary.py)
#     OUT_DIR  default ~/m1moe/combined/runs_<UTC stamp>; must not exist and must not contain "opus23" (busy guard)
# Copy this script to ~/m1moe/combined/ and run it from there. Like whole_workers.sh it waits for the M4 to be idle (no AGY
# runner/engine), records the background fetcher state per run (<tag>.fetch) and re-runs any run that overlapped a foreign
# process (up to 3 tries, earlier tries kept in contaminated/).
#
# Grid (W1 command shape of whole_workers.sh, 5 native turns, whole-expert LRU, 8 IO workers). A cell is (arm, budget):
#   arm in {plain, spec(k=4)}, budget in {8192, 12288} MiB  ->  4 cells x 4 modes = 16 core runs
#   off    no feature flag: the shared baseline for prefetch, trace AND pressure-adapt (PressureAdaptive's "noadapt")
#   trace  --expert-trace (TracePolicy)
#   la1    --target-whole-prefetch lookahead        --target-whole-prefetch-depth 1 (ExpertPrefetch core grid)
#   lr1    --target-whole-prefetch lookahead-remix  --target-whole-prefetch-depth 1
# Mode order rotates per cell (Latin square: every mode runs first, second, third and last once) so slow drift
# (thermal, page cache, SSD state) does not line up with a mode. One warm-up run (spec, 8 GiB, off; not in the summary) goes first.
# Then the PressureAdaptive arms, spec 12 GiB rep 1 only, after the core grid (their script times come from the 12 GiB spec `off`
# run's wall; the floor is 25% of its slot count):
#   pidle   --target-pressure-adapt (OS source, nothing else running)
#   pwarn   adapt + warn fraction 0.5 + script "W30:warn,W70:normal"
#   pcrit   adapt + floor slots + script "W30:warn,W50:critical,W70:normal"
#   la1pw   combined parity arm: la1 prefetch + the pwarn adapt flags (is prefetch's live cap / resize quiesce OK under shrink?)
#   bloff   no flag; mem_balloon 9216 MiB (mlock) started after turn 1 of the run, killed at its end (pauses the fetcher; fine)
#   blon    adapt + floor slots, same balloon (OS pressure source)
# Balloon runs are followed by a settle wait (<= 90 s, OS pressure level back to normal for 10 s). Every run also records a 1 Hz
# system sample (<tag>.sys: epoch level swap_MiB compressor_pages pageouts swapouts swapins) and <tag>.events.
# Then, only while elapsed < SOFT_S: a second rep (opposite order) of the best parity-clean 8 GiB prefetch arm and of its baseline.
#
# Wall clock: HARD_S = 75 min counts from script start, including the 3 min idle wait and the build. No run starts after it,
# and every run is clipped to the time left (timeout min(TMO, HARD_S - elapsed)), so the script ends by 75 min + summary (~1 min).
#
# Estimated time (nominal 2.0-3.0 min/run for the core grid from the two branches' own M4 notes, ~1-1.5 min for the 12 GiB spec
# pressure runs from PressureAdaptive's notes; [INFERENCE], not measured on this binary):
#   warm 3 + 16 core x ~2.5 + 5 PA x ~1.5 + 2 balloon x ~1.5 + ~3 settle + 2 optional x ~2.5 + 3 idle + 0.2 build + 1 sim/summary
#   ~  62-68 min;   cap 75 min (the optional reps are what the cap drops first).
set -uo pipefail

SUMMARIZE=0
if [ "${1:-}" = "--summarize" ]; then SUMMARIZE=1; shift; fi
if [ $# -lt 1 ] || [ ! -f "$1/phase2/tests/dflash2_decode/build_full.sh" ] || [ ! -f "$1/tools/m4_combined/summary.py" ]; then
  echo "usage: bash m4_combined.sh SRC_DIR [OUT_DIR] | --summarize SRC_DIR OUT_DIR" >&2; exit 2
fi
SRC=$(cd "$1" && pwd -P)
if [ "$SUMMARIZE" = 1 ]; then
  [ -d "${2:-}" ] || { echo "--summarize needs an existing OUT_DIR" >&2; exit 2; }
  OUT=$(cd "$2" && pwd -P)
else
  OUT=${2:-$HOME/m1moe/combined/runs_$(date -u +%Y%m%dT%H%M%SZ)}
  [ -e "$OUT" ] && { echo "OUT_DIR $OUT exists" >&2; exit 2; }
  mkdir -p "$OUT/contaminated" || exit 2
  OUT=$(cd "$OUT" && pwd -P)
fi
case "$OUT" in *opus23*) echo "OUT_DIR must not contain 'opus23' (another agent's busy guard matches it)" >&2; exit 2 ;; esac

BIN_DIR=$OUT/bin                       # new build, never an existing bin dir
BIN=$BIN_DIR/dflash2_run
R=~/m1moe/receipts/target-a-proof-m4-NDalipQT; DRAFT_Q4=~/m4proof.ShbTB2df/spec/q4
REF=~/m1moe/self-spec-3b-m4/full_runs/split_exact_lockstep_12g.json
WORKERS=8
TMO=${TMO:-450}                        # per-run timeout (s), further clipped to the time left before HARD_S
SOFT_S=${SOFT_S:-3600}                 # optional second reps start only before this
HARD_S=${HARD_S:-4500}                 # absolute cap from script start
WARM=${WARM:-1}
IDLE_S=${IDLE_S:-180}                  # initial continuous-quiet requirement
QUIET_S=${QUIET_S:-20}                 # per-run continuous-quiet requirement
BALLOON=${BALLOON:-$HOME/m1moe/self-spec-3b-m4/mem_balloon}   # refuses more than 9216 MiB
BALLOON_MIB=${BALLOON_MIB:-9216}
BALLOON_AFTER_TURNS=${BALLOON_AFTER_TURNS:-1}   # start the balloon once this many of the 5 turns are in the run JSON
SETTLE_S=${SETTLE_S:-90}
W30=12.00 W50=20.00 W70=27.00 CAP=5659 FLOOR=1414   # fallbacks; replaced by derive_pa after the 12 GiB spec baseline (see derived.txt)
T_START=$(date +%s)
elapsed() { echo $(( $(date +%s) - T_START )); }
log() { echo "$(date +%H:%M:%S) $*"; }
foreign() { pgrep -fl "dflash2_run|self_spec_3b|run_p[0-9]|run_whole|run_accept|run_rank|mem_balloon|run_sweep" | grep -v -F "$OUT" | wc -l | tr -d " "; }
wait_quiet() {  # seconds of continuous quiet required; gives up at the hard cap
  local q=0
  while [ $q -lt "$1" ]; do
    [ "$(elapsed)" -ge "$HARD_S" ] && return 1
    if [ "$(foreign)" = 0 ]; then q=$((q + 5)); else q=0; fi
    sleep 5
  done
}
fetch_state() {  # fetcher child pid/stat (T = stopped) + last fetch.log line
  date +%H:%M:%S; ps -axo pid=,stat=,comm= | grep -E "aria2c$|[ /]uv$" || echo "no fetcher child"
  tail -1 ~/m1moe/opus23-ext/fetch.log 2>/dev/null
}

pressure_level() { sysctl -n kern.memorystatus_vm_pressure_level 2>/dev/null || echo 0; }   # 1 normal, 2 warn, 4 critical
settle() {  # wait (max $1 s) until the OS reports normal pressure for 10 s in a row
  local ok=0 t=0
  while [ $ok -lt 10 ] && [ "$t" -lt "$1" ]; do
    if [ "$(pressure_level)" = 1 ]; then ok=$((ok + 1)); else ok=0; fi
    sleep 1; t=$((t + 1))
  done
}
sample() {  # 1 Hz: epoch level swap_used_mib compressor_pages pageouts swapouts swapins
  while :; do
    local lvl swp
    lvl=$(pressure_level)
    swp=$(sysctl -n vm.swapusage 2>/dev/null | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
    vm_stat | awk -v t="$(date +%s)" -v l="$lvl" -v s="${swp:-0}" '
      { v = $NF; gsub(/\./, "", v) }
      /occupied by compressor/ { c = v } /^Pageouts/ { po = v } /^Swapouts/ { so = v } /^Swapins/ { si = v }
      END { printf "%s %s %s %s %s %s %s\n", t, l, s, c, po, so, si }' >> "$1"
    sleep 1
  done
}
nruns() { python3 -c 'import json,sys
try: print(len(json.load(open(sys.argv[1]))["runs"]))
except Exception: print(0)' "$1" 2>/dev/null || echo 0; }
derive_pa() {  # script times (30/50/70% of the 12 GiB spec baseline wall) and floor (25% of its slots)
  local d
  d=$(python3 - "$OUT/spec_12288__off__r1.json" <<'PY' 2>/dev/null
import json, sys
d = json.load(open(sys.argv[1]))
wall = sum(r['turn_wall_s'] for r in d['runs']); cap = d['target_startup']['low_slot_capacity']
print("%.2f %.2f %.2f %d" % (0.30 * wall, 0.50 * wall, 0.70 * wall, cap))
PY
  ) && [ -n "$d" ] && read -r W30 W50 W70 CAP <<< "$d" || echo "baseline JSON unreadable: using fallback script times" > "$OUT/derived_fallback.txt"
  FLOOR=$(( CAP / 4 ))
  echo "W30=$W30 W50=$W50 W70=$W70 CAP=$CAP FLOOR=$FLOOR" > "$OUT/derived.txt"
  log "pressure script times: warn@${W30}s critical@${W50}s normal@${W70}s; slots=$CAP floor=$FLOOR"
}

# Extra engine flags for a mode. Add a case here to fold another feature into the grid.
mode_args() {  # mode tag
  local warn="--target-pressure-adapt --target-pressure-warn-fraction 0.5 --target-pressure-script ${W30}:warn,${W70}:normal"
  case $1 in
    off|bloff) ;;
    trace) echo "--expert-trace $OUT/$2.xtrace.gz" ;;
    la[1-4]) echo "--target-whole-prefetch lookahead --target-whole-prefetch-depth ${1#la}" ;;
    lr[1-4]) echo "--target-whole-prefetch lookahead-remix --target-whole-prefetch-depth ${1#lr}" ;;
    pidle) echo "--target-pressure-adapt" ;;
    pwarn) echo "$warn" ;;
    pcrit) echo "--target-pressure-adapt --target-pressure-floor-slots $FLOOR --target-pressure-script ${W30}:warn,${W50}:critical,${W70}:normal" ;;
    blon) echo "--target-pressure-adapt --target-pressure-floor-slots $FLOOR" ;;
    la1pw) echo "--target-whole-prefetch lookahead --target-whole-prefetch-depth 1 $warn" ;;
    *) echo "bad mode $1" >&2; return 1 ;;
  esac
}

# run TAG ARM BUDGET MODE [optional]
run() {
  local tag=$1 arm=$2 budget=$3 mode=$4 opt=${5:-} try balloon=0
  case $mode in bloff|blon) balloon=1 ;; esac
  if [ -n "$opt" ] && [ "$(elapsed)" -ge "$SOFT_S" ]; then log "skip optional $tag (elapsed $(elapsed)s)"; return 0; fi
  for try in 1 2 3; do
    wait_quiet "$QUIET_S" || { log "skip $tag: hard cap"; return 1; }
    local left=$(( HARD_S - $(elapsed) )); [ "$left" -lt 60 ] && { log "skip $tag: hard cap"; return 1; }
    local tmo=$TMO; [ "$left" -lt "$tmo" ] && tmo=$left
    local out=$OUT/$tag.json mon=$OUT/$tag.foreign ev=$OUT/$tag.events sys=$OUT/$tag.sys rdy=$OUT/$tag.balloon_ready
    : > "$mon"; : > "$ev"; : > "$sys"; rm -f "$rdy" "$out"
    local cmd=("$BIN" "$R/packs/base" "$R/inputs/draft-meta" "$out" --arm "$arm" --target-dense --target-deferred --target-b1-affine
               --profile-target --target-split exact "$R/packs/split" "$budget" 384 --target-force-exact-split --target-whole-expert-lru
               --ordered-turns "$R/inputs/native-turns.json" --draft-packed "$DRAFT_Q4" --draft-bits 4 --target-io-workers "$WORKERS")
    if [ "$arm" = spec ]; then cmd+=(--k 4 --draft-batch-head --target-tile-limit 5 --prefix-commit --final-tail-mma); else cmd+=(--target-tile-limit 8); fi
    local extra; extra=$(mode_args "$mode" "$tag") || return 1
    # ENGINE_EXTRA: flags applied to every arm (CombinedLane2 on the M4: --target-exact-event-cb --target-b1-hc 7)
    # shellcheck disable=SC2206
    cmd+=($extra ${ENGINE_EXTRA:-})
    ( while sleep 5; do [ "$(foreign)" != 0 ] && date +%H:%M:%S >> "$mon"; done ) & local mpid=$!
    sample "$sys" & local spid=$!
    local t0; t0=$(date +%s)
    fetch_state > "$OUT/$tag.fetch"
    echo "engine_start=$t0" >> "$ev"
    timeout "$tmo" "${cmd[@]}" > "$OUT/$tag.log" 2>&1 & local epid=$!
    local bpid="" bstate=0   # balloon: 0 not started, 1 starting, 2 ready, 3 died early
    while kill -0 "$epid" 2>/dev/null; do
      if [ "$balloon" = 1 ] && [ $bstate = 0 ] && [ "$(nruns "$out")" -ge "$BALLOON_AFTER_TURNS" ]; then
        echo "balloon_start=$(date +%s)" >> "$ev"
        "$BALLOON" "$BALLOON_MIB" "$rdy" > "$OUT/$tag.balloon.log" 2>&1 & bpid=$!
        bstate=1
      fi
      if [ $bstate = 1 ]; then
        if [ -s "$rdy" ]; then echo "balloon_ready=$(date +%s)" >> "$ev"; bstate=2
        elif ! kill -0 "$bpid" 2>/dev/null; then echo "balloon_exit_early=$(date +%s)" >> "$ev"; bstate=3; fi
      fi
      sleep 1
    done
    wait "$epid"; local rc=$?
    echo "engine_end=$(date +%s)" >> "$ev"
    [ "$balloon" = 1 ] && [ $bstate = 0 ] && echo "balloon_never_started" >> "$ev"
    if [ -n "$bpid" ]; then kill -TERM "$bpid" 2>/dev/null; wait "$bpid" 2>/dev/null; echo "balloon_stopped=$(date +%s)" >> "$ev"; fi
    { echo "-- end"; fetch_state; } >> "$OUT/$tag.fetch"
    kill $spid $mpid 2>/dev/null; wait $spid $mpid 2>/dev/null
    local hits; hits=$(wc -l < "$mon" | tr -d " ")
    log "tag=$tag try=$try rc=$rc wall_s=$(( $(date +%s) - t0 )) balloon_state=$bstate foreign_samples=$hits elapsed=$(elapsed)"
    [ "$balloon" = 1 ] && settle "$SETTLE_S"
    [ "$hits" = 0 ] && return 0
    mv "$out" "$OUT/contaminated/${tag}_try$try.json" 2>/dev/null
    mv "$sys" "$OUT/contaminated/${tag}_try$try.sys" 2>/dev/null
    mv "$OUT/$tag.xtrace.gz" "$OUT/contaminated/${tag}_try$try.xtrace.gz" 2>/dev/null
  done
  return 1
}

cell_run() { run "$1_$2__$3__r$4" "$1" "$2" "$3" "${5:-}"; }   # ARM BUDGET MODE REP [optional]

finish() {  # policy_sim over the traces, artifacts bundle, summary.md
  local HAVE_SIM=0 f traces=() files=() simflag=()
  cd "$OUT" || return 1
  for f in ./*__trace__r*.xtrace.gz; do [ -e "$f" ] && traces+=("$f"); done
  if [ ${#traces[@]} -gt 0 ] && python3 -c "import numpy" 2>/dev/null; then
    python3 "$SRC/tools/expert_trace/policy_sim.py" "${traces[@]}" --json-dir "$OUT" --jobs 4 \
        --out-md "$OUT/policy_sim.md" --out-json "$OUT/policy_sim.json" > /dev/null 2> "$OUT/policy_sim.err" && HAVE_SIM=1
  fi
  for f in ./*__trace__*.xtrace.gz ./*__trace__*.json ./*__off__*.json ./*__p[a-z]*__*.json ./*__bl*__*.json ./*__la1pw__*.json \
           ./*.sys ./*.events derived.txt policy_sim.md policy_sim.json; do [ -e "$f" ] && files+=("$f"); done
  [ ${#files[@]} -gt 0 ] && tar czf artifacts.tgz "${files[@]}" 2>/dev/null
  [ "$HAVE_SIM" = 1 ] && simflag=(--have-sim)
  python3 "$SRC/tools/m4_combined/summary.py" summary "$OUT" "$REF" ${simflag[@]+"${simflag[@]}"} > "$OUT/summary.md"
  log "elapsed $(elapsed)s; summary: $OUT/summary.md (policy_sim: $HAVE_SIM)"
}

if [ "$SUMMARIZE" = 1 ]; then finish; exit 0; fi

log "waiting for ${IDLE_S} s idle"; wait_quiet "$IDLE_S" || { log "never idle"; exit 1; }
log "build $SRC -> $BIN_DIR"
( cd "$SRC" && bash phase2/tests/dflash2_decode/build_full.sh "$BIN_DIR" --timing --packed-affine ) > "$OUT/build.log" 2>&1
if [ ! -x "$BIN" ]; then log "BUILD FAILED, see $OUT/build.log"; tail -20 "$OUT/build.log"; exit 1; fi
( cd "$SRC" && git rev-parse HEAD 2>/dev/null; git status --short 2>/dev/null | head -20 ) > "$OUT/source_state.txt" 2>&1
shasum -a 256 "$BIN" > "$OUT/binary.sha256"
log "start (hard cap ${HARD_S}s, soft ${SOFT_S}s)"

[ "$WARM" = 1 ] && run warm_spec_8192 spec 8192 off

# Core grid: cells in order; the mode order rotates by the cell index.
MODES=(off trace la1 lr1)
CELLS=("plain 8192" "spec 8192" "plain 12288" "spec 12288")
c=0
for cell in "${CELLS[@]}"; do
  read -r arm budget <<< "$cell"
  for j in 0 1 2 3; do cell_run "$arm" "$budget" "${MODES[$(( (j + c) % 4 ))]}" 1; done
  c=$((c + 1))
done

# PressureAdaptive arms: spec 12 GiB, rep 1 (script times come from the 12 GiB spec baseline above).
if [ -e "$OUT/spec_12288__off__r1.json" ]; then derive_pa; else log "no 12 GiB spec baseline: pressure script times are fallbacks"; fi
for m in pidle pwarn pcrit la1pw; do cell_run spec 12288 "$m" 1; done
if [ -x "$BALLOON" ]; then
  for m in bloff blon; do cell_run spec 12288 "$m" 1; done
else
  log "no executable mem_balloon at $BALLOON: balloon arms skipped"
fi

# Second rep of the best parity-clean 8 GiB prefetch arm and of its baseline, opposite order to rep 1 (optional).
read -r BEST_ARM BEST_MODE < <(python3 "$SRC/tools/m4_combined/summary.py" best "$OUT" "$REF")
if [ -n "${BEST_ARM:-}" ]; then
  log "best 8 GiB prefetch arm: $BEST_ARM $BEST_MODE"
  if [ "$OUT/${BEST_ARM}_8192__off__r1.json" -ot "$OUT/${BEST_ARM}_8192__${BEST_MODE}__r1.json" ]; then
    cell_run "$BEST_ARM" 8192 "$BEST_MODE" 2 opt; cell_run "$BEST_ARM" 8192 off 2 opt   # baseline ran first in rep 1
  else
    cell_run "$BEST_ARM" 8192 off 2 opt; cell_run "$BEST_ARM" 8192 "$BEST_MODE" 2 opt
  fi
else
  log "no parity-clean prefetch arm at 8 GiB; no second rep"
fi
log "ENGINE_RUNS_DONE elapsed_s=$(elapsed)"
finish
cat "$OUT/summary.md"
log COMBINED_DONE
