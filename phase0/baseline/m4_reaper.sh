#!/bin/bash
# Remote watchdog on the M4: m4_reaper.sh DIR TOKEN LEASE_S HARD_S
# Removes DIR (and only DIR) when the controller's lease (DIR/lease mtime) goes stale, the hard deadline passes,
# or DIR/.cleanup_now appears. Kills only processes whose command line contains "DIR/". Validated: path regex + owner token.
D=$1; TOKEN=$2; LEASE=$3; HARD=$4
LOG="$D.reaper.log"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
dir_ok() { [[ ${D%/*} == "$HOME" && ${D##*/} =~ ^m4baseline\.[A-Za-z0-9]{6}$ ]]; }
if ! dir_ok; then echo "bad dir" >&2; exit 2; fi
[ "$(cat "$D/.owner" 2>/dev/null)" = "$TOKEN" ] || { echo "bad token" >&2; exit 2; }
start=$(date +%s)
log "reaper start dir=$D lease=${LEASE}s hard=${HARD}s pid=$$"
while :; do
  sleep 10
  [ -d "$D" ] || { log "dir gone; reaper exit"; exit 0; }
  now=$(date +%s)
  reason=""
  [ -e "$D/.cleanup_now" ] && reason="cleanup requested"
  age=$(( now - $(stat -f %m "$D/lease" 2>/dev/null || echo 0) ))
  [ "$age" -gt "$LEASE" ] && reason="lease stale ${age}s"
  [ $(( now - start )) -gt "$HARD" ] && reason="hard deadline ${HARD}s"
  [ -z "$reason" ] && continue
  log "cleanup: $reason"
  touch "$D/.cleanup_now"
  for i in 1 2 3 4; do   # let watchers terminate their own groups first
    pids=$(pgrep -f "$D/" | grep -v "^$$\$" || true)
    [ -z "$pids" ] && break
    kill -TERM $pids 2>/dev/null; sleep 5
  done
  pids=$(pgrep -f "$D/" | grep -v "^$$\$" || true)
  [ -n "$pids" ] && { log "SIGKILL leftovers: $pids"; kill -KILL $pids 2>/dev/null; sleep 1; }
  if dir_ok && [ "$(cat "$D/.owner" 2>/dev/null)" = "$TOKEN" ]; then
    rm -rf "$D"
  fi
  if [ -e "$D" ]; then log "STILL_PRESENT after rm"; else log "REMOVED"; fi
  log "df: $(df -k /System/Volumes/Data | tail -1)"
  exit 0
done
