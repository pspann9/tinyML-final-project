#!/bin/bash
# Run by the LaunchAgent com.tinyml.multipolicy-queue (see
# scripts/jobs/install_multipolicy_launchagent.sh): runs the multi-policy queue
# from the frozen run worktree $RUN_ROOT under caffeinate -i, so it survives
# the terminal session ending and the Mac idling.
#  - lock dir with a pid check: a second copy exits at once
#  - exit 0 when the queue is empty: the plist is removed (login item gone)
#  - exit 1 otherwise (crash, error, killed): launchd reruns it 5 min later,
#    and at login
# Everything goes to $RUN_ROOT/results/multipolicy/runner.log (the runner
# writes a HEARTBEAT line every 5 min and ERROR lines on failures).
: "${RUN_ROOT:?set RUN_ROOT to the frozen run worktree}"
cd "$RUN_ROOT" || exit 1
OUT=$RUN_ROOT/results/multipolicy
LOG=$OUT/runner.log
PLIST=$HOME/Library/LaunchAgents/com.tinyml.multipolicy-queue.plist
LOCK=$OUT/.launchd.lock
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
mkdir -p $OUT
if ! mkdir $LOCK 2>/dev/null; then
  if kill -0 "$(cat $LOCK/pid 2>/dev/null)" 2>/dev/null; then say "launchd wrapper: already running (pid $(cat $LOCK/pid)), exiting"; exit 0; fi
  say "launchd wrapper: taking over stale lock"
fi
echo $$ > $LOCK/pid
trap 'rm -rf $LOCK' EXIT
export HF_HUB_OFFLINE=1 RUN_ROOT
say "launchd wrapper: start (RUN_ROOT=$RUN_ROOT, commit $(git -C $RUN_ROOT rev-parse --short HEAD 2>/dev/null))"
caffeinate -i /usr/bin/env python3 $RUN_ROOT/scripts/jobs/multipolicy_runner.py >> $LOG 2>&1
code=$?
left=$(grep -cvE '^\s*(#|$)' $OUT/queue.txt 2>/dev/null); left=${left:-0}
if [ "$left" = 0 ]; then
  say "launchd wrapper: queue finished; removing the LaunchAgent"
  rm -f $PLIST; launchctl bootout gui/$(id -u)/com.tinyml.multipolicy-queue 2>/dev/null
  exit 0
fi
say "ERROR launchd wrapper: runner exited $code with $left jobs left; launchd retries in 5 min"
exit 1
