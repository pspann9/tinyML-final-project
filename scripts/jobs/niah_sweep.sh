#!/bin/bash
# NIAH text benchmark sweep: full attention + text-trained gates (runs/lam0.5)
# at 5 sparsities. Safe to rerun: textqa.inference skips prompts already
# answered. A LaunchAgent (~/Library/LaunchAgents/com.tinyml.niah-sweep.plist)
# reruns this at login until it finishes, then the script removes it.
P=$(cd "$(dirname "$0")/../.." && pwd); cd $P
PY=$P/mlx_vlm/.venv/bin/python
GATES=$P/mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/lam0.5/gates.npy
PLIST=$HOME/Library/LaunchAgents/com.tinyml.niah-sweep.plist
LOCK=$P/results/niah/.sweep.lock
export HF_HUB_OFFLINE=1  # model is already cached; don't need the network at boot
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

mkdir -p results/niah
if ! mkdir $LOCK 2>/dev/null; then
  if kill -0 "$(cat $LOCK/pid 2>/dev/null)" 2>/dev/null; then say "already running (pid $(cat $LOCK/pid)), exiting"; exit 0; fi
  say "taking over stale lock"
fi
echo $$ > $LOCK/pid
trap 'rm -rf $LOCK' EXIT

busy() { ps -axo command | grep -Eq "^/[^ ]*Python[^ ]* .*-m (videoqa\.inference|textqa\.inference|videoqa\.train_gates|mlx_vlm\.models\.qwen2\.duoattention\.train)"; }
say "waiting for the GPU (other eval/training jobs) to be free"
while busy; do sleep 60; done; sleep 60; while busy; do sleep 60; done

run() {  # name, extra args
  local name=$1; shift
  say "$name start"
  $PY -u -m textqa.inference --name $name "$@" >> results/niah/$name.log 2>&1
  local code=$?
  say "$name exit $code | $(grep -E '^\[' results/niah/$name.log | tail -1)"
  return $code
}
ok=1
run full || ok=0
for s in 0.5 0.75 0.25 0.875 1.0; do run textgates_s$s --sparsity $s --gates $GATES || ok=0; done
$PY -m textqa.evaluate results/niah/full.jsonl results/niah/textgates_s*.jsonl
if [ $ok = 1 ]; then
  rm -f $PLIST; launchctl bootout gui/$(id -u)/com.tinyml.niah-sweep 2>/dev/null
  say "ALL DONE (login item removed)"
else
  say "FINISHED WITH ERRORS: login item kept, so it retries at next login"
fi
