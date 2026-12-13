#!/bin/bash
# Gate training for 4-bit LLaVA-OneVision-7B on VNBench video, 200 steps,
# with the DuoAttention paper's lr 0.02 and lambda 0.05. 32 frames if that
# fits, otherwise 16. Queued after scripts/jobs/niah_7b.sh (the 7B NIAH eval):
#  1. wait for the 7B NIAH eval to finish and the GPU to be free
#  2. for 32 then 16 frames, a 4-step probe on the longest prompts (once;
#     kept in probe_f<N>.log). Over 16 GB a peak above ~11 GiB swaps; that
#     only slows it down, and the measured sec/step includes the slowdown,
#     so a frame count passes unless 200 steps would take over 20 h or the
#     peak is over 14.5 GiB (the Mac would be unusable)
#  3. train at the first frame count that passes (resuming from its last
#     checkpoint if there is one)
# A LaunchAgent (com.tinyml.train-7b-video) reruns this at login until it
# finishes, and 5 min after it exits with an error (e.g. a crash mid-run).
P=$(cd "$(dirname "$0")/../.." && pwd); cd $P
PY=$P/mlx_vlm/.venv/bin/python
MODEL=$HOME/models/llava-onevision-qwen2-7b-ov-4bit
RUNS=$P/mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs
run_name() { echo vnbench_7b_f$1_lr0.02_lam0.05; }
LOGS=$P/results/train_7b_video
PLIST=$HOME/Library/LaunchAgents/com.tinyml.train-7b-video.plist
NIAH_PLIST=$HOME/Library/LaunchAgents/com.tinyml.niah-7b.plist
LOCK=$LOGS/.lock
MAX_PEAK_GIB=14.5
MAX_HOURS=20
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
finish() { rm -f $PLIST; launchctl bootout gui/$(id -u)/com.tinyml.train-7b-video 2>/dev/null; say "$* (login item removed)"; exit 0; }

mkdir -p $LOGS
if ! mkdir $LOCK 2>/dev/null; then
  if kill -0 "$(cat $LOCK/pid 2>/dev/null)" 2>/dev/null; then say "already running (pid $(cat $LOCK/pid)), exiting"; exit 0; fi
  say "taking over stale lock"
fi
echo $$ > $LOCK/pid
trap 'rm -rf $LOCK' EXIT
export HF_HUB_OFFLINE=1

busy() { ps -axo command | grep -Eq "^/[^ ]*Python[^ ]* .*(-m (videoqa\.inference|textqa\.inference|videoqa\.train_gates|mlx_vlm\.models\.qwen2\.duoattention\.train|mlx_vlm\.convert)|probe_train_memory)"; }
say "1: waiting for the 7B NIAH eval to finish and the GPU to be free"
while [ -f $NIAH_PLIST ] || [ -d $P/results/niah/.7b.lock ] || busy; do sleep 60; done
[ -f $MODEL/config.json ] || finish "no 4-bit 7B model at $MODEL; nothing to train"

probe() {  # frames -> 0 if training at that many frames fits the limits
  local f=$1 log=$LOGS/probe_f$1.log
  if ! grep -q "^RESULT" $log 2>/dev/null; then
    local tries=$(grep -c "probe start: $f frames" $LOGS/train.log 2>/dev/null); tries=${tries:-0}
    if [ "$tries" -ge 3 ]; then say "2: $f-frame probe failed 3 times (see $log)"; return 1; fi
    say "2: probe start: $f frames, 4 steps on the longest prompts"
    $PY -u scripts/jobs/probe_train_memory.py vnbench $f 4 $MODEL >> $log 2>&1
    grep -q "^RESULT" $log || { say "2: $f-frame probe crashed (see $log); launchd retries in 5 min"; exit 1; }
  fi
  local result=$(grep "^RESULT" $log | tail -1)
  local peak=$(echo "$result" | sed -E 's/.*peak=([0-9.]+).*/\1/')
  local sps=$(echo "$result" | sed -E 's/.*sec\/step=([0-9.]+).*/\1/')
  local hours=$(awk "BEGIN{printf \"%.1f\", $sps * 200 / 3600}")
  say "2: $f frames: peak $peak GiB, $sps s/step -> about $hours h for 200 steps"
  awk "BEGIN{exit !($peak > $MAX_PEAK_GIB)}" && { say "2: $f frames: peak over $MAX_PEAK_GIB GiB"; return 1; }
  awk "BEGIN{exit !($hours > $MAX_HOURS)}" && { say "2: $f frames: over $MAX_HOURS h"; return 1; }
  return 0
}

FRAMES=
for f in 32 16; do  # a run already started keeps its frame count
  [ -f $RUNS/$(run_name $f)/checkpoint.safetensors ] && { FRAMES=$f; break; }
done
if [ -z "$FRAMES" ]; then
  for f in 32 16; do probe $f && { FRAMES=$f; break; }; done
  [ -z "$FRAMES" ] && finish "2: neither 32 nor 16 frames fits; NOT training"
fi
RUN=$(run_name $FRAMES); RUN_DIR=$RUNS/$RUN

ARGS="--dataset vnbench --frames $FRAMES --steps 200 --lr 0.02 --reg-weight 0.05 --model $MODEL --run-name $RUN"
[ -f $RUN_DIR/checkpoint.safetensors ] && ARGS="$ARGS --resume"
say "3: training $RUN ${ARGS##*--run-name $RUN}"
$PY -u -m videoqa.train_gates $ARGS >> $LOGS/train_stdout.log 2>&1
code=$?
if [ $code = 0 ] && [ -f $RUN_DIR/gates.npy ]; then
  finish "ALL DONE: $(tail -2 $RUN_DIR/log.txt | head -1)"
fi
say "3: training exited $code at $(grep '^step' $RUN_DIR/log.txt 2>/dev/null | tail -1 | cut -d: -f1); launchd resumes it in 5 min"
exit 1
