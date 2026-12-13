#!/bin/bash
# 7B evals with Tim's text-trained gates (runs/7b_lam0.5) on the 4-bit
# LLaVA-OneVision-7B, in order:
#  1. NIAH at s0.25, completing s0.25/0.5/0.75 (75/50/25% retrieval heads;
#     s0.5 and s0.75 were run by niah_7b.sh)
#  2. VNBench video, 64 frames, at s0.5, s0.75, s0.25: text gates on video.
#     Full attention and the video-trained gates are run by others.
# Each config is skipped if done and resumed if partly done.
# A LaunchAgent (com.tinyml.eval-7b-textgates-video) reruns this at login
# until it finishes, and 5 min after it exits with an error.
P=$(cd "$(dirname "$0")/../.." && pwd); cd $P
PY=$P/mlx_vlm/.venv/bin/python
MODEL=$HOME/models/llava-onevision-qwen2-7b-ov-4bit
TEXT_GATES=$P/mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/7b_lam0.5/gates.npy
PLIST=$HOME/Library/LaunchAgents/com.tinyml.eval-7b-textgates-video.plist
LOCK=$P/results/.eval-7b-textgates-video.lock
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

if ! mkdir $LOCK 2>/dev/null; then
  if kill -0 "$(cat $LOCK/pid 2>/dev/null)" 2>/dev/null; then say "already running (pid $(cat $LOCK/pid)), exiting"; exit 0; fi
  say "taking over stale lock"
fi
echo $$ > $LOCK/pid
trap 'rm -rf $LOCK' EXIT
export HF_HUB_OFFLINE=1

busy() { ps -axo command | grep -Eq "^/[^ ]*Python[^ ]* .*(-m (videoqa\.inference|textqa\.inference|videoqa\.train_gates|mlx_vlm\.models\.qwen2\.duoattention\.train|mlx_vlm\.convert)|probe_train_memory)"; }
say "waiting for the GPU to be free"
while busy; do sleep 60; done

ok=1
name=7b_textgates_s0.25
say "NIAH $name start"
$PY -u -m textqa.inference --name $name --model $MODEL --samples 10 --sparsity 0.25 --gates $TEXT_GATES \
  >> results/niah/$name.log 2>&1 || ok=0
say "NIAH $name done | $(grep -E '^\[' results/niah/$name.log | tail -1)"

for s in 0.5 0.75 0.25; do
  name=7b_textgates_s$s
  say "VNBench $name start"
  $PY -u -m videoqa.inference --dataset vnbench --model $MODEL --name $name --sparsity $s --gates $TEXT_GATES \
    >> results/vnbench/${name}_f64.log 2>&1 || ok=0
  say "VNBench $name done | $(grep -E '^\[' results/vnbench/${name}_f64.log | tail -1)"
done

$PY -m textqa.evaluate results/niah/7b_full.jsonl results/niah/7b_textgates_s*.jsonl
$PY -m videoqa.evaluate results/vnbench/7b_textgates_s*.jsonl
if [ $ok = 1 ]; then
  rm -f $PLIST; launchctl bootout gui/$(id -u)/com.tinyml.eval-7b-textgates-video 2>/dev/null
  say "ALL DONE (login item removed)"
else
  say "FINISHED WITH ERRORS: login item kept, so it retries in 5 min / at next login"
  exit 1
fi
