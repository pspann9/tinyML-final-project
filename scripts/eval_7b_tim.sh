#!/bin/bash
# 7B evals with Tim's gates, on the 4-bit LLaVA-OneVision-7B. In order, each
# skipped if already done (reruns resume a partly done config):
#  1. NIAH, text gates (runs/7b_lam0.5) at s0.25, completing s0.25/0.5/0.75
#     (75/50/25% retrieval heads; s0.5 and s0.75 were run by niah_7b.sh)
#  2. VNBench, 64 frames: full attention, then the video gates
#     (runs/7b_vnbench_f32_lam0.5) at s0.5, s0.75, s0.25
# A LaunchAgent (com.tinyml.eval-7b-tim) reruns this at login until it
# finishes, and 5 min after it exits with an error.
P=/Users/parker/tinyML-final-project; cd $P
PY=$P/mlx_vlm/.venv/bin/python
MODEL=$HOME/models/llava-onevision-qwen2-7b-ov-4bit
RUNS=$P/mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs
TEXT_GATES=$RUNS/7b_lam0.5/gates.npy
VIDEO_GATES=$RUNS/7b_vnbench_f32_lam0.5/gates.npy
PLIST=$HOME/Library/LaunchAgents/com.tinyml.eval-7b-tim.plist
LOCK=$P/results/.eval-7b-tim.lock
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
niah() {  # name, extra args
  local name=$1; shift
  say "NIAH $name start"
  $PY -u -m textqa.inference --name $name --model $MODEL --samples 10 "$@" >> results/niah/$name.log 2>&1 || ok=0
  say "NIAH $name done | $(grep -E '^\[' results/niah/$name.log | tail -1)"
}
vnbench() {  # name, extra args
  local name=$1; shift
  say "VNBench $name start"
  $PY -u -m videoqa.inference --dataset vnbench --model $MODEL --name $name "$@" >> results/vnbench/${name}_f64.log 2>&1 || ok=0
  say "VNBench $name done | $(grep -E '^\[' results/vnbench/${name}_f64.log | tail -1)"
}

niah 7b_textgates_s0.25 --sparsity 0.25 --gates $TEXT_GATES
vnbench 7b_full
for s in 0.5 0.75 0.25; do vnbench 7b_vnbench_f32gates_s$s --sparsity $s --gates $VIDEO_GATES; done

$PY -m textqa.evaluate results/niah/7b_full.jsonl results/niah/7b_textgates_s*.jsonl
$PY -m videoqa.evaluate results/vnbench/7b_*.jsonl
if [ $ok = 1 ]; then
  rm -f $PLIST; launchctl bootout gui/$(id -u)/com.tinyml.eval-7b-tim 2>/dev/null
  say "ALL DONE (login item removed)"
else
  say "FINISHED WITH ERRORS: login item kept, so it retries in 5 min / at next login"
  exit 1
fi
