#!/bin/bash
# Experiment 2 of the pooled-head probe: 7B, text gates, s0.75, VNBench 64 frames,
# with the training-free pooled-frame branch on the streaming heads.
# Runs one config at a time, waiting for the GPU; each resumes if partly done.
#   bash scripts/pooled_probe_7b.sh [config ...]   (default: all, in priority order)
W=/Users/parker/tinyML-final-project-pooled; cd $W
PY=/Users/parker/tinyML-final-project/mlx_vlm/.venv/bin/python
export PYTHONPATH=$W/mlx_vlm HF_HUB_OFFLINE=1
MODEL=$HOME/models/llava-onevision-qwen2-7b-ov-4bit
GATES=$W/mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/7b_lam0.5/gates.npy
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
busy() { ps -axo command | grep -Eq "^/[^ ]*Python[^ ]* .*(-m (videoqa\.inference|videoqa\.pooled_probe|textqa\.inference|videoqa\.train_gates|mlx_vlm\.models\.qwen2\.duoattention\.train|mlx_vlm\.convert)|probe_train_memory)"; }

flags() {  # macOS bash 3.2: no associative arrays
  case $1 in
    sanity_p0) echo "--pooled-p 0 --limit 6" ;;
    pool4) echo "--pooled-p 4" ;;
    pool4bias) echo "--pooled-p 4 --pool-bias" ;;
    recent512) echo "--recent-size 512" ;;
    pool1) echo "--pooled-p 1" ;;
    pool1bias) echo "--pooled-p 1 --pool-bias" ;;
    pool4pre) echo "--pooled-p 4 --pool-rope pre" ;;
    pool4prebias) echo "--pooled-p 4 --pool-rope pre --pool-bias" ;;
    *) echo "unknown config $1" >&2; exit 1 ;;
  esac
}
CONFIGS=${@:-sanity_p0 pool4 pool4bias recent512 pool1 pool1bias}

mkdir -p results/pooled_probe
for c in $CONFIGS; do
  while busy; do sleep 60; done
  name=7b_textgates_s0.75_$c
  say "$name start: $(flags $c)"
  nice -n 10 $PY -u -m videoqa.inference --dataset vnbench --model $MODEL --name $name --sparsity 0.75 --gates $GATES \
    --tasks ret_edit1 ret_insert1 ret_insert2 $(flags $c) >> results/pooled_probe/${name}_f64.log 2>&1
  say "$name done (exit $?) | $(grep -E '^\[' results/pooled_probe/${name}_f64.log | tail -1)"
done
