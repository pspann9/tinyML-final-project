#!/bin/bash
# Pooled-head probe runner: VNBench 64 frames, the 3 retrieval tasks, 150 questions.
# Pops one line at a time from results/pooled_probe/queue.txt, so the queue can be
# edited while it runs, and runs exactly one model process at a time (nice'd,
# waiting while any other model job is on the GPU). Each run resumes if partly done.
# Queue line:  <name> <7b|05b> <sparsity> <text|video> [extra videoqa.inference flags]
#   e.g.  7b_textgates_s0.75_pool4bias 7b 0.75 text --pooled-p 4 --pool-bias
W=${W:-$(cd "$(dirname "$0")/../.." && pwd)}; cd $W
PY=$(cd "$(dirname "$0")/../.." && pwd)/mlx_vlm/.venv/bin/python
export PYTHONPATH=$W/mlx_vlm HF_HUB_OFFLINE=1
RUNS=$W/mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs
Q=results/pooled_probe/queue.txt
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
busy() { ps -axo command | grep -Eq "^/[^ ]*Python[^ ]* .*(-m (videoqa\.inference|videoqa\.pooled_probe|textqa\.inference|videoqa\.train_gates|mlx_vlm\.models\.qwen2\.duoattention\.train|mlx_vlm\.convert)|probe_train_memory)"; }

mkdir -p results/pooled_probe
while true; do
  line=$(grep -v '^\s*\(#\|$\)' $Q 2>/dev/null | head -1)
  [ -z "$line" ] && { say "queue empty"; exit 0; }
  # take it off the queue before running
  grep -vxF "$line" $Q > $Q.tmp; mv $Q.tmp $Q
  set -- $line; name=$1; size=$2; s=$3; gates=$4; shift 4
  case $size in
    7b) MODEL=$HOME/models/llava-onevision-qwen2-7b-ov-4bit; G=$RUNS/7b_lam0.5/gates.npy; [ $gates = video ] && G=$RUNS/7b_vnbench_f32_lam0.5/gates.npy ;;
    05b) MODEL=llava-hf/llava-onevision-qwen2-0.5b-ov-hf; G=$RUNS/lam0.5/gates.npy; [ $gates = video ] && G=$RUNS/vnbench_f32_lam0.5/gates.npy ;;
  esac
  while busy; do sleep 60; done
  say "$name start: $size s$s $gates $*"
  nice -n 10 $PY -u -m videoqa.inference --dataset vnbench --model $MODEL --name $name --sparsity $s --gates $G \
    --tasks ret_edit1 ret_insert1 ret_insert2 "$@" >> results/pooled_probe/${name}_f64.log 2>&1
  rc=$?
  say "$name done (exit $rc) | $(grep -E '^\[' results/pooled_probe/${name}_f64.log | tail -1)"
  echo "$line # exit $rc" >> results/pooled_probe/queue_done.txt
done
