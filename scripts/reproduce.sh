#!/bin/bash
# One command to set up, run the experiments and make the results table.
#
#   bash scripts/reproduce.sh            quick check: 0.5B model, 4K-token NIAH and 10 VNBench questions (~40 min)
#   bash scripts/reproduce.sh full       the 7B results in the README (about a day)
#   bash scripts/reproduce.sh full 05b   the 0.5B results in the README
#
# For each model it runs full attention and DuoAttention with the committed
# text-trained and video-trained gates at 75%, 50% and 25% retrieval heads, on
# NIAH (text) and on VNBench retrieval (video, skipped if the videos are not in
# data/vnbench; see scripts/get_data.sh). Results go to
# results/{niah,vnbench}/repro_*.jsonl and the table to results/repro_SUMMARY.md,
# which also compares every prompt with the committed results.
# Rerunning resumes: prompts already answered are skipped.
set -e
P=$(cd "$(dirname "$0")/.." && pwd); cd $P
MODE=${1:-quick}
M=${2:-$([ "$MODE" = full ] && echo 7b || echo 05b)}
PY=$P/mlx_vlm/.venv/bin/python
RUNS=mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs
say() { echo "[$(date '+%H:%M:%S')] $*"; }

case $M in  # SAMPLES: NIAH prompts per (task, length), as in the committed runs
  05b) MODEL=llava-hf/llava-onevision-qwen2-0.5b-ov-hf; SAMPLES=30
       TEXT_GATES=$RUNS/lam0.5/gates.npy; VIDEO_GATES=$RUNS/vnbench_f32_lam0.5/gates.npy ;;
  7b)  MODEL=${MODEL_7B:-$HOME/models/llava-onevision-qwen2-7b-ov-4bit}; SAMPLES=10
       TEXT_GATES=$RUNS/7b_lam0.5/gates.npy; VIDEO_GATES=$RUNS/7b_vnbench_f32_lam0.5/gates.npy ;;
  *) echo "model must be 05b or 7b"; exit 1 ;;
esac
case $MODE in
  quick) NIAH_ARGS="--lengths 4096 --samples $SAMPLES"; VIDEO_ARGS="--limit 10" ;;
  full)  NIAH_ARGS="--samples $SAMPLES";                VIDEO_ARGS="" ;;
  *) echo "usage: bash scripts/reproduce.sh [quick|full] [05b|7b]"; exit 1 ;;
esac

say "1/5 environment"
# Run setup unless the environment actually works (a venv can exist but be broken)
$PY -c "import mlx_vlm, pytest" 2>/dev/null || bash scripts/setup.sh

say "2/5 unit tests"
# test_rsc_outputs_bit_identical_* compares against outputs recorded on one machine; exact equality doesn't hold across Macs
$PY -m pytest -q -m "not slow" -p no:cacheprovider --deselect tests/test_sparse_d.py::test_rsc_outputs_bit_identical_to_8ac63c9

say "3/5 model ($M)"
[ $M = 7b ] && bash scripts/get_model.sh "$MODEL"

say "4/5 experiments"
VIDEO=1
bash scripts/get_data.sh || { VIDEO=0; say "no VNBench videos: running NIAH only"; }
run() {  # name, args for both benchmarks
  local name=repro_${M}_$1; shift
  local log=results/niah/$name.log
  say "  NIAH $name (log: $log)"
  $PY -u -m textqa.inference --name $name --model $MODEL $NIAH_ARGS "$@" >> $log 2>&1 || { tail -20 $log; exit 1; }
  if [ $VIDEO = 1 ]; then
    log=results/vnbench/$name.log
    say "  VNBench $name (log: $log)"
    $PY -u -m videoqa.inference --dataset vnbench --name $name --model $MODEL $VIDEO_ARGS "$@" >> $log 2>&1 || { tail -20 $log; exit 1; }
  fi
}
mkdir -p results/niah results/vnbench
run full
for s in 0.25 0.5 0.75; do
  run textgates_s$s --sparsity $s --gates $TEXT_GATES
  run videogates_s$s --sparsity $s --gates $VIDEO_GATES
done

say "5/5 results"
$PY scripts/summarize_results.py --prefix repro_ --figure --model $M
say "done: results/repro_SUMMARY.md and results/repro_summary_$M.png"
