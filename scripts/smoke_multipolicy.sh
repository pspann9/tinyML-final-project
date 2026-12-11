#!/bin/bash
# Launch-gate smoke: runs EVERY job line of results/multipolicy/queue.txt
# through the real runner on the real 0.5B model + processor (~2 questions /
# prompts per eval, 3 training steps), in a throwaway copy of this commit
# under SMOKE_ROOT, then make_figures on the result files. The copy (and all
# its results) is deleted at the end unless KEEP=1. Nothing is written to
# this checkout.
SRC=$(cd "$(dirname "$0")/.." && pwd)
SMOKE_ROOT=${SMOKE_ROOT:?set SMOKE_ROOT to an empty scratch dir}
PY=${PY:-/Users/parker/tinyML-final-project/mlx_vlm/.venv/bin/python}
rm -rf $SMOKE_ROOT; mkdir -p $SMOKE_ROOT
git -C $SRC archive HEAD | tar -x -C $SMOKE_ROOT || exit 1
mkdir -p $SMOKE_ROOT/data
for d in vnbench nextqa; do rm -rf $SMOKE_ROOT/data/$d; ln -s /Users/parker/tinyML-final-project/data/$d $SMOKE_ROOT/data/$d; done
O=$SMOKE_ROOT/results/multipolicy
G05=$SMOKE_ROOT/mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/vnbench_f32_lam0.5/gates.npy
# only the warm-start baseline assignment is 7B-shaped: rebuild it for 0.5B
rm -rf $O/init_meangates
PYTHONPATH=$SMOKE_ROOT/mlx_vlm HF_HUB_OFFLINE=1 $PY -m videoqa.assign_multipolicy $O/init_meangates --from-init $G05 --policies R,S256 > $O/smoke_init.log 2>&1 || { echo "SMOKE FAILED init_meangates"; exit 1; }
PYTHONPATH=$SMOKE_ROOT/mlx_vlm HF_HUB_OFFLINE=1 $PY -m videoqa.assign_multipolicy $O/init_meangates --budget 0.25 >> $O/smoke_init.log 2>&1 || { echo "SMOKE FAILED init assign"; exit 1; }
# same queue, 3 training steps; the 7B full-attention reference rows are not in the subset files for 0.5B
sed -E 's/--steps 100/--steps 3/; /^train exp1_3types/s/--steps 3 --frames 16/--steps 22 --frames-choices 16,32/' $SRC/results/multipolicy/queue.txt | sed -E 's/^# (vnfull)/\1/' > $O/queue.txt
cd $SMOKE_ROOT
RUN_ROOT=$SMOKE_ROOT MP_SMOKE=1 MP_MODEL=llava-hf/llava-onevision-qwen2-0.5b-ov-hf MP_INIT=$G05 PY=$PY \
  python3 $SMOKE_ROOT/scripts/multipolicy_runner.py > $O/runner.log 2>&1
echo "runner exit $?"
echo "== done jobs: $(grep -c . $O/queue_done.txt 2>/dev/null)"; echo "== failed jobs:"; cat $O/queue_failed.txt 2>/dev/null
echo "== left in queue: $(grep -cvE '^\s*(#|$)' $O/queue.txt)"
echo "== job types passed: $(sed -E 's/ .*//' $O/queue_done.txt | sort | uniq -c | tr '\n' ' ')"
echo "== result rows:"; wc -l results/vnbench/*_f*.jsonl results/niah/*.jsonl results/nextqa/*.jsonl $O/efficiency.jsonl $O/profile_7b.jsonl 2>/dev/null | grep -E "mp_|7b_full|init_|efficiency|profile" 
grep -h "HEALTH" $O/runner.log | cut -c1-300
python3 $O/make_figures.py > $O/smoke_figures.log 2>&1 && echo "make_figures OK: $(ls $O/figures | tr '\n' ' ')" || { echo "SMOKE FAILED make_figures"; tail -5 $O/smoke_figures.log; }
grep -E "ERROR|Traceback" $O/runner.log $O/*.log | head -20
[ "${KEEP:-0}" = 1 ] || { cd /; rm -rf $SMOKE_ROOT; echo "deleted $SMOKE_ROOT"; }
