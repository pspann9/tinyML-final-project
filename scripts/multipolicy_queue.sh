#!/bin/bash
# Overnight multi-policy queue (7B LLaVA-OneVision, 4-bit), strictly sequential:
#  1. train exp1_3types   (R, S256, C256:frame; type gate only)
#  2. train duo_retrain   (R, S256; the fair DuoAttention baseline)
#  3. hard assignments at B = 0.25, 0.5 for both
#  4. VNBench 60-question subset, 64 frames:
#       exp1 B0.25, duo B0.25, exp1 B0.5, duo B0.5
#  5. 7B attention profile (20 VNBench test questions, 64 frames, full
#     attention) + head analysis against the exp1 B0.25 assignment
#  6. NExT-QA 100-question fixed subset (32 frames): exp1 B0.25, duo B0.25
#  7. C-granularity swap of exp1 B0.25 (no retraining): C -> global, C -> 4frames
#  8. (optional) NExT-QA full-attention baseline on the same 100 questions
# Every job waits for the GPU (no other model process, >= 20% free memory),
# runs under nice -n 10, is skipped when done and resumed when partly done
# (training from its checkpoint, evals from their jsonl). A crashed job is
# retried up to 3 times. Usage (from anywhere):
#   nohup bash scripts/multipolicy_queue.sh > results/multipolicy/queue.log 2>&1 &
P=/Users/parker/tinyML-final-project-multipolicy; cd $P || exit 1
PY=/Users/parker/tinyML-final-project/mlx_vlm/.venv/bin/python
export PYTHONPATH=$P/mlx_vlm HF_HUB_OFFLINE=1
MODEL=$HOME/models/llava-onevision-qwen2-7b-ov-4bit
INIT=$P/mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/7b_vnbench_f32_lam0.5/gates.npy
OUT=$P/results/multipolicy
STEPS=${STEPS:-100}
FRAMES=${FRAMES:-16}
LAM=${LAM:-0.5}
LR=${LR:-0.1}
SPS=${SPS:-60}          # measured 7B s/step, for ETAs only
EVAL_SPQ=${EVAL_SPQ:-75} # s/question at 64 frames, for ETAs only
NEXT_SPQ=${NEXT_SPQ:-35} # s/question at 32 frames, for ETAs only
LOCK=$OUT/.queue.lock
mkdir -p $OUT
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
eta() { date -v+${1}S '+%a %H:%M'; }

if ! mkdir $LOCK 2>/dev/null; then
  if kill -0 "$(cat $LOCK/pid 2>/dev/null)" 2>/dev/null; then say "already running (pid $(cat $LOCK/pid))"; exit 0; fi
  say "taking over stale lock"
fi
echo $$ > $LOCK/pid
trap 'rm -rf $LOCK' EXIT

busy() { ps -axo command | grep -Eq "^/[^ ]*Python[^ ]* .*(-m (videoqa\.inference|videoqa\.pooled_probe|textqa\.inference|videoqa\.train_gates|mlx_vlm\.models\.qwen2\.duoattention\.train|mlx_vlm\.convert)|probe_train_memory)"; }
free_pct() { memory_pressure | tail -1 | sed -E 's/.*: ([0-9]+)%.*/\1/'; }
wait_gpu() {
  local n=0
  while busy || [ "$(free_pct)" -lt 20 ]; do
    [ $((n % 30)) = 0 ] && say "  waiting for the GPU (busy or free memory $(free_pct)% < 20%)"
    n=$((n + 1)); sleep 60
  done
}

train() {  # name policies
  local name=$1 pol=$2 dir=$OUT/$1
  if [ -f $dir/probs.json ]; then say "train $name: done, skipping"; return 0; fi
  for try in 1 2 3; do
    wait_gpu
    local args="--policies $pol --run-name $name --model $MODEL --init-gates $INIT --steps $STEPS --frames $FRAMES --reg-weight $LAM --lr $LR"
    local done_steps=0
    if [ -f $dir/checkpoint.safetensors ]; then args="$args --resume"; done_steps=$(grep -c '^step' $dir/log.txt 2>/dev/null); fi
    say "train $name (try $try): $args; ETA $(eta $(( (STEPS - done_steps) * SPS + 120 )))"
    nice -n 10 $PY -u -m videoqa.train_gates_multipolicy $args >> $OUT/${name}_stdout.log 2>&1
    if [ -f $dir/probs.json ]; then say "train $name: done | $(tail -1 $dir/log.txt | cut -c1-300)"; return 0; fi
    say "train $name: exited without finishing (see $OUT/${name}_stdout.log)"
  done
  return 1
}

assign() {  # name budget
  [ -f $OUT/$1/assign_B$2.json ] || $PY -m videoqa.assign_multipolicy $OUT/$1 --budget $2
}

evaluate() {  # tag dataset assignment-json n_questions extra-args...
  local tag=$1 ds=$2 aj=$3 nq=$4; shift 4
  local frames=$([ $ds = vnbench ] && echo 64 || echo 32)
  local spq=$([ $ds = vnbench ] && echo $EVAL_SPQ || echo $NEXT_SPQ)
  local res=results/$ds/${tag}_f$frames.jsonl
  local amode=()
  [ "$aj" != none ] && amode=(--assignment $aj)
  for try in 1 2 3; do
    local have=$(wc -l < $res 2>/dev/null || echo 0); have=${have// /}
    if [ "$have" -ge "$nq" ]; then say "eval $tag: done ($have rows) | $($PY -c "import json;r=[json.loads(l) for l in open('$res')];print(f'acc {sum(x[\"pred\"]==x[\"gt\"] for x in r)/len(r):.3f} on {len(r)}')")"; return 0; fi
    [ "$aj" != none ] && [ ! -f $aj ] && { say "eval $tag: no assignment $aj, skipping"; return 1; }
    wait_gpu
    say "eval $tag (try $try, $have/$nq done): ETA $(eta $(( (nq - have) * spq + 120 )))"
    nice -n 10 $PY -u -m videoqa.inference --dataset $ds --model $MODEL --name $tag "${amode[@]}" "$@" \
      >> $OUT/eval_${tag}_f$frames.log 2>&1
  done
  say "eval $tag: failed 3 times"; return 1
}

T_TRAIN=$((STEPS * SPS + 300)); T_V=$((60 * EVAL_SPQ + 120)); T_N=$((100 * NEXT_SPQ + 120)); T_P=$((20 * 90 + 120))
say "queue start: steps=$STEPS frames=$FRAMES lambda=$LAM lr=$LR (s/step ~$SPS, eval ~${EVAL_SPQ}s/q)"
say "planned ETAs if the GPU is free now: exp1 $(eta $T_TRAIN), duo $(eta $((2*T_TRAIN))), VNBench evals $(eta $((2*T_TRAIN+4*T_V))), profile $(eta $((2*T_TRAIN+4*T_V+T_P))), NExT-QA $(eta $((2*T_TRAIN+4*T_V+T_P+2*T_N))), swaps $(eta $((2*T_TRAIN+6*T_V+T_P+2*T_N))), full NExT-QA $(eta $((2*T_TRAIN+6*T_V+T_P+3*T_N)))"

train exp1_3types exp1
train duo_retrain duo
for B in 0.25 0.5; do assign exp1_3types $B; assign duo_retrain $B; done

for B in 0.25 0.5; do
  evaluate mp_exp1_3types_B$B vnbench $OUT/exp1_3types/assign_B$B.json 60 --subset 60
  evaluate mp_duo_retrain_B$B vnbench $OUT/duo_retrain/assign_B$B.json 60 --subset 60
done
profile() {
  local f=$OUT/profile_7b.jsonl
  for try in 1 2 3; do
    local have=$($PY -c "import json;print(len({json.loads(l)['id'] for l in open('$f')}))" 2>/dev/null || echo 0)
    if [ "$have" -ge 20 ]; then say "profile: done ($have questions)"; break; fi
    wait_gpu
    say "profile (try $try, $have/20 done): ETA $(eta $(( (20 - have) * 90 + 120 )))"
    nice -n 10 $PY -u -m videoqa.pooled_probe.profile_attention --model $MODEL --gates $INIT --sparsity 0.75 \
      --out $f >> $OUT/profile_7b.log 2>&1
  done
  [ -f $OUT/exp1_3types/assign_B0.25.json ] && python3 videoqa/multipolicy_heads.py $f $OUT/exp1_3types/assign_B0.25.json \
    --out $OUT/head_analysis > $OUT/head_analysis.log 2>&1 && say "head analysis: $(grep -c . $OUT/head_analysis/summary.md) lines in $OUT/head_analysis/summary.md"
}
profile

for run in exp1_3types duo_retrain; do
  evaluate mp_${run}_B0.25_limit100 nextqa $OUT/$run/assign_B0.25.json 100 --limit 100
done
for g in global 4frames; do
  A=$OUT/exp1_3types/assign_B0.25_swapC$g.json
  [ -f $A ] || [ ! -f $OUT/exp1_3types/assign_B0.25.json ] || $PY -m videoqa.assign_multipolicy $OUT/exp1_3types/assign_B0.25.json --swap-c $g
  evaluate mp_exp1_3types_B0.25_swapC$g vnbench $A 60 --subset 60
done
evaluate 7b_full_limit100 nextqa none 100 --limit 100

$PY -m videoqa.evaluate results/vnbench/mp_*_f64.jsonl 2>/dev/null | tail -20
say "QUEUE DONE"
