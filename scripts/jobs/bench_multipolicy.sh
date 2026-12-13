#!/bin/bash
# Pre-launch checks, sequential, each after the GPU is free:
#  1. 0.5B smoke: 10 exp1 training steps + 2 exp2 steps, hard assignment at
#     B=0.25, 5-question VNBench eval (16 frames) and 1 NIAH sample with --assignment
#  2. 7B benchmark: 5 steps (longest video prompts / longest text samples,
#     alternating) for exp1 (3 branches) and exp2 (10 branches) at 16 and 32
#     frames. s/step = mean of steps 1-4 (step 0 is warmup), per sample kind.
# Logs: results/multipolicy/bench/*.log
P=${RUN_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}; cd $P || exit 1
PY=${PY:-$(cd "$(dirname "$0")/../.." && pwd)/mlx_vlm/.venv/bin/python}
export PYTHONPATH=$P/mlx_vlm HF_HUB_OFFLINE=1
M05=llava-hf/llava-onevision-qwen2-0.5b-ov-hf
M7=$HOME/models/llava-onevision-qwen2-7b-ov-4bit
G05=$P/mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/vnbench_f32_lam0.5/gates.npy
G7=$P/results/multipolicy/init_gates_mean_text_video.npy  # mean of 7B text and video gates
B=$P/results/multipolicy/bench; mkdir -p $B
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
busy() { ps -axo command | grep -Eq "^/[^ ]*Python[^ ]* .*(-m (videoqa\.inference|videoqa\.pooled_probe|textqa\.inference|videoqa\.train_gates|mlx_vlm\.models\.qwen2\.duoattention\.train|mlx_vlm\.convert)|probe_train_memory)"; }
free_pct() { memory_pressure | tail -1 | sed -E 's/.*: ([0-9]+)%.*/\1/'; }
wait_gpu() { while busy || [ "$(free_pct)" -lt 20 ]; do sleep 60; done; }
T="nice -n 10 $PY -u -m videoqa.train_gates_multipolicy --out-dir $B"

if [ "${SKIP_SMOKE:-0}" != 1 ]; then
  wait_gpu; say "0.5B smoke: exp1 10 steps"
  $T --policies exp1 --run-name smoke05b_exp1 --model $M05 --init-gates $G05 --steps 10 > $B/smoke05b_exp1.log 2>&1 || { say "FAILED smoke exp1"; exit 1; }
  wait_gpu; say "0.5B smoke: exp2 2 steps"
  $T --policies exp2 --run-name smoke05b_exp2 --model $M05 --init-gates $G05 --steps 2 > $B/smoke05b_exp2.log 2>&1 || { say "FAILED smoke exp2"; exit 1; }
  $PY -m videoqa.assign_multipolicy $B/smoke05b_exp1 --budget 0.25 > $B/smoke05b_assign.log 2>&1 || { say "FAILED assign"; exit 1; }
  $PY -m videoqa.assign_multipolicy $B/smoke05b_exp2 --budget 0.25 >> $B/smoke05b_assign.log 2>&1 || { say "FAILED assign exp2"; exit 1; }
  rm -f results/vnbench/mp_smoke05b_B0.25_f16.jsonl
  wait_gpu; say "0.5B smoke: 5-question eval"
  nice -n 10 $PY -u -m videoqa.inference --dataset vnbench --model $M05 --name mp_smoke05b_B0.25 --frames 16 \
    --assignment $B/smoke05b_exp1/assign_B0.25.json --subset 60 --limit 5 > $B/smoke05b_eval.log 2>&1 || { say "FAILED smoke eval"; exit 1; }
  say "0.5B smoke eval OK: $(tail -2 $B/smoke05b_eval.log | head -1)"
  rm -f results/niah/mp_smoke05b_B0.25.jsonl
  wait_gpu; say "0.5B smoke: 1 NIAH sample with --assignment"
  nice -n 10 $PY -u -m textqa.inference --model $M05 --name mp_smoke05b_B0.25 --tasks niah_single_1 --lengths 4096 --samples 1 \
    --assignment $B/smoke05b_exp1/assign_B0.25.json > $B/smoke05b_niah.log 2>&1 || { say "FAILED smoke niah"; exit 1; }
  say "0.5B smoke OK: $(grep -E '^\[' $B/smoke05b_niah.log | tail -1)"
fi

# config:frames; text haystack max scales with the video length (32 frames: up to ~7k tokens)
for cf in ${BENCH_CONFIGS:-exp1:16 exp1:32 exp2:16 exp2:32}; do
  pol=${cf%%:*}; fr=${cf##*:}; tmax=6144; [ $fr -ge 32 ] && tmax=7168
  n=bench7b_${pol}_f$fr; rm -rf $B/$n
  wait_gpu; say "7B bench $pol: 5 steps, $fr frames, text max $tmax"
  $T --policies $pol --run-name $n --model $M7 --init-gates $G7 --steps 5 --frames $fr --text-context-max $tmax --bench > $B/$n.log 2>&1 || say "FAILED bench $pol f$fr (see $B/$n.log)"
  [ -f $B/$n/log.txt ] || continue
  grep '^step' $B/$n/log.txt | sed -E 's/.*step ([0-9]+): ([a-z]+) tokens ([0-9]+).*\| ([0-9.]+)s peak ([0-9.]+)GiB/step \1 \2 \3 tokens \4 s peak \5 GiB/'
  BLOG=$B/$n/log.txt TAG="$pol f$fr" $PY - <<'PYEOF'
import os, re
rows = [l for l in open(os.environ["BLOG"]) if l.startswith("step")]
sec = lambda l: float(re.search(r"\| ([0-9.]+)s peak", l).group(1))
v = [sec(l) for l in rows[1:] if ": video" in l]
t = [sec(l) for l in rows[1:] if ": text" in l]
pk = max(float(re.search(r"peak ([0-9.]+)GiB", l).group(1)) for l in rows)
m = lambda x: sum(x) / len(x) if x else float("nan")
print(f"RESULT {os.environ['TAG']}: video s/step={m(v):.1f} text s/step={m(t):.1f} mean={m(v + t):.1f} (steps 1-{len(rows) - 1}) peak={pk:.2f} GiB")
PYEOF
done
say "BENCH DONE"
