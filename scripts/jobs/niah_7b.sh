#!/bin/bash
# NIAH eval of 4-bit LLaVA-OneVision-7B with the text-trained 7B gates
# (runs/7b_lam0.5). Queued after scripts/jobs/niah_sweep.sh (the 0.5B sweep).
# Each step is skipped if already done:
#  1. download llava-hf/llava-onevision-qwen2-7b-ov-hf (bf16, 15 GB); network
#     only, so it runs while the 0.5B sweep uses the GPU
#  2. wait for the 0.5B sweep to finish and the GPU to be free
#  3. convert to MLX 4-bit (mlx_vlm.convert defaults: group size 64) into
#     ~/models, then delete the bf16 download to free disk
#  4. NIAH, 10 prompts per task x length: full attention, gates at 0.5, 0.75
# A LaunchAgent (com.tinyml.niah-7b) reruns this at login until it finishes,
# and 5 min after any exit with an error (only a failed download exits so).
P=$(cd "$(dirname "$0")/../.." && pwd); cd $P
PY=$P/mlx_vlm/.venv/bin/python
HF=llava-hf/llava-onevision-qwen2-7b-ov-hf
HF_CACHE=$HOME/.cache/huggingface/hub/models--llava-hf--llava-onevision-qwen2-7b-ov-hf
MODEL=$HOME/models/llava-onevision-qwen2-7b-ov-4bit
GATES=$P/mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/7b_lam0.5/gates.npy
PLIST=$HOME/Library/LaunchAgents/com.tinyml.niah-7b.plist
SWEEP_PLIST=$HOME/Library/LaunchAgents/com.tinyml.niah-sweep.plist
LOCK=$P/results/niah/.7b.lock
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

mkdir -p results/niah
if ! mkdir $LOCK 2>/dev/null; then
  if kill -0 "$(cat $LOCK/pid 2>/dev/null)" 2>/dev/null; then say "already running (pid $(cat $LOCK/pid)), exiting"; exit 0; fi
  say "taking over stale lock"
fi
echo $$ > $LOCK/pid
trap 'rm -rf $LOCK' EXIT

if [ ! -f $MODEL/config.json ]; then
  say "1: downloading $HF (15 GB)"
  for i in $(seq 30); do  # retries ride out sleep / Wi-Fi drops
    $PY -c "from huggingface_hub import snapshot_download; snapshot_download('$HF')" >> results/niah/7b_download.log 2>&1 && break
    say "1: download attempt $i failed, retrying in 2 min"; sleep 120
  done
  # complete only if every file is in the cache (no network needed for this check)
  HF_HUB_OFFLINE=1 $PY -c "from huggingface_hub import snapshot_download; snapshot_download('$HF', local_files_only=True)" >/dev/null 2>&1 \
    || { say "1: download incomplete; launchd relaunches this in 5 min"; exit 1; }
  say "1: downloaded"
fi

busy() { ps -axo command | grep -Eq "^/[^ ]*Python[^ ]* .*-m (videoqa\.inference|textqa\.inference|videoqa\.train_gates|mlx_vlm\.models\.qwen2\.duoattention\.train|mlx_vlm\.convert)"; }
say "2: waiting for the 0.5B sweep to finish and the GPU to be free"
while [ -f $SWEEP_PLIST ] || [ -d $P/results/niah/.sweep.lock ] || busy; do sleep 60; done

export HF_HUB_OFFLINE=1
if [ ! -f $MODEL/config.json ]; then
  say "3: converting to MLX 4-bit"
  mkdir -p $HOME/models
  (cd $P/mlx_vlm && $PY -m mlx_vlm.convert --hf-path $HF --mlx-path $MODEL -q --q-bits 4) >> results/niah/7b_convert.log 2>&1
  if [ ! -f $MODEL/config.json ]; then say "3: convert FAILED (see results/niah/7b_convert.log); not retrying automatically"; rm -rf $MODEL; exit 0; fi
  say "3: converted ($(du -sh $MODEL | cut -f1)); deleting the bf16 weights"
  # The hub cache links each file into a shared, deduplicated blob store, so
  # removing $HF_CACHE alone frees nothing. Delete only the 7B weight shards
  # (unique to this model); small files like the tokenizer may be shared with
  # the 0.5B model, so leave those alone.
  for f in $HF_CACHE/snapshots/*/model-*.safetensors; do
    rm -f "$(/usr/bin/python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$f")"
  done
  rm -rf $HF_CACHE
fi

run() {  # name, extra args
  local name=$1; shift
  say "4: $name start"
  $PY -u -m textqa.inference --name $name --model $MODEL --samples 10 "$@" >> results/niah/$name.log 2>&1
  local code=$?
  say "4: $name exit $code | $(grep -E '^\[' results/niah/$name.log | tail -1)"
  return $code
}
ok=1
run 7b_full || ok=0
for s in 0.5 0.75; do run 7b_textgates_s$s --sparsity $s --gates $GATES || ok=0; done
$PY -m textqa.evaluate results/niah/7b_full.jsonl results/niah/7b_textgates_s*.jsonl
if [ $ok = 1 ]; then
  rm -f $PLIST; launchctl bootout gui/$(id -u)/com.tinyml.niah-7b 2>/dev/null
  say "ALL DONE (login item removed)"
else
  say "FINISHED WITH ERRORS: login item kept, so it retries at next login"
fi
