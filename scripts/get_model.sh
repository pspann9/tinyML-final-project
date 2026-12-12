#!/bin/bash
# Download LLaVA-OneVision-7B (bf16, 15 GB) and convert it to MLX 4-bit
# (group size 64), the model used for every 7B result. The 0.5B model needs
# no setup: it is downloaded from Hugging Face on first use.
#   bash scripts/get_model.sh [output dir]   (default ~/models/llava-onevision-qwen2-7b-ov-4bit)
set -e
P=$(cd "$(dirname "$0")/.." && pwd); cd $P
PY=${PY:-$P/mlx_vlm/.venv/bin/python}
MODEL=${1:-${MODEL_7B:-$HOME/models/llava-onevision-qwen2-7b-ov-4bit}}
if [ -f $MODEL/config.json ]; then echo "already converted: $MODEL"; exit 0; fi
mkdir -p "$(dirname $MODEL)"
(cd mlx_vlm && $PY -m mlx_vlm.convert --hf-path llava-hf/llava-onevision-qwen2-7b-ov-hf --mlx-path $MODEL -q --q-bits 4)
echo "converted: $MODEL ($(du -sh $MODEL | cut -f1)). The bf16 download stays in ~/.cache/huggingface; delete it to free 15 GB."
