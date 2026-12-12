#!/bin/bash
# Fetch the benchmark data into data/.
#   NIAH (text): nothing to fetch, prompts are generated from a seed.
#   VNBench (video): annotations are downloaded here; the videos must be
#     downloaded by hand (see below), as they are only on Google Drive.
#   NExT-QA: only for training gates on NExT-QA; see videoqa/nextqa/dataset.py.
#   bash scripts/get_data.sh
set -e
P=$(cd "$(dirname "$0")/.." && pwd); cd $P
PY=${PY:-$P/mlx_vlm/.venv/bin/python}
mkdir -p data/vnbench
if [ ! -f data/vnbench/VNBench-main-4try.json ]; then
  $PY -c "from huggingface_hub import hf_hub_download as d; d('videoniah/VNBench', 'VNBench-main-4try.json', repo_type='dataset', local_dir='data/vnbench')"
fi
echo "VNBench annotations: data/vnbench/VNBench-main-4try.json"
if ls data/vnbench/VNBench_new/*.mp4 >/dev/null 2>&1; then
  echo "VNBench videos: $(ls data/vnbench/VNBench_new/*.mp4 | wc -l | tr -d ' ') found in data/vnbench/VNBench_new/"
else
  cat <<MSG
VNBench videos: NOT FOUND. Download VNBench-data.zip from the link in
  https://github.com/CASIA-IVA-Lab/VideoNIAH
and unzip it into data/vnbench/, so the videos are at data/vnbench/VNBench_new/*.mp4.
MSG
  exit 1
fi
