# Job scripts from our own runs

These are the scripts that produced the committed NIAH and VNBench results. They kept running across reboots on one Mac: each waits for the GPU to be free, then resumes, and a macOS login item (LaunchAgent) restarts it until it finishes. They are kept as a record of the exact settings used. Their queue logs are in `results/logs/`.

To reproduce the results, use `bash scripts/reproduce.sh` instead (see the main README).

| Script | What it ran |
|---|---|
| `niah_sweep.sh` | 0.5B NIAH: full attention and text gates at 5 sparsities |
| `niah_7b.sh` | 7B: download, convert to 4-bit, NIAH with full attention and text gates |
| `eval_7b_textgates_video.sh` | 7B text gates: NIAH at sparsity 0.25, VNBench at 0.25 / 0.5 / 0.75 |
| `eval_7b_videogates_text.sh` | 7B video gates on NIAH at 0.25 / 0.5 / 0.75 |
| `train_7b_video.sh` | 7B video gate training with the paper's lr 0.02 and lambda 0.05 (not finished) |
