# Job scripts from our own runs

These are the scripts that produced the committed results. They kept running across reboots on one Mac: each waits for the GPU to be free, then resumes, and a macOS login item (LaunchAgent) restarts it until it finishes. They are kept as a record of the exact settings used. Their queue logs are in `results/logs/`.

To reproduce the results, use `bash scripts/reproduce.sh` instead (see the main README).

| Script | What it ran |
|---|---|
| `niah_sweep.sh` | 0.5B NIAH: full attention and text gates at 5 sparsities |
| `niah_7b.sh` | 7B: download, convert to 4-bit, NIAH with full attention and text gates |
| `eval_7b_textgates_video.sh` | 7B text gates: NIAH at sparsity 0.25, VNBench at 0.25 / 0.5 / 0.75 |
| `eval_7b_videogates_text.sh` | 7B video gates on NIAH at 0.25 / 0.5 / 0.75 |
| `train_7b_video.sh` | 7B video gate training with the paper's lr 0.02 and lambda 0.05 (not finished) |
| `probe_train_memory.py` | measures peak memory and time per step for gate training at a given frame count |
| `multipolicy_runner.py` | the multi-policy experiments: runs `results/multipolicy/queue.txt` top to bottom (see `results/multipolicy/README.md`) |
| `multipolicy_launchd.sh`, `install_multipolicy_launchagent.sh` | run `multipolicy_runner.py` as a login item that restarts after crashes and reboots |
| `smoke_multipolicy.sh` | runs every queue line on the 0.5B model for a few steps, as a check before a long run |
| `bench_multipolicy.sh` | measured latency and memory of the multi-policy kernels |
| `pooled_probe_7b.sh` | the pooled-head probe evals on VNBench |
