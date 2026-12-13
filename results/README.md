# Results

Each `.jsonl` file holds one line per prompt: the prediction, the answer, the score, the KV cache size (`kv_bytes`) and the time. A `.log` with the same name is that run's console output. Score any file with `python -m textqa.evaluate` (NIAH) or `python -m videoqa.evaluate` (VNBench); `scripts/summarize_results.py` builds [`SUMMARY.md`](SUMMARY.md) and `summary_7b.png` from the files below.

"Sparsity" (`s`) is the fraction of heads made streaming; `r` is the fraction kept as retrieval heads (`r25` = `s0.75`).

## Files behind the README tables

| Setting | NIAH (`niah/`) | VNBench (`vnbench/`) |
|---|---|---|
| 7B full attention | `7b_full` | `videog_v1_7b_full_f64` |
| 7B text gates | `7b_textgates_s{0.25,0.5,0.75}` | `7b_textgates_s{0.25,0.5,0.75}_f64` |
| 7B video gates | `7b_videogates_run2_s{0.25,0.5,0.75}` | `videog_v1_7b_r{75,50,25}_f64` |
| 0.5B full attention | `textg_v1_05b_full` | `textg_v1_05b_full_f64` |
| 0.5B text gates | `textg_v1_05b_r{75,50,25}` | `textg_v1_05b_r{75,50,25}_f64` |
| 0.5B video gates | `videog_v1_05b_r{75,50,25}` | `vnbench_f32gates_s{0.25,0.5,0.75}_f64` |

## Other runs

- `niah/7b_videogates_s*`: an earlier run of the same 7B video-gate NIAH setting as `run2`, on another machine.
- `niah/full`, `niah/textgates_s*`: an earlier 0.5B NIAH sweep, including sparsities 0.875 and 1.0.
- `vnbench/vnbench_f32gates_s0.875`, `s1.0`: 0.5B video gates at higher sparsities.
- `vnbench/7b_textgates_s0.75_sanity_p0_f64`: a check for the pooled-head probe (pooling off), see `pooled_probe/`.
- `multipolicy/`: the multi-policy heads extension, see its README.
- `pooled_probe/`: profiling attention to video frames, for the pooled-head probe.
- `logs/`: queue logs of the job scripts in `scripts/jobs/`.
