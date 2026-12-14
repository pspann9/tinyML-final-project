# DuoAttention for Video LLMs on Apple Silicon

[DuoAttention](https://arxiv.org/abs/2410.10819) for the LLaVA-OneVision video language model (Qwen2 language model), in Apple's [MLX](https://github.com/ml-explore/mlx), running on a Mac.

DuoAttention gives each attention head a trained gate. Heads with high gates are *retrieval heads* and keep the full KV cache. The rest become *streaming heads*: they keep only 64 "sink" tokens and the 256 most recent tokens, so the KV cache shrinks roughly in proportion to the number of streaming heads. The original paper trains the gates on text. We ask whether gates trained on text carry over to video, and whether gates trained on video do better, at 0.5B and 7B.

**Team:** Parker Spann, Jacob Dell, Tim Minicozzi, Hansen Fan (MIT 6.5940, Fall 2026)

**Report:** [PDF](https://drive.google.com/file/d/1l7f4RgV1hpOC8jV-WKw_a-lPDgpIN6ns/view?usp=sharing) · **Demo video:** [Google Drive](https://drive.google.com/file/d/1cDzjl9B6FR5vrYfwyw45zY9JZvAFplbS/view?usp=sharing) · **Results:** [below](#results) · **Reproduce:** [`bash scripts/reproduce.sh`](#reproducing-the-results-one-command)

What this repository adds to [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) (bundled in `mlx_vlm/`):

- DuoAttention for LLaVA-OneVision / Qwen2: retrieval and streaming heads, a mixed KV cache, head weights reordered so retrieval and streaming heads are contiguous blocks, and chunked pre-filling.
- Gate training on text (passkey retrieval, as in the paper) and on video (VNBench and NExT-QA questions).
- Benchmarks: NIAH text retrieval (ported from RULER) and VNBench video needle-in-a-haystack, with accuracy, KV cache size and latency.
- Trained gates for both models, and all result files.

## Results

LLaVA-OneVision-7B, 4-bit. KV cache is the mean over prompts.

![Accuracy against KV cache for text-trained and video-trained gates](results/summary_7b.png)

| Setting | Retrieval heads | NIAH acc | NIAH KV (MiB) | VNBench retrieval acc | VNBench KV (MiB) |
|---|---|---|---|---|---|
| full attention | 100% | 0.867 | 523 | 0.880 | 700 |
| text gates | 75% | 0.900 | 397 | 0.873 | 529 |
| text gates | 50% | 0.867 | 270 | 0.833 | 359 |
| text gates | 25% | 0.556 | 144 | 0.700 | 188 |
| video gates | 75% | 0.944 | 397 | 0.873 | 529 |
| video gates | 50% | 0.856 | 270 | 0.860 | 359 |
| video gates | 25% | 0.322 | 144 | 0.767 | 188 |

- **NIAH**: 3 RULER tasks x 4K/8K/16K tokens x 10 needle depths (90 prompts).
- **VNBench**: the 3 retrieval tasks, 64 frames, 150 test questions from the NExT-QA haystacks, which no gates were trained on.

With half of the heads streaming, both sets of gates stay within about 0.05 of full attention on both benchmarks while halving the KV cache. At 25% retrieval heads, video gates hold up better on video and text gates better on text. The 0.5B results are in [`results/SUMMARY.md`](results/SUMMARY.md); regenerate it and the figure with `mlx_vlm/.venv/bin/python scripts/summarize_results.py --figure`. `mlx_vlm/.venv/bin/python report/make_report_figures.py` redraws the report's figures and prints every number it quotes. For results by task, length and needle depth, run `textqa.evaluate` or `videoqa.evaluate` on the files in `results/` (see below).

## Getting started

You need an Apple Silicon Mac (MLX runs only there) with 16 GB of memory, and Python 3.10 or newer.

```bash
git clone https://github.com/pspann9/tinyML-final-project.git
cd tinyML-final-project
bash scripts/setup.sh            # makes mlx_vlm/.venv and installs everything
```

Describe the bundled test video with the 0.5B model, half of its heads streaming:

```bash
cd mlx_vlm
.venv/bin/python ../demo/duo_generate.py \
  --model llava-hf/llava-onevision-qwen2-0.5b-ov-hf \
  --video ../data/video/test/video.mp4 --fps 1.0 \
  --prompt "Describe what happens in this video." --max-tokens 100 \
  --sparsity 0.5 --gates mlx_vlm/models/qwen2/duoattention/runs/lam0.5/gates.npy
```

Leave out `--sparsity` and `--gates` to compare with full attention.

## Data and models

| What | Used for | Where to get it | Size |
|---|---|---|---|
| NIAH prompts | text evaluation | generated from a seed by `textqa/niah.py` (ported from [RULER](https://github.com/NVIDIA/RULER)); nothing to download | - |
| Paul Graham essays | text gate training (passkey retrieval) | bundled: `data/duo/PaulGrahamEssays.jsonl`, from [DuoAttention](https://github.com/mit-han-lab/duo-attention) | 2 MB |
| VNBench annotations | video evaluation and training | [videoniah/VNBench](https://huggingface.co/datasets/videoniah/VNBench) (`VNBench-main-4try.json`); `bash scripts/get_data.sh` downloads it | 2 MB |
| VNBench videos | video evaluation and training | `VNBench-data.zip`, linked from the [VideoNIAH README](https://github.com/CASIA-IVA-Lab/VideoNIAH) (Google Drive, so download it by hand); unzip into `data/vnbench/` so the videos are at `data/vnbench/VNBench_new/*.mp4` | 10 GB |
| NExT-QA | optional: video gate training on NExT-QA | annotations (`dataset/nextqa/*.csv`, `map_vid_vidorID.json`) and the NExTVideo zip linked from the [NExT-QA README](https://github.com/doc-doc/NExT-QA), into `data/nextqa/` (see `videoqa/nextqa/dataset.py`) | 23 GB |
| LLaVA-OneVision-0.5B | 0.5B results | [llava-hf/llava-onevision-qwen2-0.5b-ov-hf](https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf), downloaded automatically on first use | 2 GB |
| LLaVA-OneVision-7B | 7B results | [llava-hf/llava-onevision-qwen2-7b-ov-hf](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf); `bash scripts/get_model.sh` downloads it and converts it to MLX 4-bit in `~/models/llava-onevision-qwen2-7b-ov-4bit` (set `MODEL_7B` to use another folder) | 5 GB (15 GB while converting) |

`bash scripts/get_data.sh` checks what is in place and says what is missing.

## Reproducing the results (one command)

```bash
bash scripts/reproduce.sh            # quick check: 0.5B, a few prompts per setting
bash scripts/reproduce.sh full       # the 7B table above
bash scripts/reproduce.sh full 05b   # the 0.5B table
```

`reproduce.sh` sets up the environment if needed, runs the unit tests, fetches and converts the model, then runs full attention and the committed text and video gates at 75%, 50% and 25% retrieval heads on NIAH and VNBench. It writes `results/repro_SUMMARY.md`, in the same format as `results/SUMMARY.md`. It can be stopped and rerun: prompts already answered are skipped.

The summary also compares every rerun prompt with the committed results. VNBench answers should match exactly; a few generated NIAH answers can differ between machines. The committed NIAH runs predate a fix to the UUID task's prompts (`niah_multikey_3`), so those prompts differ.

NIAH needs no data. VNBench needs its videos (see [Data and models](#data-and-models)); without them, `reproduce.sh` runs NIAH only.

## Running single experiments

From the repository root, with `PY=mlx_vlm/.venv/bin/python`:

```bash
# NIAH (text): results/niah/<name>.jsonl
$PY -m textqa.inference --name my_run --model ~/models/llava-onevision-qwen2-7b-ov-4bit \
    --samples 10 --sparsity 0.5 --gates mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/7b_lam0.5/gates.npy
$PY -m textqa.evaluate results/niah/my_run.jsonl

# VNBench (video): results/vnbench/<name>_f64.jsonl
$PY -m videoqa.inference --dataset vnbench --name my_run --model ~/models/llava-onevision-qwen2-7b-ov-4bit \
    --sparsity 0.5 --gates mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/7b_vnbench_f32_lam0.5/gates.npy
$PY -m videoqa.evaluate results/vnbench/my_run_f64.jsonl
```

Leave out `--sparsity` and `--gates` for full attention. `--sparsity` is the fraction of heads made streaming; `--chunk-size N` turns on chunked pre-filling. Each module's `--help` lists every option.

### Training gates

```bash
# Text: passkey retrieval in Paul Graham essays, as in the paper
(cd mlx_vlm && .venv/bin/python -m mlx_vlm.models.qwen2.duoattention.train --reg-weight 0.5 --run-name my_text_gates)

# Video: VNBench train split (MSRVTT and ActivityNet haystacks)
$PY -m videoqa.train_gates --dataset vnbench --frames 32 --reg-weight 0.5 --run-name my_video_gates
```

Both default to the 0.5B model, 1000 steps and learning rate 0.1. Set `--model`, `--steps`, `--lr` and `--reg-weight` (λ, the gate sparsity penalty) to change them; video training also takes `--frames`. Runs are saved in `mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/<run-name>/`, with a checkpoint every 10 steps; add `--resume` to continue a stopped run.

### Trained gates

In `mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/`, all trained with λ 0.5 and learning rate 0.1:

| Folder | Model | Trained on | Steps |
|---|---|---|---|
| `lam0.5` | 0.5B | text (passkey) | 1000 |
| `vnbench_f32_lam0.5` | 0.5B | VNBench video, 32 frames | 1000 |
| `7b_lam0.5` | 7B 4-bit | text (passkey) | 200 |
| `7b_vnbench_f32_lam0.5` | 7B 4-bit | VNBench video, 32 frames | 200 |

To retrain them from scratch (use a new `--run-name`, or the committed run is overwritten):

```bash
M7=~/models/llava-onevision-qwen2-7b-ov-4bit
(cd mlx_vlm && .venv/bin/python -m mlx_vlm.models.qwen2.duoattention.train --reg-weight 0.5 --run-name re_lam0.5)
$PY -m videoqa.train_gates --dataset vnbench --frames 32 --run-name re_vnbench_f32_lam0.5
(cd mlx_vlm && .venv/bin/python -m mlx_vlm.models.qwen2.duoattention.train --reg-weight 0.5 --steps 200 --model $M7 --run-name re_7b_lam0.5)
$PY -m videoqa.train_gates --dataset vnbench --frames 32 --steps 200 --model $M7 --run-name re_7b_vnbench_f32_lam0.5
```

## Further experiments

### Multi-policy heads

Beyond DuoAttention's two head types, we also try giving each KV head one of several policies: full attention, streaming windows of different sizes, or streaming plus one summary token per segment of frames (the mean of its keys and values). The design notes and run log are in [`results/multipolicy/NOTES.md`](results/multipolicy/NOTES.md) and the final results in [`results/multipolicy/tables.md`](results/multipolicy/tables.md). To regenerate the tables and draw the figures (CPU only):

```bash
mlx_vlm/.venv/bin/python results/multipolicy/make_figures.py   # results/multipolicy/figures/*.png, tables.md
```

### Demo

[Demo video](https://drive.google.com/file/d/1cDzjl9B6FR5vrYfwyw45zY9JZvAFplbS/view?usp=sharing). `demo/policy_demo.py` answers one VNBench ordering question (default `10734790773_ord_edit1`) with full attention, DuoAttention and the four-policy model at a 25% KV budget, each on its real compressed cache. It prints each method's answer, KV cache size, prefill time, decode speed and peak memory:

```bash
mlx_vlm/.venv/bin/python demo/policy_demo.py   # 7B, about 4 minutes; --id picks another question
```

The question's video is `data/vnbench/VNBench_new/10734790773_ord_edit1.mp4` once VNBench is downloaded (see [Data and models](#data-and-models)).

### Pooled-head probe

How much attention to video frames does a streaming head throw away, and does letting streaming heads see each frame pooled to a few tokens get it back? `videoqa/pooled_probe/` profiles where the full-attention model's heads attend (results in `results/pooled_probe/`), and `videoqa.inference --pooled-p N` runs streaming heads with each frame pooled to N tokens.

## Repository layout

```
mlx_vlm/                     mlx-vlm, with our changes
  mlx_vlm/models/qwen2/language.py       DuoAttention in the Qwen2 attention layer
  mlx_vlm/models/qwen2/duoattention/     gates, streaming attention, KV cache, head selection,
                                         chunked pre-fill, text gate training, trained runs/
textqa/                      NIAH benchmark: prompt generation, inference, scoring
videoqa/                     VNBench and NExT-QA loaders, video inference, scoring, video gate training
demo/                        duo_generate.py (generate with DuoAttention), evaluate_video.py,
                             policy_demo.py (the demo video)
scripts/                     setup, data, model, reproduce.sh, summarize_results.py
  jobs/                      the job scripts that produced our results (record only)
results/                     every result file (see below)
report/                      make_report_figures.py: the report's figures and every number it quotes
tests/                       unit tests (pytest)
```

### Result files

Each `.jsonl` file in `results/` holds one line per prompt: the prediction, the answer, the score, the KV cache size (`kv_bytes`) and the time. A `.log` with the same name is that run's console output. Score any file with `python -m textqa.evaluate` (NIAH) or `python -m videoqa.evaluate` (VNBench). "Sparsity" (`s`) in a file name is the fraction of heads made streaming; `r` is the fraction kept as retrieval heads (`r25` = `s0.75`).

The files behind the results table, in `results/niah/` and `results/vnbench/`:

| Setting | NIAH | VNBench |
|---|---|---|
| 7B full attention | `7b_full` | `videog_v1_7b_full_f64` |
| 7B text gates | `7b_textgates_s{0.25,0.5,0.75}` | `7b_textgates_s{0.25,0.5,0.75}_f64` |
| 7B video gates | `7b_videogates_run2_s{0.25,0.5,0.75}` | `videog_v1_7b_r{75,50,25}_f64` |
| 0.5B full attention | `textg_v1_05b_full` | `textg_v1_05b_full_f64` |
| 0.5B text gates | `textg_v1_05b_r{75,50,25}` | `textg_v1_05b_r{75,50,25}_f64` |
| 0.5B video gates | `videog_v1_05b_r{75,50,25}` | `vnbench_f32gates_s{0.25,0.5,0.75}_f64` |

Other runs:

- `niah/7b_videogates_s*`: an earlier run of the same 7B video-gate NIAH setting as `run2`, on another machine.
- `niah/full`, `niah/textgates_s*`, `vnbench/05b_full_f64`: an earlier 0.5B sweep, including sparsities 0.875 and 1.0 (`vnbench/vnbench_f32gates_s0.875`, `s1.0` for video).
- `vnbench/mp_*`, `niah/mp_*`, `nextqa/`, `multipolicy/`: the multi-policy experiments.
- `pooled_probe/`, `vnbench/7b_textgates_s0.75_sanity_p0_f64`: the pooled-head probe.
- `logs/`: queue logs of the job scripts below.

### Job scripts

`scripts/jobs/` holds the scripts that produced the committed results, kept as a record of the exact settings. They ran unattended on our Macs: each waits for the GPU to be free and resumes where it stopped, and a macOS login item restarts it until it finishes. To reproduce the results, use `scripts/reproduce.sh` instead.

| Script | What it ran |
|---|---|
| `niah_sweep.sh` | 0.5B NIAH: full attention and text gates at 5 sparsities |
| `niah_7b.sh` | 7B: download, convert to 4-bit, NIAH with full attention and text gates |
| `eval_7b_textgates_video.sh` | 7B text gates: NIAH at sparsity 0.25, VNBench at 0.25 / 0.5 / 0.75 |
| `eval_7b_videogates_text.sh` | 7B video gates on NIAH at 0.25 / 0.5 / 0.75 |
| `train_7b_video.sh` | 7B video gate training with the paper's lr 0.02 and lambda 0.05 (not finished) |
| `probe_train_memory.py` | peak memory and time per step of gate training at a given frame count |
| `multipolicy_runner.py` | the multi-policy experiments: runs `results/multipolicy/queue.txt` top to bottom |
| `multipolicy_launchd.sh`, `install_multipolicy_launchagent.sh` | run `multipolicy_runner.py` as a login item that restarts after crashes and reboots |
| `smoke_multipolicy.sh` | every queue line on the 0.5B model for a few steps, as a check before a long run |
| `bench_multipolicy.sh` | measured latency and memory of the multi-policy kernels |
| `pooled_probe_7b.sh` | the pooled-head probe evals on VNBench |

## Tests

```bash
mlx_vlm/.venv/bin/python -m pytest -m "not slow"
mlx_vlm/.venv/bin/python -m pytest                 # also loads the real 0.5B model
```

## Acknowledgements

- DuoAttention: Xiao et al., [arXiv:2410.10819](https://arxiv.org/abs/2410.10819), [code](https://github.com/mit-han-lab/duo-attention).
- [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm) (MIT license), which this builds on.
- Benchmarks: [RULER](https://github.com/NVIDIA/RULER) (NIAH), [VNBench / VideoNIAH](https://github.com/CASIA-IVA-Lab/VideoNIAH), [NExT-QA](https://github.com/doc-doc/NExT-QA).
- Model: [LLaVA-OneVision](https://huggingface.co/llava-hf/llava-onevision-qwen2-7b-ov-hf).

MIT 6.5940 (TinyML and Efficient Deep Learning) final project.

## License

MIT, see [`LICENSE`](LICENSE). The bundled `mlx_vlm/` keeps its own MIT license ([`mlx_vlm/LICENSE`](mlx_vlm/LICENSE)), and the benchmark data and models keep their original licenses.
