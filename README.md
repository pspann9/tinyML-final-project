# DuoAttention for Video LLMs on Apple Silicon

[DuoAttention](https://arxiv.org/abs/2410.10819) for the LLaVA-OneVision video language model (Qwen2 language model), in Apple's [MLX](https://github.com/ml-explore/mlx), running on a Mac.

DuoAttention gives each attention head a trained gate. Heads with high gates are *retrieval heads* and keep the full KV cache. The rest become *streaming heads*: they keep only 64 "sink" tokens and the 256 most recent tokens, so the KV cache shrinks roughly in proportion to the number of streaming heads. The original paper trains the gates on text. We ask whether gates trained on text carry over to video, and whether gates trained on video do better, at 0.5B and 7B.

**Report:** _link coming soon_ · **Results:** [below](#results) · **Reproduce:** [`bash scripts/reproduce.sh`](#reproducing-the-results-one-command)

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

With half of the heads streaming, both sets of gates stay within about 0.05 of full attention on both benchmarks while halving the KV cache. At 25% retrieval heads, video gates hold up better on video and text gates better on text. The 0.5B results are in [`results/SUMMARY.md`](results/SUMMARY.md); regenerate it and the figure with `mlx_vlm/.venv/bin/python scripts/summarize_results.py --figure`. For results by task, length and needle depth, run `textqa.evaluate` or `videoqa.evaluate` on the files in `results/` (see below).

## Getting started

You need an Apple Silicon Mac (MLX runs only there) and Python 3.10 or newer. 16 GB of memory is enough for everything here, including 7B gate training at 32 frames.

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
bash scripts/reproduce.sh full       # the 7B table above (about a day)
bash scripts/reproduce.sh full 05b   # the 0.5B table
```

`reproduce.sh` sets up the environment if needed, runs the unit tests, fetches and converts the model, then runs full attention and the committed text and video gates at 75%, 50% and 25% retrieval heads on NIAH and VNBench. It writes `results/repro_SUMMARY.md`, in the same format as `results/SUMMARY.md`. It can be stopped and rerun: prompts already answered are skipped.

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
(cd mlx_vlm && .venv/bin/python -m mlx_vlm.models.qwen2.duoattention.train --reg-weight 0.5)

# Video: VNBench train split (MSRVTT and ActivityNet haystacks)
$PY -m videoqa.train_gates --dataset vnbench --frames 32 --reg-weight 0.5 --model ~/models/llava-onevision-qwen2-7b-ov-4bit
```

Runs are saved in `mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/<run-name>/`, with a checkpoint every 10 steps; add `--resume` to continue a stopped run.

### Trained gates

In `mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/`:

| Folder | Model | Trained on |
|---|---|---|
| `lam0.5` | 0.5B | text (passkey) |
| `vnbench_f32_lam0.5` | 0.5B | VNBench video, 32 frames |
| `7b_lam0.5` | 7B 4-bit | text (passkey) |
| `7b_vnbench_f32_lam0.5` | 7B 4-bit | VNBench video, 32 frames |

## Further experiments

### Multi-policy heads

Beyond DuoAttention's two head types, we also try giving each KV head one of several policies: full attention, streaming windows of different sizes, or streaming plus one summary token per segment of frames (the mean of its keys and values). The design and runs are in [`results/multipolicy/README.md`](results/multipolicy/README.md) and the final results in [`results/multipolicy/tables.md`](results/multipolicy/tables.md). To regenerate the tables and draw the figures (CPU only):

```bash
mlx_vlm/.venv/bin/python results/multipolicy/make_figures.py   # results/multipolicy/figures/*.png, tables.md
```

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
demo/                        duo_generate.py (generate with DuoAttention), evaluate_video.py
scripts/                     setup, data, model, reproduce.sh, summarize_results.py
  jobs/                      the job scripts that produced our results (record only)
results/                     every result file (.jsonl, one line per prompt); README lists which is which
tests/                       unit tests (pytest)
```

## Tests

```bash
mlx_vlm/.venv/bin/python -m pytest -m "not slow"   # about 30 s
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
