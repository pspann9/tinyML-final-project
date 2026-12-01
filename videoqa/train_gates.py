"""Train DuoAttention gates on video questions instead of text passkeys.

Each training example is: video frames + the multiple-choice question + the
correct answer ("C. Nick"). The gates are trained to keep the model's hidden
states unchanged on every token after the video (question and answer), just
like the passkey training in duoattention/train.py, which this reuses.

  vnbench: VNBench train split (MSRVTT + ActivityNet haystacks, all 9 tasks,
           900 questions); the needle frames are always included.
  nextqa:  NExT-QA official train split (34k questions, 3,870 videos).

Run from the project root (runs are saved in duoattention/runs/<run-name>):
  caffeinate -i mlx_vlm/.venv/bin/python -u -m videoqa.train_gates \
    --dataset vnbench --reg-weight 0.5
A checkpoint is saved every --save-every steps (default 10), so a run can be
stopped with Ctrl+C at any point; add --resume (with the same --dataset,
--frames, --reg-weight, --lr, --model and --run-name) to continue from the
last checkpoint.
"""

import argparse
import random

import mlx.core as mx
import numpy as np

from videoqa.frames import sample_frames
from videoqa.inference import MODEL_ID, build_question, chat_prompt, encode
from videoqa.nextqa.dataset import load_nextqa
from videoqa.vnbench.dataset import load_vnbench

from mlx_vlm.models.qwen2.duoattention.train import train_gates  # noqa: E402  (path set by videoqa.inference)


def training_rows(dataset):
    if dataset == "vnbench":
        return load_vnbench("train", tasks=None, tries=(0,))
    return load_nextqa("train")


def training_prompt(model, processor, row):
    """The chat prompt followed by the correct answer, e.g. '... assistant\\nC. Nick<|im_end|>'."""
    letter = row["answer"]
    option = row["options"]["ABCDE".index(letter)]
    return chat_prompt(model, processor, build_question(row)) + f"{letter}. {option}<|im_end|>"


def video_samples(rows, num_frames, seed=0):
    """make_samples for train_gates: step -> (ids, embeddings, n), going through
    the rows in a fixed shuffled order. n counts every token after the video."""
    order = random.Random(seed).sample(range(len(rows)), len(rows))

    def make(model, processor):
        video_token = model.config.video_token_index

        def sample(step):
            row = rows[order[step % len(rows)]]
            frames = sample_frames(row["video_path"], num_frames, row["needle_time"])
            ids, embeds = encode(model, processor, frames, training_prompt(model, processor, row))
            last_video = int(np.where(np.array(ids[0]) == video_token)[0][-1])
            return ids, embeds, ids.shape[1] - last_video - 1

        return sample

    return make


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["vnbench", "nextqa"], required=True)
    p.add_argument("--frames", type=int, default=16, help="frames per training video")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--reg-weight", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.1, help="constant AdamW learning rate (paper: 0.02)")
    p.add_argument("--run-name", default=None, help="default: <dataset>_lam<reg-weight>")
    p.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    p.add_argument("--save-every", type=int, default=10, help="checkpoint every N steps")
    p.add_argument("--model", default=MODEL_ID)
    args = p.parse_args()

    # MLX otherwise keeps freed buffers cached, taking a 32-frame run from
    # ~7 GB to ~12 GB on a 16 GB Mac (peak in use is ~5.8 GB either way).
    mx.set_cache_limit(1 << 30)

    rows = training_rows(args.dataset)
    print(f"{args.dataset} train: {len(rows)} questions, {args.frames} frames each")
    train_gates(
        num_steps=args.steps,
        reg_weight=args.reg_weight,
        lr=args.lr,
        run_name=args.run_name or f"{args.dataset}_lam{args.reg_weight:g}",
        resume=args.resume,
        save_every=args.save_every,
        model_id=args.model,
        make_samples=video_samples(rows, args.frames),
    )


if __name__ == "__main__":
    main()
