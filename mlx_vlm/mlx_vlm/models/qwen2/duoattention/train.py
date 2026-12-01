"""Train DuoAttention gates on synthetic passkey data.

New Training Run (from the project root):

PYTHONPATH=mlx_vlm caffeinate -i mlx_vlm/.venv/bin/python -u -m mlx_vlm.models.qwen2.duoattention.train --reg-weight 0.5

Resume Training Run (same --reg-weight / --run-name):

PYTHONPATH=mlx_vlm caffeinate -i mlx_vlm/.venv/bin/python -u -m mlx_vlm.models.qwen2.duoattention.train --reg-weight 0.5 --resume
"""

import os
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from mlx_vlm import load
from mlx_vlm.models.qwen2.duoattention.data import (
    IGNORE_INDEX,
    MultiplePasskeyRetrievalDataset,
    load_haystack,
)
from mlx_vlm.models.qwen2.duoattention.gates import gated_forward
from mlx_vlm.models.qwen2.duoattention.loss import duo_loss

MODEL_ID = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
DATA_DIR = Path(__file__).resolve().parents[5] / "data" / "duo"
RUNS_DIR = Path(__file__).resolve().parent / "runs"


def save_checkpoint(path, gates, optimizer, step):
    arrays = {"gates": gates}
    arrays.update({f"optimizer.{k}": v for k, v in tree_flatten(optimizer.state)})
    tmp = Path(path).with_name("tmp_" + Path(path).name)
    mx.save_safetensors(str(tmp), arrays, metadata={"step": str(step)})
    os.replace(tmp, path)


def load_checkpoint(path, optimizer):
    arrays, metadata = mx.load(str(path), return_metadata=True)
    gates = arrays.pop("gates")
    optimizer.state = tree_unflatten([(k.removeprefix("optimizer."), v) for k, v in arrays.items()])
    return gates, int(metadata["step"])


def train_gates(num_steps=1000, lr=0.1, reg_weight=0.05, run_name=None, resume=False, save_every=50):
    run_dir = RUNS_DIR / (run_name or f"lam{reg_weight:g}")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.safetensors"
    log_path = run_dir / "log.txt"
    if not resume:
        log_path.write_text("")

    def log(line):
        print(line, flush=True)
        # Reopen each time so the log keeps working even if the file gets
        # replaced (editor save, git checkout) while training runs.
        with open(log_path, "a") as f:
            f.write(line + "\n")

    log(f"run {run_dir.name}: steps={num_steps} lr={lr} reg_weight={reg_weight}")
    model, processor = load(MODEL_ID)
    lm = model.language_model
    gates = mx.ones((len(lm.layers), lm.layers[0].self_attn.n_kv_heads))

    ds = MultiplePasskeyRetrievalDataset(
        load_haystack(DATA_DIR / "PaulGrahamEssays.jsonl"),
        processor.tokenizer,
        context_length_min=1024,
        context_length_max=4096,
        depth_ratio_num_intervals=20,
        min_depth_ratio=0.0,
        max_depth_ratio=1.0,
        seed=0,
    )

    def loss_fn(gates, ids, teacher):
        n = teacher.shape[1]
        student = gated_forward(lm, ids, gates)[:, -n:]
        return duo_loss(teacher, student, mx.ones((1, n)), gates, reg_weight)

    loss_and_grad = mx.value_and_grad(loss_fn)  # gradients for the gates only
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.0, bias_correction=True)

    start = 0
    if resume:
        gates, start = load_checkpoint(checkpoint_path, optimizer)
        for step in range(start):
            ds[step % len(ds)]
        log(f"resumed from step {start}")

    for step in range(start, num_steps):
        sample = ds[step % len(ds)]
        ids = sample["input_ids"][None]
        n = (sample["labels"] != IGNORE_INDEX).sum().item()

        gates = mx.clip(gates, 0.0, 1.0)
        teacher = mx.stop_gradient(lm.model(ids)[:, -n:])
        (loss, distill, reg), grad = loss_and_grad(gates, ids, teacher)
        gates = optimizer.apply_gradients({"g": grad}, {"g": gates})["g"]
        mx.eval(gates, optimizer.state)

        if step % 10 == 0:
            g = mx.clip(gates, 0.0, 1.0)
            log(
                f"step {step}: loss {loss.item():.4f} distill {distill.item():.4f} "
                f"reg {reg.item():.3f}"
                f"<0.1: {(g < 0.1).sum().item()} >0.9: {(g > 0.9).sum().item()}"
            )
        if (step + 1) % save_every == 0:
            save_checkpoint(checkpoint_path, gates, optimizer, step + 1)

    save_checkpoint(checkpoint_path, gates, optimizer, num_steps)
    gates = mx.clip(gates, 0.0, 1.0)
    mx.save(str(run_dir / "gates.npy"), gates)
    log(f"saved {run_dir / 'gates.npy'}")
    log(str(gates))
    return gates


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000, help="total steps (including resumed ones)")
    parser.add_argument("--reg-weight", type=float, default=0.05, help="lambda for the L1 gate penalty")
    parser.add_argument("--run-name", default=None, help="output folder under runs/ (default: lam<reg-weight>)")
    parser.add_argument("--resume", action="store_true", help="continue from runs/<run-name>/checkpoint.safetensors")
    args = parser.parse_args()
    train_gates(
        num_steps=args.steps, reg_weight=args.reg_weight, run_name=args.run_name, resume=args.resume
    )
