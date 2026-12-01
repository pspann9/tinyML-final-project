"""Train DuoAttention gates on synthetic passkey data.

New Training Run (from the project root):

PYTHONPATH=mlx_vlm caffeinate -i mlx_vlm/.venv/bin/python -u -m mlx_vlm.models.qwen2.duoattention.train --reg-weight 0.5

Resume Training Run (same --reg-weight / --run-name):

PYTHONPATH=mlx_vlm caffeinate -i mlx_vlm/.venv/bin/python -u -m mlx_vlm.models.qwen2.duoattention.train --reg-weight 0.5 --resume
"""

import json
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
from mlx_vlm.models.qwen2.duoattention.head_selection import gates_to_retrieval_heads
from mlx_vlm.models.qwen2.duoattention.loss import duo_loss

MODEL_ID = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
DATA_DIR = Path(__file__).resolve().parents[5] / "data" / "duo"
RUNS_DIR = Path(__file__).resolve().parent / "runs"
# Sparsities whose selected head set is tracked in the log while training.
TRACKED_SPARSITIES = (0.25, 0.5, 0.75)


def top_heads(gates, sparsity):
    """The (layer, kv head) pairs kept as retrieval heads at this sparsity."""
    return {(l, h) for l, hs in enumerate(gates_to_retrieval_heads(gates, sparsity)) for h in hs}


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


def text_samples(model, processor):
    """Synthetic passkey samples. Returns sample(step) -> (ids, None, n), where
    n is how many final tokens to distill on."""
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
    drawn = 0

    def sample(step):
        nonlocal drawn
        # Each draw picks new random passkeys, so on resume draw (and discard)
        # the earlier samples first to get the same passkeys as a straight run.
        while drawn < step:
            ds[drawn % len(ds)]
            drawn += 1
        s = ds[step % len(ds)]
        drawn = step + 1
        return s["input_ids"][None], None, (s["labels"] != IGNORE_INDEX).sum().item()

    return sample


def train_gates(
    num_steps=1000,
    lr=0.1,
    reg_weight=0.05,
    run_name=None,
    resume=False,
    save_every=10,
    model_id=MODEL_ID,
    make_samples=text_samples,
):
    """make_samples(model, processor) must return sample(step) -> (ids,
    input_embeddings or None, n): one training example for that step, where the
    last n tokens are the ones distilled. videoqa/train_gates.py passes video
    samples here."""
    run_dir = RUNS_DIR / (run_name or f"lam{reg_weight:g}")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.safetensors"
    log_path = run_dir / "log.txt"
    history_path = run_dir / "gates_history.jsonl"  # gates at every logged step
    if not resume:
        log_path.write_text("")
        history_path.write_text("")

    def log(line):
        print(line, flush=True)
        # Reopen each time so the log keeps working even if the file gets
        # replaced (editor save, git checkout) while training runs.
        with open(log_path, "a") as f:
            f.write(line + "\n")

    log(f"run {run_dir.name}: model={model_id} steps={num_steps} lr={lr} reg_weight={reg_weight}")
    model, processor = load(model_id)
    lm = model.language_model
    gates = mx.ones((len(lm.layers), lm.layers[0].self_attn.n_kv_heads))
    sample = make_samples(model, processor)

    def loss_fn(gates, ids, embeds, teacher):
        n = teacher.shape[1]
        student = gated_forward(lm, ids, gates, input_embeddings=embeds)[:, -n:]
        return duo_loss(teacher, student, mx.ones((1, n)), gates, reg_weight)

    loss_and_grad = mx.value_and_grad(loss_fn)  # gradients for the gates only
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.0, bias_correction=True)

    start = 0
    if resume:
        gates, start = load_checkpoint(checkpoint_path, optimizer)
        log(f"resumed from step {start}")
    tracked = {s: top_heads(mx.clip(gates, 0.0, 1.0), s) for s in TRACKED_SPARSITIES}

    for step in range(start, num_steps):
        ids, embeds, n = sample(step)
        if embeds is not None:
            embeds = mx.stop_gradient(embeds)

        gates = mx.clip(gates, 0.0, 1.0)
        teacher = mx.stop_gradient(lm.model(ids, input_embeddings=embeds)[:, -n:])
        (loss, distill, reg), grad = loss_and_grad(gates, ids, embeds, teacher)
        gates = optimizer.apply_gradients({"g": grad}, {"g": gates})["g"]
        mx.eval(gates, optimizer.state)

        if step % 10 == 0:
            g = mx.clip(gates, 0.0, 1.0)
            # How many heads entered the kept set at each sparsity since the
            # last log line. All zeros for a long stretch = selection settled.
            swaps = []
            for s in TRACKED_SPARSITIES:
                heads = top_heads(g, s)
                swaps.append(f"s{s:g}:{len(heads - tracked[s])}")
                tracked[s] = heads
            log(
                f"step {step}: loss {loss.item():.4f} distill {distill.item():.4f} "
                f"reg {reg.item():.3f} | gates "
                f"<0.1: {(g < 0.1).sum().item()} >0.9: {(g > 0.9).sum().item()} "
                f"| head swaps {' '.join(swaps)}"
            )
            with open(history_path, "a") as f:
                f.write(json.dumps({"step": step, "gates": g.tolist()}) + "\n")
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
    parser.add_argument("--model", default=MODEL_ID)
    args = parser.parse_args()
    train_gates(
        num_steps=args.steps,
        reg_weight=args.reg_weight,
        run_name=args.run_name,
        resume=args.resume,
        model_id=args.model,
    )
