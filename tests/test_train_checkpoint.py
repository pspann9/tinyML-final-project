"""Resuming gate training gives exactly the same result as not stopping.

Uses a toy loss instead of the model, so it runs in milliseconds.
"""

import mlx.core as mx
import mlx.optimizers as optim

from mlx_vlm.models.qwen2.duoattention.train import load_checkpoint, save_checkpoint

TARGET = mx.array([[0.2, 0.9], [0.6, 0.1], [0.4, 0.7]])
loss_and_grad = mx.value_and_grad(lambda g: ((g - TARGET) ** 2).sum())


def new_optimizer():
    return optim.AdamW(learning_rate=0.1, weight_decay=0.0, bias_correction=True)


def run(gates, optimizer, steps):
    for _ in range(steps):
        gates = mx.clip(gates, 0.0, 1.0)
        _, grad = loss_and_grad(gates)
        gates = optimizer.apply_gradients({"g": grad}, {"g": gates})["g"]
        mx.eval(gates, optimizer.state)
    return gates


def test_resume_matches_uninterrupted_training(tmp_path):
    path = tmp_path / "ckpt.safetensors"

    straight = run(mx.ones((3, 2)), new_optimizer(), 10)

    first = new_optimizer()
    gates = run(mx.ones((3, 2)), first, 4)
    save_checkpoint(path, gates, first, 4)

    second = new_optimizer()  # fresh optimizer, as after a restart
    gates, done = load_checkpoint(path, second)
    assert done == 4 and second.step.item() == 4
    resumed = run(gates, second, 6)

    assert mx.array_equal(straight, resumed).item()
    assert not path.with_name("tmp_" + path.name).exists()
