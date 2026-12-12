import mlx.core as mx

from mlx_vlm.models.qwen2.duoattention.loss import (
    distill_loss,
    duo_loss,
    gate_l1_loss,
    last_tokens_mask,
)


def test_last_tokens_mask():
    mask = last_tokens_mask(2, 5, 2)
    assert mask.tolist() == [[False, False, False, True, True]] * 2


def test_distill_loss_only_counts_masked_tokens():
    full = mx.zeros((1, 4, 3))
    mixed = mx.array([[[9.0] * 3, [9.0] * 3, [1.0] * 3, [3.0] * 3]])
    # Last two tokens: per-token means 1 and 9, averaged -> 5. The 9s are ignored.
    assert distill_loss(full, mixed, last_tokens_mask(1, 4, 2)).item() == 5.0
    assert distill_loss(full, full, last_tokens_mask(1, 4, 2)).item() == 0.0


def test_gate_l1_loss_is_mean_abs_over_all_layers():
    assert gate_l1_loss([mx.array([1.0, 0.0]), mx.array([0.5, -0.5])]).item() == 0.5


def test_duo_loss_gradient_reaches_gates():
    full = mx.zeros((1, 3, 2))
    mask = last_tokens_mask(1, 3, 1)

    def loss_fn(gates):
        mixed = mx.ones((1, 3, 2)) * gates.sum()  # stand-in for the gated model
        return duo_loss(full, mixed, mask, [gates], reg_weight=0.05)

    (total, distill, reg), grad = mx.value_and_grad(loss_fn)(mx.array([0.5, 0.5]))
    assert abs(total.item() - (distill.item() + 0.05 * reg.item())) < 1e-6
    assert grad.shape == (2,) and mx.all(grad != 0).item()
