import mlx.core as mx


def last_tokens_mask(batch_size: int, seq_len: int, num_last_tokens: int) -> mx.array:
    positions = mx.arange(seq_len)[None]
    return mx.broadcast_to(positions >= seq_len - num_last_tokens, (batch_size, seq_len))


def distill_loss(full_hidden: mx.array, mixed_hidden: mx.array, mask: mx.array) -> mx.array:
    diff = full_hidden.astype(mx.float32) - mixed_hidden.astype(mx.float32)
    per_token = mx.mean(diff * diff, axis=-1)  # (B, T)
    mask = mask.astype(mx.float32)
    return mx.sum(per_token * mask) / mx.maximum(mx.sum(mask), 1.0)


def gate_l1_loss(gates) -> mx.array:
    if isinstance(gates, (list, tuple)):
        gates = mx.concatenate([g.reshape(-1) for g in gates])
    return mx.mean(mx.abs(gates.astype(mx.float32)))


def duo_loss(full_hidden, mixed_hidden, mask, gates, reg_weight: float = 0.05):
    distill = distill_loss(full_hidden, mixed_hidden, mask)
    reg = gate_l1_loss(gates)
    return distill + reg_weight * reg, distill, reg
