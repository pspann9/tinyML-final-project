import mlx.core as mx


def streaming_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    scale: float,
    sink_size: int,
    recent_size: int,
    block_size: int = 512,
    extra_keys: mx.array = None,
    extra_values: mx.array = None,
    extra_visible_from: mx.array = None,
    extra_bias: float = 0.0,
) -> mx.array:
    """Attention for streaming heads: each query sees the first `sink_size`
    tokens and its own last `recent_size` tokens (itself included). Same result
    as one attention call with the dense mask from `create_streaming_mask`.

    The queries are split into blocks of `block_size`, and each block attends
    only to the sink keys plus the keys its recent window can reach, so the
    work and memory per query are bounded by sink + recent + block instead of
    the whole sequence. This matters most for training: the backward pass of
    attention with an array mask stores the full (queries x keys) score matrix,
    which for long video prompts is several GB per layer.

    queries: (B, H, L, D), the last L positions.
    keys, values: (B, H_kv, K, D) with K >= L, laid out the way both callers
    provide them: the first min(sink_size, K) keys are the sink tokens and the
    rest are consecutive positions ending at the last query. Without a cache
    that is simply every position (K == L); with the streaming cache during a
    multi-token step it is sink + the most recent tokens (the cache's own
    `make_mask` uses the same layout). Single-token decoding with a rotated
    cache does not have this layout and needs no mask, so don't call this then.
    """
    L, K = queries.shape[2], keys.shape[2]
    sinks = min(sink_size, K)
    first_query = K - L  # key index of the first query's position

    outputs = []
    for start in range(0, L, block_size):
        stop = min(start + block_size, L)
        q0, q1 = first_query + start, first_query + stop  # key indices of this block
        lo = max(sinks, q0 - recent_size + 1)  # oldest recent key any query here sees
        if lo <= sinks:
            k, v = keys[..., :q1, :], values[..., :q1, :]
            k_pos = mx.arange(q1)
        else:
            k = mx.concatenate([keys[..., :sinks, :], keys[..., lo:q1, :]], axis=2)
            v = mx.concatenate([values[..., :sinks, :], values[..., lo:q1, :]], axis=2)
            k_pos = mx.concatenate([mx.arange(sinks), mx.arange(lo, q1)])
        q_pos = mx.arange(q0, q1)[:, None]
        k_pos = k_pos[None]
        mask = (q_pos >= k_pos) & ((k_pos < sinks) | (q_pos - k_pos < recent_size))
        if extra_keys is not None:
            k = mx.concatenate([k, extra_keys], axis=2)
            v = mx.concatenate([v, extra_values], axis=2)
            dtype = queries.dtype
            base = mx.where(mask, mx.array(0.0, dtype), mx.array(-mx.inf, dtype))
            extra = mx.where(
                q_pos >= extra_visible_from[None],
                mx.array(extra_bias, dtype),
                mx.array(-mx.inf, dtype),
            )
            mask = mx.concatenate([base, extra], axis=1)
        outputs.append(
            mx.fast.scaled_dot_product_attention(
                queries[..., start:stop, :], k, v, scale=scale, mask=mask
            )
        )
    return outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)
