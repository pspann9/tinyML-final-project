import mlx.core as mx


def create_streaming_mask(N: int, sink_size: int, recent_size: int) -> mx.array:
    q_idx = mx.arange(N)[:, None]
    k_idx = mx.arange(N)[None]
    return (q_idx >= k_idx) & ((k_idx < sink_size) | (q_idx - k_idx < recent_size))
