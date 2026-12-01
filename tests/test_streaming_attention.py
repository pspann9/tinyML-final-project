"""Blocked streaming attention must equal one attention call with the dense
sink + recent mask (the previous implementation), forward and backward."""

import mlx.core as mx
import pytest

from mlx_vlm.models.cache import RotatingKVCache
from mlx_vlm.models.qwen2.duoattention.masks import create_streaming_mask
from mlx_vlm.models.qwen2.duoattention.streaming import streaming_attention

TOL = dict(atol=1e-5, rtol=1e-5)
H, H_KV, D = 4, 2, 16  # grouped-query layout, like the real model


def qkv(L, K=None, seed=0):
    mx.random.seed(seed)
    K = K or L
    return (
        mx.random.normal((1, H, L, D)),
        mx.random.normal((1, H_KV, K, D)),
        mx.random.normal((1, H_KV, K, D)),
    )


def dense(q, k, v, mask):
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5, mask=mask)


@pytest.mark.parametrize(
    "L,sink,recent,block",
    [
        (30, 4, 8, 512),  # one block
        (30, 4, 8, 7),  # many blocks, last one partial
        (30, 4, 8, 3),  # block smaller than the window
        (100, 4, 8, 16),
        (100, 64, 8, 16),  # sink longer than many blocks
        (5, 4, 8, 2),  # sequence shorter than sink + recent
        (300, 16, 64, 50),
        (30, 0, 8, 7),  # no sink tokens
        (30, 4, 100, 7),  # window longer than the sequence: plain causal
    ],
)
def test_matches_dense_streaming_mask(L, sink, recent, block):
    q, k, v = qkv(L)
    expected = dense(q, k, v, create_streaming_mask(L, sink, recent))
    actual = streaming_attention(q, k, v, D**-0.5, sink, recent, block_size=block)
    assert mx.allclose(expected, actual, **TOL).item()


@pytest.mark.parametrize("block", [512, 16, 5])
def test_gradients_match_dense_streaming_mask(block):
    L, sink, recent = 90, 4, 16
    q, k, v = qkv(L)
    w = mx.random.normal((1, H, L, D))  # make the loss depend on every output

    def loss(fn):
        return lambda q, k, v: (fn(q, k, v) * w).sum()

    mask = create_streaming_mask(L, sink, recent)
    expected = mx.grad(loss(lambda q, k, v: dense(q, k, v, mask)), argnums=(0, 1, 2))(q, k, v)
    actual = mx.grad(
        loss(lambda q, k, v: streaming_attention(q, k, v, D**-0.5, sink, recent, block)),
        argnums=(0, 1, 2),
    )(q, k, v)
    for e, a in zip(expected, actual):
        assert mx.allclose(e, a, **TOL).item()


@pytest.mark.parametrize("first,second", [(20, 7), (5, 30), (3, 2), (40, 40)])
@pytest.mark.parametrize("block", [512, 4])
def test_second_prefill_chunk_matches_streaming_cache_mask(first, second, block):
    """A later prefill chunk sees the cache's sink + recent keys plus itself;
    the result must match the cache's own mask over those keys."""
    sink, recent = 4, 8
    cache = RotatingKVCache(max_size=sink + recent, keep=sink)
    _, k1, v1 = qkv(first, seed=1)
    cache.update_and_fetch(k1, v1)

    q, k2, v2 = qkv(second, seed=2)
    mask = cache.make_mask(second, return_array=True)
    keys, values = cache.update_and_fetch(k2, v2)
    expected = dense(q, keys, values, mask)
    actual = streaming_attention(q, keys, values, D**-0.5, sink, recent, block)
    assert mx.allclose(expected, actual, **TOL).item()
