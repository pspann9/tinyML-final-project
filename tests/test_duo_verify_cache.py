"""Adversarial checks: DuoKVCache / RotatingKVCache under arbitrary chunk orders,
compaction at arbitrary points, tiny windows, and MLX mask alignment."""

import random

import mlx.core as mx
import pytest

from .duo_reference import close, reference_attention, streaming_allowed
from .test_duo_reorder import make_pair
from mlx_vlm.models.cache import DuoKVCache, RotatingKVCache


def run_ops(duo, x, cache, ops):
    """ops: list of ints (chunk sizes) or the string 'compact'."""
    outs, start = [], 0
    for op in ops:
        if op == "compact":
            cache.compact()
            k = cache.streaming.keys
            assert k is None or k.shape[2] <= cache.streaming.max_size
            continue
        mask = "causal" if op > 1 else None
        outs.append(duo(x[:, start : start + op], mask=mask, cache=cache))
        start += op
    assert start == x.shape[1]
    return mx.concatenate(outs, axis=1)


def random_ops(rng, total, max_chunk):
    ops, left = [], total
    while left:
        kind = rng.random()
        if kind < 0.4:
            n = 1
        else:
            n = rng.randint(2, max(2, max_chunk))
        n = min(n, left)
        ops.append(n)
        left -= n
        if rng.random() < 0.4:
            ops.append("compact")
    return ops


WINDOWS = [(0, 1), (1, 1), (0, 3), (3, 1), (2, 2), (3, 5), (5, 1), (4, 9), (7, 2), (20, 4)]


@pytest.mark.parametrize("sink,recent", WINDOWS, ids=str)
@pytest.mark.parametrize("layout", [(4, 4), (8, 4), (14, 2), (7, 1)], ids=str)
def test_fuzz_chunk_orders_vs_oracle(sink, recent, layout):
    rng = random.Random(hash((sink, recent, layout)) & 0xFFFF)
    heads, kv = layout
    base, duo, cfg = make_pair(heads, kv, seed=sink * 31 + recent)
    duo.sink_size, duo.recent_size = sink, recent
    subsets = [(), tuple(range(kv))] + [tuple(sorted(rng.sample(range(kv), rng.randint(0, kv)))) for _ in range(3)]
    for trial in range(6):
        total = rng.randint(1, 60)
        x = mx.random.normal((1, total, cfg.hidden_size), key=mx.random.key(trial))
        ret = subsets[trial % len(subsets)]
        duo.set_retrieval_heads(ret)
        ops = random_ops(rng, total, max_chunk=rng.choice([2, 3, sink + recent, sink + recent + 2, 17]))
        cache = DuoKVCache(sink, recent)
        got = run_ops(duo, x, cache, ops)
        want = reference_attention(base, x, ret, sink, recent)
        assert close(got, want), (ret, ops)
        assert cache.offset == total


@pytest.mark.parametrize("sink,recent", [(0, 1), (1, 1), (3, 5), (2, 7)], ids=str)
def test_multi_token_chunk_after_wrap(sink, recent):
    """Decode until the rotating buffer wraps (_idx < offset), then a multi-token
    chunk, then compact, then decode again."""
    base, duo, cfg = make_pair(8, 4, seed=7)
    duo.sink_size, duo.recent_size = sink, recent
    duo.set_retrieval_heads((1, 3))
    W = sink + recent
    ops = [2] + [1] * (W + 3) + [5, "compact"] + [1] * 3 + [W + 1] + [1, 1, 4, 1]
    total = sum(o for o in ops if o != "compact")
    x = mx.random.normal((2, total, cfg.hidden_size))  # batch 2
    cache = DuoKVCache(sink, recent)
    got = run_ops(duo, x, cache, ops)
    assert close(got, reference_attention(base, x, (1, 3), sink, recent))


def test_wrap_state_is_reached():
    sink, recent = 2, 3
    c = RotatingKVCache(max_size=sink + recent, keep=sink)
    k = mx.zeros((1, 1, 1, 4))
    for _ in range(7):
        c.update_and_fetch(k, k)
    assert c._idx < c.offset  # wrapped: the concat path will have to reorder


def test_rotating_make_mask_matches_absolute_window():
    """make_mask(N) (computed before update) must equal the absolute streaming
    mask restricted to the keys update_and_fetch returns."""
    for sink, recent in [(0, 1), (1, 1), (2, 3), (4, 1), (3, 6)]:
        for pre in [0, 1, 2, sink, sink + recent - 1, sink + recent, sink + recent + 1, 13]:
            for N in sorted({2, 3, max(2, sink + recent), sink + recent + 3}):
                c = RotatingKVCache(max_size=sink + recent, keep=sink)
                # absolute positions stored as key values to recover the mapping
                if pre:
                    pos = mx.arange(pre).astype(mx.float32).reshape(1, 1, pre, 1)
                    c.update_and_fetch(pos, pos)
                mask = c.make_mask(N)
                new = mx.arange(pre, pre + N).astype(mx.float32).reshape(1, 1, N, 1)
                keys, _ = c.update_and_fetch(new, new)
                kpos = keys[0, 0, :, 0].astype(mx.int32)
                q = mx.arange(pre, pre + N)[:, None]
                k = kpos[None]
                want = (q >= k) & ((k < sink) | (q - k < recent))
                if isinstance(mask, str):
                    assert mask == "causal"
                    Lk = keys.shape[2]
                    got = (mx.arange(N)[:, None] + (Lk - N)) >= mx.arange(Lk)[None]
                else:
                    got = mx.broadcast_to(mask, want.shape)
                assert mx.array_equal(got, want).item(), (sink, recent, pre, N)
                # every key the absolute mask needs is present in the buffer
                full = streaming_allowed(pre + N, sink, recent)[pre:]
                needed = set(mx.where(full.any(0), mx.arange(pre + N), -1).tolist()) - {-1}
                assert needed <= set(kpos.tolist()), (sink, recent, pre, N)


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16, mx.bfloat16], ids=str)
def test_sdpa_causal_string_is_bottom_right_aligned(dtype):
    """mask='causal' with q_len < k_len must mean query i sits at k_len - q_len + i."""
    B, H, D = 1, 2, 16
    for qL, kL in [(1, 5), (3, 7), (4, 4), (5, 300)]:
        q = mx.random.normal((B, H, qL, D)).astype(dtype)
        k = mx.random.normal((B, H, kL, D)).astype(dtype)
        v = mx.random.normal((B, H, kL, D)).astype(dtype)
        got = mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5, mask="causal")
        m = (mx.arange(qL)[:, None] + kL - qL) >= mx.arange(kL)[None]
        want = mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5, mask=m)
        assert close(got, want, tol=1e-2 if dtype != mx.float32 else 1e-5)


def test_prompt_shorter_than_sink_then_long_chunks():
    sink, recent = 10, 3
    base, duo, cfg = make_pair(8, 4, seed=11)
    duo.sink_size, duo.recent_size = sink, recent
    duo.set_retrieval_heads((0,))
    ops = [4, "compact", 1, 2, "compact", 9, "compact", 1, 12, "compact", 1]
    total = sum(o for o in ops if o != "compact")
    x = mx.random.normal((1, total, cfg.hidden_size))
    got = run_ops(duo, x, DuoKVCache(sink, recent), ops)
    assert close(got, reference_attention(base, x, (0,), sink, recent))
