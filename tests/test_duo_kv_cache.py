import mlx.core as mx

from mlx_vlm.models.cache import DuoKVCache

SINK, RECENT = 4, 8  # streaming window = 12 tokens


def kv(heads, length):
    return mx.random.normal((1, heads, length, 4)), mx.random.normal((1, heads, length, 4))


def test_mixed_heads_lengths_and_offset():
    cache = DuoKVCache(sink_size=SINK, recent_size=RECENT)
    expected = [  # (new tokens, offset, streaming keys, retrieval keys)
        (20, 20, 20, 20),  # first prefill: streaming not trimmed yet
        (1, 21, 12, 21),  # decode: streaming capped at sink + recent
        (1, 22, 12, 22),
        (5, 27, 16, 27),  # later chunk: 12 - 1 + 5
    ]
    for length, offset, s_len, r_len in expected:
        k_s, v_s, k_r, v_r = cache.update_and_fetch(*kv(1, length), *kv(1, length))
        mx.eval(cache.state)
        assert (cache.offset, k_s.shape[2], k_r.shape[2]) == (offset, s_len, r_len)


def test_streaming_only_layer_still_advances_offset():
    cache = DuoKVCache(sink_size=SINK, recent_size=RECENT)
    for length in (20, 1):
        k_s, v_s, k_r, v_r = cache.update_and_fetch(*kv(2, length), None, None)
        assert k_r is None and v_r is None
    assert cache.offset == 21
    assert k_s.shape[2] == 12
    assert cache.retrieval.empty() and cache.retrieval.nbytes == 0


def test_retrieval_only_layer_with_zero_head_streaming_tensor():
    cache = DuoKVCache(sink_size=SINK, recent_size=RECENT)
    k_s, v_s, k_r, v_r = cache.update_and_fetch(*kv(0, 3), *kv(2, 3))
    assert k_s is None and k_r.shape[2] == 3
    assert cache.offset == 3
    assert len(cache.state) == 1  # only the retrieval cache holds data
    assert cache.streaming.empty()
