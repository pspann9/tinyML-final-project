"""Chunked pre-filling: the prompt goes through the model chunk by chunk, and the
streaming heads' cache is pruned to sink + recent after every chunk. Each
query must see exactly what it sees in a one-shot pass, so every chunk size
gives the same hidden states, caches and later decode steps."""

import mlx.core as mx
import pytest

from .duo_reference import close, config
from .test_duo_reorder import SINK, RECENT, make_lm, reference_lm_logits
from mlx_vlm.models.cache import DuoKVCache, KVCache
from mlx_vlm.models.qwen2.duoattention.head_selection import set_duo_attention
from mlx_vlm.models.qwen2.duoattention.prefill import chunked_prefill

L = 41
WINDOW = SINK + RECENT  # 8
# Around every boundary: 1 token, sink, window - 1, window, window + 1, prime, > L.
CHUNK_SIZES = [1, 2, 3, SINK, WINDOW - 1, WINDOW, WINDOW + 1, 13, 40, L, 64, None]
HEADS = {
    "all-retrieval": [[0, 1, 2, 3]] * 3,
    "all-streaming": [[]] * 3,
    "mixed-reordered": [[1, 3], [0, 2], [1]],
    "mixed-contiguous": [[0], [2, 3], [0, 1, 2]],
}


def duo_lm(heads, sink=SINK, recent=RECENT, seed=0):
    lm = make_lm(seed=seed)
    set_duo_attention(lm, True, retrieval_heads=heads, sink_size=sink, recent_size=recent)
    return lm


def logits_of(lm, hidden):
    return lm.lm_head(hidden) if not lm.config.tie_word_embeddings else lm.model.embed_tokens.as_linear(hidden)


@pytest.mark.parametrize("name", HEADS)
@pytest.mark.parametrize("chunk", CHUNK_SIZES, ids=str)
def test_chunked_prefill_matches_oracle(name, chunk):
    heads = HEADS[name]
    ids = mx.random.randint(0, 100, (1, L), key=mx.random.key(1))
    expected = reference_lm_logits(make_lm(), ids, heads, SINK, RECENT)[:, -1]
    lm = duo_lm(heads)
    cache = lm.make_cache()
    hidden = chunked_prefill(lm, ids, cache, chunk_size=chunk)
    assert close(logits_of(lm, hidden), expected)

    for c, ret in zip(cache, heads):
        assert isinstance(c, DuoKVCache) and c.offset == L
        if len(ret) < 4:  # streaming heads present: pruned to exactly sink + recent
            assert c.streaming.state[0].shape[2] == WINDOW
        else:
            assert c.streaming.empty()
        if ret:
            assert c.retrieval.offset == L
        else:
            assert c.retrieval.empty()


@pytest.mark.parametrize("name", HEADS)
@pytest.mark.parametrize("chunk", [1, 3, WINDOW, 13, None], ids=str)
def test_decoding_after_chunked_prefill_matches_oracle(name, chunk):
    """Decode steps, then another multi-token chunk (a follow-up turn), then decode."""
    heads = HEADS[name]
    ids = mx.random.randint(0, 100, (1, L + 12), key=mx.random.key(2))
    expected = reference_lm_logits(make_lm(), ids, heads, SINK, RECENT)
    lm = duo_lm(heads)
    cache = lm.make_cache()
    got = [logits_of(lm, chunked_prefill(lm, ids[:, :L], cache, chunk_size=chunk))[:, None]]
    for t in range(L, L + 3):
        got.append(lm(ids[:, t : t + 1], cache=cache).logits)
    got.append(logits_of(lm, chunked_prefill(lm, ids[:, L + 3 : L + 9], cache, chunk_size=chunk))[:, None])
    for t in range(L + 9, L + 12):
        got.append(lm(ids[:, t : t + 1], cache=cache).logits)
    want = mx.concatenate(
        [expected[:, L - 1 : L], expected[:, L : L + 3], expected[:, L + 8 : L + 9], expected[:, L + 9 :]],
        axis=1,
    )
    assert close(mx.concatenate(got, axis=1), want)
    assert all(c.offset == L + 12 for c in cache)


@pytest.mark.parametrize("sink,recent", [(0, 5), (1, 1), (0, 1), (6, 2), (50, 10), (2, 100)])
def test_window_edge_cases(sink, recent):
    """No sinks, 1-token windows, and windows longer than the prompt."""
    heads = HEADS["mixed-reordered"]
    ids = mx.random.randint(0, 100, (1, 30), key=mx.random.key(3))
    expected = reference_lm_logits(make_lm(), ids, heads, sink, recent)[:, -1]
    for chunk in (1, 4, 7, None):
        lm = duo_lm(heads, sink, recent)
        cache = lm.make_cache()
        assert close(logits_of(lm, chunked_prefill(lm, ids, cache, chunk_size=chunk)), expected), chunk
        assert all(c.streaming.state[0].shape[2] == min(30, sink + recent) for c in cache)


def test_input_embeddings_path_and_batch():
    heads = HEADS["mixed-reordered"]
    lm = duo_lm(heads)
    ids = mx.random.randint(0, 100, (2, L), key=mx.random.key(4))
    embeds = lm.model.embed_tokens(ids) * 1.5  # differs from the ids path on purpose
    one_shot = lm.model(ids, input_embeddings=embeds)[:, -1]
    for chunk in (1, 5, 16):
        hidden = chunked_prefill(lm, ids, lm.make_cache(), input_embeddings=embeds, chunk_size=chunk)
        assert hidden.shape == (2, lm.config.hidden_size)
        assert close(hidden, one_shot)


def test_full_attention_baseline_chunks_too():
    lm = make_lm()
    ids = mx.random.randint(0, 100, (1, L), key=mx.random.key(5))
    one_shot = lm.model(ids)[:, -1]
    for chunk in (1, 6, 300):
        cache = lm.make_cache()
        assert all(type(c) is KVCache for c in cache)
        assert close(chunked_prefill(lm, ids, cache, chunk_size=chunk), one_shot)
        assert all(c.offset == L for c in cache)


def test_streaming_memory_is_constant_in_prompt_length():
    lm = duo_lm(HEADS["all-streaming"])
    sizes = []
    for n in (20, 80, 200):
        cache = lm.make_cache()
        chunked_prefill(lm, mx.zeros((1, n), mx.int32), cache, chunk_size=16)
        sizes.append(sum(c.nbytes for c in cache))
    assert sizes[0] == sizes[1] == sizes[2]


def test_low_precision_stays_close():
    """The real model runs in fp16/bf16: chunking only changes rounding."""
    heads = HEADS["mixed-reordered"]
    lm = duo_lm(heads)
    lm.set_dtype(mx.bfloat16)
    ids = mx.random.randint(0, 100, (1, 64), key=mx.random.key(6))
    one_shot = chunked_prefill(lm, ids, lm.make_cache())
    for chunk in (1, 7, 32):
        chunked = chunked_prefill(lm, ids, lm.make_cache(), chunk_size=chunk)
        assert close(chunked, one_shot, tol=5e-2)


def test_bad_arguments():
    lm = duo_lm(HEADS["mixed-reordered"])
    ids = mx.zeros((1, 5), mx.int32)
    with pytest.raises(ValueError):
        chunked_prefill(lm, ids, lm.make_cache(), chunk_size=0)
    with pytest.raises(ValueError):
        chunked_prefill(lm, ids, lm.make_cache(), input_embeddings=mx.zeros((1, 4, 64)))
    with pytest.raises(ValueError):
        chunked_prefill(lm, mx.zeros((1, 0), mx.int32), lm.make_cache())


def test_compact_is_idempotent_and_safe_on_small_caches():
    cache = DuoKVCache(sink_size=2, recent_size=3)
    cache.compact()  # empty
    k = mx.random.normal((1, 1, 4, 2))
    cache.update_and_fetch(k, k, None, None)
    cache.compact()  # 4 <= 5 tokens: nothing to prune
    assert cache.streaming.keys.shape[2] == 4
    k = mx.random.normal((1, 1, 9, 2))
    cache.update_and_fetch(k, k, None, None)
    cache.compact()
    cache.compact()
    keys = cache.streaming.keys
    assert keys.shape[2] == 5
    # sinks are the first 2 tokens ever; recent are the last 3 of the new chunk
    assert mx.array_equal(keys[..., 2:, :], k[..., -3:, :])


@pytest.mark.slow
@pytest.mark.parametrize("duo", [False, True], ids=["full-attention", "duo-half-streaming"])
def test_real_model_chunked_prefill_matches_one_shot(lm, duo):
    """OneVision-0.5B in its own dtype, ~1.5k tokens (sink 64 + recent 256 is
    far shorter), half the KV heads streaming. Run after training finishes."""
    from mlx_vlm.models.qwen2.duoattention.head_selection import random_retrieval_heads

    if duo:
        n_kv = lm.layers[0].self_attn.n_kv_heads
        heads = random_retrieval_heads(len(lm.layers), n_kv, len(lm.layers) * n_kv // 2, seed=0)
        set_duo_attention(lm, True, retrieval_heads=heads)
    ids = mx.random.randint(0, 20000, (1, 1500), key=mx.random.key(0))

    def last_logits(chunk):
        hidden = chunked_prefill(lm, ids, lm.make_cache(), chunk_size=chunk)
        return logits_of(lm, hidden).astype(mx.float32)

    one_shot = last_logits(None)
    for chunk in (512, 333, 64):
        chunked = last_logits(chunk)
        assert mx.argmax(chunked).item() == mx.argmax(one_shot).item(), chunk
        assert mx.abs(chunked - one_shot).max().item() < 0.05 * mx.abs(one_shot).max().item(), chunk
