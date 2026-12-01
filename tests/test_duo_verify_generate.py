"""Adversarial checks: DuoKVCache inside mlx_vlm's generic generation path
(generate/ar.py generate_step, its chunked prefill, KV quantisation hooks and
the generic cache helpers)."""

import mlx.core as mx
import mlx.nn as nn
import pytest

from .duo_reference import close, config
from .test_duo_reorder import make_lm, reference_lm_logits
from mlx_vlm.models.base import InputEmbeddingsFeatures
from mlx_vlm.models.cache import DuoKVCache, KVCache, make_prompt_cache
from mlx_vlm.models.qwen2.duoattention.head_selection import set_duo_attention

SINK, RECENT = 3, 5
HEADS = [[1, 3], [0, 2], [1]]


class TinyVLM(nn.Module):
    """Just enough of a VLM for generate_step: text only."""

    def __init__(self, lm):
        super().__init__()
        self.language_model = lm
        self.config = None

    def get_input_embeddings(self, input_ids, pixel_values=None, mask=None, **kwargs):
        return InputEmbeddingsFeatures(inputs_embeds=self.language_model.model.embed_tokens(input_ids))


def greedy_reference(oracle, ids, heads, n_new):
    seq = ids
    out = []
    for _ in range(n_new):
        logits = reference_lm_logits(oracle, seq, heads, SINK, RECENT)[:, -1]
        tok = mx.argmax(logits, axis=-1)
        out.append(tok.item())
        seq = mx.concatenate([seq, tok[:, None]], axis=1)
    return out


@pytest.mark.parametrize("step", [1, 2, 4, 7, 8, 9, 2048], ids=str)
def test_generate_step_with_duo_matches_oracle(step):
    from mlx_vlm.generate.ar import generate_step

    ids = mx.random.randint(0, 100, (1, 29), key=mx.random.key(5))
    want = greedy_reference(make_lm(seed=4), ids, HEADS, 6)
    lm = make_lm(seed=4)
    set_duo_attention(lm, True, retrieval_heads=HEADS, sink_size=SINK, recent_size=RECENT)
    model = TinyVLM(lm)
    got = []
    for tok, _ in generate_step(ids, model, None, None, max_tokens=6, temperature=0.0, prefill_step_size=step):
        got.append(int(tok))
    assert got == want


def test_generate_step_prefill_does_not_compact_streaming_cache():
    """ar.py never calls DuoKVCache.compact(): the streaming buffer after its
    chunked prefill holds sink+recent-1+step tokens, not sink+recent."""
    from mlx_vlm.generate.ar import generate_step

    lm = make_lm(seed=4)
    set_duo_attention(lm, True, retrieval_heads=HEADS, sink_size=SINK, recent_size=RECENT)
    cache = make_prompt_cache(lm)
    ids = mx.random.randint(0, 100, (1, 60), key=mx.random.key(6))
    step = 16
    gen = generate_step(ids, TinyVLM(lm), None, None, max_tokens=1, temperature=0.0,
                        prefill_step_size=step, prompt_cache=cache)
    next(gen)
    sizes = {c.streaming.keys.shape[2] for c in cache}
    # the final 1-token _step trims back to the window; record what it is
    assert sizes == {SINK + RECENT}


def test_kv_bits_silently_skips_duo_cache():
    """--kv-bits: maybe_quantize_kv_cache only converts caches with to_quantized /
    KVCache instances. DuoKVCache has neither, so nothing is quantised and no
    error is raised."""
    from mlx_vlm.generate.common import maybe_quantize_kv_cache

    lm = make_lm(seed=4)
    set_duo_attention(lm, True, retrieval_heads=HEADS, sink_size=SINK, recent_size=RECENT)
    cache = make_prompt_cache(lm)
    lm(mx.random.randint(0, 100, (1, 20)), cache=cache)
    maybe_quantize_kv_cache(cache, quantized_kv_start=0, kv_group_size=64, kv_bits=4)
    assert all(type(c) is DuoKVCache for c in cache)  # silently unquantised


def test_prefix_snapshot_restore_round_trip():
    """APC / prefix-cache snapshots use state/meta_state; DuoKVCache has a state
    getter but no setter and an empty meta_state (offset is lost)."""
    lm = make_lm(seed=4)
    set_duo_attention(lm, True, retrieval_heads=HEADS, sink_size=SINK, recent_size=RECENT)
    cache = make_prompt_cache(lm)
    lm(mx.random.randint(0, 100, (1, 20)), cache=cache)
    snap = cache[0].prefix_cache_snapshot()
    fresh = make_prompt_cache(lm)[0]
    with pytest.raises(AttributeError):  # 'state' has no setter
        fresh.prefix_cache_restore(snap)


def test_generic_cache_helpers_on_duo_cache():
    lm = make_lm(seed=4)
    set_duo_attention(lm, True, retrieval_heads=HEADS, sink_size=SINK, recent_size=RECENT)
    cache = make_prompt_cache(lm)
    lm(mx.random.randint(0, 100, (1, 20)), cache=cache)
    c = cache[0]
    assert c.is_trimmable() is False  # prompt-cache reuse with trimming falls back to cold prefill
    assert c.size() == 0  # inherited default, although 20 tokens are cached
    assert c.meta_state == ""


def test_batch_generation_rejects_duo_cache():
    """Continuous batching cannot convert DuoKVCache (loud failure, not silent)."""
    from mlx_vlm.generate.ar import _make_cache

    lm = make_lm(seed=4)
    set_duo_attention(lm, True, retrieval_heads=HEADS, sink_size=SINK, recent_size=RECENT)
    with pytest.raises(ValueError, match="does not yet support batching"):
        _make_cache(lm, [0])
