"""DuoAttention on tiny random models (fast, no checkpoint needed)."""

import mlx.core as mx
import pytest

from mlx_vlm.models.cache import DuoKVCache, KVCache, make_prompt_cache
from mlx_vlm.models.llava_onevision.config import TextConfig
from mlx_vlm.models.llava_onevision.language import LanguageModel
from mlx_vlm.models.qwen2.duoattention.head_selection import set_duo_attention
from mlx_vlm.models.qwen2.language import Attention, DuoAttention

TOL = dict(atol=1e-4, rtol=1e-4)
CHUNKS = [20, 7, 1, 1, 1, 1, 1]  # two prefill chunks, then decode steps


def tiny_config(layers=3):
    # Same head layout as OneVision-0.5B (14 query heads, 2 KV heads), tiny width.
    return TextConfig(
        hidden_size=112,
        num_hidden_layers=layers,
        intermediate_size=256,
        num_attention_heads=14,
        num_key_value_heads=2,
        vocab_size=100,
    )


def run_chunks(attn, x, cache):
    outputs, start = [], 0
    for n in CHUNKS:
        mask = "causal" if n > 1 else None
        outputs.append(attn(x[:, start : start + n], mask=mask, cache=cache))
        start += n
    return mx.concatenate(outputs, axis=1)


@pytest.fixture
def layers():
    mx.random.seed(0)
    base = Attention(tiny_config())
    duo = DuoAttention(tiny_config())
    duo.update(base.parameters())
    return base, duo, mx.random.normal((1, sum(CHUNKS), 112))


def test_all_retrieval_heads_equal_normal_attention(layers):
    base, duo, x = layers
    duo.set_retrieval_heads([0, 1])
    expected = run_chunks(base, x, KVCache())
    actual = run_chunks(duo, x, DuoKVCache())
    assert mx.allclose(expected, actual, **TOL).item()


def test_streaming_cached_matches_uncached(layers):
    base, duo, x = layers
    duo.set_retrieval_heads([1])
    duo.sink_size, duo.recent_size = 4, 8
    uncached = duo(x, mask="causal")  # dense streaming mask, no cache
    cached = run_chunks(duo, x, DuoKVCache(sink_size=4, recent_size=8))
    assert mx.allclose(uncached, cached, **TOL).item()
    assert not mx.allclose(uncached, base(x, mask="causal"), **TOL).item()


@pytest.mark.parametrize(
    "heads",
    [[[0], [0, 1], []], [[], [], []], [[], [], [0, 1]]],
    ids=["mixed", "all-streaming", "mostly-streaming"],
)
def test_language_model_cached_matches_uncached(heads):
    mx.random.seed(0)
    lm = LanguageModel(tiny_config())
    ids = mx.random.randint(0, 100, (1, 30))

    set_duo_attention(lm, True, retrieval_heads=heads, sink_size=4, recent_size=8)
    caches = make_prompt_cache(lm)
    assert all(isinstance(c, DuoKVCache) for c in caches)

    uncached = lm(ids).logits
    cached = [lm(ids[:, :24], cache=caches).logits]
    cached += [lm(ids[:, t : t + 1], cache=caches).logits for t in range(24, 30)]
    assert mx.allclose(uncached, mx.concatenate(cached, axis=1), **TOL).item()
    assert [c.offset for c in caches] == [30, 30, 30]


def test_switching_on_and_off_keeps_weights():
    mx.random.seed(0)
    lm = LanguageModel(tiny_config())
    ids = mx.random.randint(0, 100, (1, 30))
    baseline = lm(ids).logits
    q_weight = lm.layers[0].self_attn.q_proj.weight

    set_duo_attention(lm, True, retrieval_heads=[[1], [1], [1]])
    assert all(type(l.self_attn) is DuoAttention and l.use_duo for l in lm.layers)
    assert lm.layers[0].self_attn.q_proj.weight is q_weight

    set_duo_attention(lm, False)
    assert all(type(l.self_attn) is Attention and not l.use_duo for l in lm.layers)
    assert all(type(c) is KVCache for c in make_prompt_cache(lm))
    assert mx.allclose(lm(ids).logits, baseline, **TOL).item()


def test_config_flag_builds_duo_attention():
    config = tiny_config(layers=2)
    config.use_duo_attention = True
    assert all(type(l.self_attn) is DuoAttention for l in LanguageModel(config).layers)


def test_bad_retrieval_heads_are_rejected():
    lm = LanguageModel(tiny_config())
    with pytest.raises(ValueError):
        set_duo_attention(lm, True, retrieval_heads=[[5], [], []])  # head 5 doesn't exist
    with pytest.raises(ValueError):
        set_duo_attention(lm, True, retrieval_heads=[[0, 0], [], []])  # duplicate head
    with pytest.raises(ValueError):
        set_duo_attention(lm, True, retrieval_heads=[[], []])  # 2 entries for 3 layers
