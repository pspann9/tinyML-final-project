"""Weight reordering for DuoAttention: retrieval and streaming heads are stored
as contiguous blocks of the q/k/v/o projections, so the forward pass slices
instead of gathering. Every test checks against an independent dense oracle."""

import itertools
import random

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from .duo_reference import close, config, reference_attention, run_chunks
from mlx_vlm.models.cache import DuoKVCache, make_prompt_cache
from mlx_vlm.models.llava_onevision.language import LanguageModel
from mlx_vlm.models.qwen2.duoattention.gates import gated_attention
from mlx_vlm.models.qwen2.duoattention.head_selection import set_duo_attention
from mlx_vlm.models.qwen2.language import Attention, DuoAttention

SINK, RECENT = 3, 5
LAYOUTS = {  # (query heads, KV heads): GQA groups of 1, 2 and 7
    "mha-4": (4, 4),
    "gqa-8x4": (8, 4),
    "gqa-14x2": (14, 2),  # OneVision-0.5B head layout
    "gqa-12x6": (12, 6),
}


def make_pair(heads, kv_heads, head_dim=8, seed=0):
    """A plain Attention and a DuoAttention with the same random weights
    (non-zero q/k/v biases, as in Qwen2)."""
    mx.random.seed(seed)
    cfg = config(heads, kv_heads, head_dim)
    base = Attention(cfg)
    for proj in (base.q_proj, base.k_proj, base.v_proj):
        proj.bias = mx.random.normal(proj.bias.shape)
    duo = DuoAttention(cfg)
    duo.update(base.parameters())
    duo.sink_size, duo.recent_size = SINK, RECENT
    mx.eval(base.parameters(), duo.parameters())
    return base, duo, cfg


def all_subsets(n):
    return [c for r in range(n + 1) for c in itertools.combinations(range(n), r)]


def weights(module):
    return {k: v for k, v in tree_flatten(module.parameters())}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_every_head_subset_matches_oracle(layout):
    heads, kv_heads = LAYOUTS[layout]
    base, duo, cfg = make_pair(heads, kv_heads)
    x = mx.random.normal((2, 17, cfg.hidden_size))  # batch of 2
    for ret in all_subsets(kv_heads):
        duo.set_retrieval_heads(ret)
        expected = reference_attention(base, x, ret, SINK, RECENT)
        assert close(duo(x, mask="causal"), expected), ret


@pytest.mark.parametrize("layout", LAYOUTS)
def test_cached_chunks_and_decode_match_oracle(layout):
    heads, kv_heads = LAYOUTS[layout]
    base, duo, cfg = make_pair(heads, kv_heads, seed=1)
    chunks = [6, 1, 4, 9, 1, 1, 1]  # prefill chunks, decode, a later chunk, decode
    x = mx.random.normal((1, sum(chunks), cfg.hidden_size))
    for ret in all_subsets(kv_heads):
        duo.set_retrieval_heads(ret)
        got = run_chunks(duo, x, DuoKVCache(SINK, RECENT), chunks)
        assert close(got, reference_attention(base, x, ret, SINK, RECENT)), ret


def test_non_contiguous_heads_physically_reorder_weights():
    base, duo, _ = make_pair(8, 4)
    original = weights(base)
    duo.set_retrieval_heads([1, 3])
    assert duo.is_reordered and duo._kv_order == (1, 3, 0, 2)
    w = weights(duo)
    hd = 8
    group_rows = 2 * hd  # q rows per KV head
    for p, h in enumerate(duo._kv_order):
        q = slice(p * group_rows, (p + 1) * group_rows)
        q0 = slice(h * group_rows, (h + 1) * group_rows)
        kv, kv0 = slice(p * hd, (p + 1) * hd), slice(h * hd, (h + 1) * hd)
        assert mx.array_equal(w["q_proj.weight"][q], original["q_proj.weight"][q0])
        assert mx.array_equal(w["q_proj.bias"][q], original["q_proj.bias"][q0])
        for name in ("k_proj", "v_proj"):
            assert mx.array_equal(w[f"{name}.weight"][kv], original[f"{name}.weight"][kv0])
            assert mx.array_equal(w[f"{name}.bias"][kv], original[f"{name}.bias"][kv0])
        assert mx.array_equal(w["o_proj.weight"][:, q], original["o_proj.weight"][:, q0])


@pytest.mark.parametrize("ret", [(), (0,), (0, 1), (2, 3), (0, 1, 2, 3), (3,)])
def test_contiguous_heads_never_copy_weights(ret):
    """A retrieval block already at either end needs only slicing."""
    base, duo, _ = make_pair(8, 4)
    q_weight = duo.q_proj.weight
    duo.set_retrieval_heads(ret)
    assert not duo.is_reordered
    assert duo.q_proj.weight is q_weight


def test_onevision_layout_never_copies():
    """With 2 KV heads every retrieval set is contiguous."""
    base, duo, _ = make_pair(14, 2)
    q_weight = duo.q_proj.weight
    for ret in all_subsets(2):
        duo.set_retrieval_heads(ret)
        assert not duo.is_reordered and duo.q_proj.weight is q_weight


def test_random_sequence_of_head_changes_and_restore():
    """Re-setting heads permutes from the current layout; restore is exact."""
    base, duo, cfg = make_pair(12, 6, seed=2)
    original = weights(base)
    x = mx.random.normal((1, 11, cfg.hidden_size))
    rng = random.Random(0)
    for _ in range(25):
        ret = tuple(sorted(rng.sample(range(6), rng.randint(0, 6))))
        duo.set_retrieval_heads(ret)
        assert duo.retrieval_heads == ret
        assert close(duo(x, mask="causal"), reference_attention(base, x, ret, SINK, RECENT)), ret
    duo.restore_head_order()
    assert not duo.is_reordered
    restored = weights(duo)
    assert restored.keys() == original.keys()
    assert all(mx.array_equal(restored[k], original[k]) for k in original)


def test_bad_heads_leave_layout_untouched():
    base, duo, _ = make_pair(8, 4)
    duo.set_retrieval_heads([0, 2])
    before = (duo._kv_order, duo.retrieval_heads, weights(duo))
    for bad in ([4], [-1], [1, 1]):
        with pytest.raises(ValueError):
            duo.set_retrieval_heads(bad)
    assert (duo._kv_order, duo.retrieval_heads) == before[:2]
    assert all(mx.array_equal(weights(duo)[k], v) for k, v in before[2].items())


def quantized_pair(heads, kv_heads, head_dim, group_size):
    base, duo, cfg = make_pair(heads, kv_heads, head_dim)
    nn.quantize(base, group_size=group_size, bits=4)
    nn.quantize(duo, group_size=group_size, bits=4)
    duo.update(base.parameters())
    mx.eval(base.parameters(), duo.parameters())
    return base, duo, cfg


def test_quantized_projections_reorder():
    # head_dim 32, GQA 2: k/v rows per head 32, o_proj columns per KV head 64.
    base, duo, cfg = quantized_pair(8, 4, head_dim=32, group_size=32)
    assert isinstance(duo.o_proj, nn.QuantizedLinear)
    x = mx.random.normal((1, 13, cfg.hidden_size))
    chunks = [5, 1, 6, 1]
    for ret in [(1, 3), (0, 2), (2,), (0, 3), (1, 2)]:
        duo.set_retrieval_heads(ret)
        expected = reference_attention(base, x, ret, SINK, RECENT)
        assert close(duo(x, mask="causal"), expected, tol=1e-3), ret
        got = run_chunks(duo, x, DuoKVCache(SINK, RECENT), chunks)
        assert close(got, expected, tol=1e-3), ret
    duo.restore_head_order()
    w, w0 = weights(duo), weights(base)
    assert all(mx.array_equal(w[k], w0[k]) for k in w0)


def test_quantization_group_straddling_heads_is_rejected_atomically():
    # o_proj: 8 KV heads x 32 input columns each, but groups of 64 columns.
    base, duo, _ = quantized_pair(8, 8, head_dim=32, group_size=64)
    before = weights(duo)
    with pytest.raises(ValueError, match="straddles"):
        duo.set_retrieval_heads([0, 2])
    assert not duo.is_reordered and duo.retrieval_heads == tuple(range(8))
    assert all(mx.array_equal(weights(duo)[k], v) for k, v in before.items())


def make_lm(heads=8, kv_heads=4, layers=3, seed=0):
    mx.random.seed(seed)
    lm = LanguageModel(config(heads, kv_heads, layers=layers))
    for layer in lm.layers:
        for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
            proj.bias = mx.random.normal(proj.bias.shape)
    mx.eval(lm.parameters())
    return lm


def test_language_model_cached_matches_uncached_with_reordering():
    lm = make_lm()
    ids = mx.random.randint(0, 100, (1, 30))
    heads = [[1, 3], [0, 2], [1]]  # all need a physical reorder
    set_duo_attention(lm, True, retrieval_heads=heads, sink_size=SINK, recent_size=RECENT)
    assert all(l.self_attn.is_reordered for l in lm.layers)
    uncached = lm(ids).logits
    caches = make_prompt_cache(lm)
    cached = [lm(ids[:, :13], cache=caches).logits, lm(ids[:, 13:24], cache=caches).logits]
    cached += [lm(ids[:, t : t + 1], cache=caches).logits for t in range(24, 30)]
    assert close(uncached, mx.concatenate(cached, axis=1))


def test_switching_off_restores_original_weights_and_outputs():
    lm = make_lm()
    ids = mx.random.randint(0, 100, (1, 30))
    baseline = lm(ids).logits
    original = weights(lm)

    set_duo_attention(lm, True, retrieval_heads=[[1, 3], [0, 2], [3]])
    reordered = lm(ids).logits
    set_duo_attention(lm, True, retrieval_heads=[[0, 2], [1], []])  # re-set while on
    set_duo_attention(lm, True, retrieval_heads=[[1, 3], [0, 2], [3]])
    assert close(lm(ids).logits, reordered)

    set_duo_attention(lm, False)
    assert all(type(l.self_attn) is Attention for l in lm.layers)
    now = weights(lm)
    assert now.keys() == original.keys()
    assert all(mx.array_equal(now[k], original[k]) for k in original)
    assert mx.array_equal(lm(ids).logits, baseline)


def test_all_retrieval_with_reordering_history_equals_baseline():
    lm = make_lm()
    ids = mx.random.randint(0, 100, (1, 25))
    baseline = lm(ids).logits
    set_duo_attention(lm, True, retrieval_heads=[[1, 3]] * 3)
    set_duo_attention(lm, True, retrieval_heads=[[0, 1, 2, 3]] * 3)
    assert close(lm(ids).logits, baseline)


def test_bad_heads_for_any_layer_leave_model_untouched():
    lm = make_lm()
    with pytest.raises(ValueError):
        set_duo_attention(lm, True, retrieval_heads=[[1, 3], [0, 2], [4]])
    assert all(type(l.self_attn) is Attention for l in lm.layers)


def test_gate_training_refuses_reordered_weights():
    base, duo, cfg = make_pair(8, 4)
    x = mx.random.normal((1, 5, cfg.hidden_size))
    gates = mx.ones((4,))
    gated_attention(duo, x, gates)  # original order: fine
    duo.set_retrieval_heads([1, 3])
    with pytest.raises(ValueError, match="original head order"):
        gated_attention(duo, x, gates)


def reference_lm_logits(lm, ids, heads, sink, recent):
    """Whole-model oracle: the dense per-head reference in every layer of an
    untouched copy of the model."""
    m = lm.model
    h = m.embed_tokens(ids)
    for layer, ret in zip(m.layers, heads):
        h = h + reference_attention(layer.self_attn, layer.input_layernorm(h), ret, sink, recent)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    h = m.norm(h)
    return m.embed_tokens.as_linear(h) if lm.config.tie_word_embeddings else lm.lm_head(h)


@pytest.mark.parametrize(
    "heads", [[[1, 3], [0, 2], [1]], [[0, 2], [3], [0, 1, 3]], [[], [1, 2], [0, 3]]]
)
def test_set_duo_attention_end_to_end_matches_oracle(heads):
    oracle = make_lm(seed=3)  # same seed -> same weights, never switched
    lm = make_lm(seed=3)
    ids = mx.random.randint(0, 100, (1, 23))
    expected = reference_lm_logits(oracle, ids, heads, SINK, RECENT)
    set_duo_attention(lm, True, retrieval_heads=heads, sink_size=SINK, recent_size=RECENT)
    assert close(lm(ids).logits, expected)
    caches = make_prompt_cache(lm)
    cached = [lm(ids[:, :9], cache=caches).logits, lm(ids[:, 9:20], cache=caches).logits]
    cached += [lm(ids[:, t : t + 1], cache=caches).logits for t in range(20, 23)]
    assert close(mx.concatenate(cached, axis=1), expected)
