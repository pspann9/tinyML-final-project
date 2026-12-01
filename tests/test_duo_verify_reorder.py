"""Adversarial checks: weight reordering under random on/off/head-set histories,
GQA groups 1..7, quantisation, dtypes, batches, and code that touches the
projections while they are reordered."""

import random

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from .duo_reference import close, config, reference_attention
from .test_duo_reorder import make_lm, reference_lm_logits, make_pair, weights
from mlx_vlm.models.cache import DuoKVCache, make_prompt_cache
from mlx_vlm.models.llava_onevision.language import LanguageModel
from mlx_vlm.models.qwen2.duoattention.head_selection import set_duo_attention
from mlx_vlm.models.qwen2.duoattention.prefill import chunked_prefill
from mlx_vlm.models.qwen2.language import Attention, DuoAttention

SINK, RECENT = 3, 5


def lm_with(heads, kv, layers=3, seed=0, head_dim=8):
    mx.random.seed(seed)
    lm = LanguageModel(config(heads, kv, head_dim=head_dim, layers=layers))
    for layer in lm.layers:
        for p in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
            p.bias = mx.random.normal(p.bias.shape)
    mx.eval(lm.parameters())
    return lm


def logits_of(lm, hidden):
    return lm.model.embed_tokens.as_linear(hidden) if lm.config.tie_word_embeddings else lm.lm_head(hidden)


@pytest.mark.parametrize("layout", [(4, 4), (6, 3), (8, 2), (12, 3), (14, 2), (7, 1), (10, 2), (12, 2)], ids=str)
def test_random_on_off_histories(layout):
    """Random sequences of set_duo_attention (on with per-layer head sets, on
    with heads=None, off) and direct set_retrieval_heads; check each state
    against the oracle and bit-exact weights whenever switched off."""
    heads, kv = layout
    rng = random.Random(heads * 100 + kv)
    oracle = lm_with(heads, kv, seed=heads)
    lm = lm_with(heads, kv, seed=heads)
    original = dict(tree_flatten(lm.parameters()))
    ids = mx.random.randint(0, 100, (2, 19), key=mx.random.key(kv))
    current = None  # per-layer retrieval sets, None = off
    for step in range(12):
        r = rng.random()
        if r < 0.2:
            set_duo_attention(lm, False)
            current = None
            now = dict(tree_flatten(lm.parameters()))
            assert all(mx.array_equal(now[k], v).item() for k, v in original.items())
            assert all(type(l.self_attn) is Attention for l in lm.layers)
            assert close(lm(ids).logits, oracle(ids).logits, tol=1e-5)
            continue
        if r < 0.3 and current is not None:
            set_duo_attention(lm, True, sink_size=SINK, recent_size=RECENT)  # heads=None keeps layout
        elif r < 0.45 and current is not None:
            i = rng.randrange(3)
            new = sorted(rng.sample(range(kv), rng.randint(0, kv)))
            lm.layers[i].self_attn.set_retrieval_heads(new)
            current[i] = new
        else:
            current = [sorted(rng.sample(range(kv), rng.randint(0, kv))) for _ in range(3)]
            set_duo_attention(lm, True, retrieval_heads=current, sink_size=SINK, recent_size=RECENT)
        want = reference_lm_logits(oracle, ids, current, SINK, RECENT)
        assert close(lm(ids).logits, want), (step, current)
        cache = make_prompt_cache(lm)
        hidden = chunked_prefill(lm, ids, cache, chunk_size=rng.choice([1, 2, 5, 8, 9]))
        assert close(logits_of(lm, hidden), want[:, -1]), (step, current)
    set_duo_attention(lm, False)
    now = dict(tree_flatten(lm.parameters()))
    assert all(mx.array_equal(now[k], v).item() for k, v in original.items())


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("layout,head_dim", [((8, 4), 32), ((8, 2), 32), ((4, 4), 64), ((14, 2), 16), ((6, 3), 32)], ids=str)
def test_quantized_reorder_or_reject(bits, group_size, layout, head_dim):
    heads, kv = layout
    if (heads * head_dim) % group_size:
        pytest.skip("hidden size not quantisable with this group size")
    base, duo, cfg = make_pair(heads, kv, head_dim=head_dim)
    nn.quantize(base, group_size=group_size, bits=bits)
    nn.quantize(duo, group_size=group_size, bits=bits)
    duo.update(base.parameters())
    mx.eval(base.parameters(), duo.parameters())
    before = weights(duo)
    o_block = (heads // kv) * head_dim  # o_proj input columns per KV head
    ok = o_block % group_size == 0
    x = mx.random.normal((2, 11, cfg.hidden_size))
    ret = [h for h in range(kv) if h % 2 == 1]  # non-contiguous when kv >= 4
    contiguous = ret == list(range(len(ret))) or ret == list(range(kv - len(ret), kv))
    if ok or contiguous:
        duo.set_retrieval_heads(ret)
        want = reference_attention(base, x, ret, SINK, RECENT)
        assert close(duo(x, mask="causal"), want, tol=1e-3)
        cache = DuoKVCache(SINK, RECENT)
        outs = [duo(x[:, :4], mask="causal", cache=cache), duo(x[:, 4:5], cache=cache)]
        outs.append(duo(x[:, 5:], mask="causal", cache=cache))
        assert close(mx.concatenate(outs, axis=1), want, tol=1e-3)
        duo.restore_head_order()
        after = weights(duo)
        assert all(mx.array_equal(after[k], v).item() for k, v in before.items())
    else:
        with pytest.raises(ValueError, match="straddles"):
            duo.set_retrieval_heads(ret)
        after = weights(duo)
        assert not duo.is_reordered
        assert all(mx.array_equal(after[k], v).item() for k, v in before.items())


def test_quantized_reject_in_later_layer_leaves_every_layer_untouched():
    """A quantisation-group rejection in layer 1 must fail before layer 0 changes."""
    lm = lm_with(16, 8, layers=2, head_dim=32)  # o_proj block = 2*32 = 64 columns
    # 128-column groups straddle KV heads in o_proj (attention projections only)
    nn.quantize(lm, group_size=128, bits=4, class_predicate=lambda p, m: isinstance(m, nn.Linear) and "self_attn" in p)
    mx.eval(lm.parameters())
    before = dict(tree_flatten(lm.parameters()))
    with pytest.raises(ValueError, match="straddles"):
        set_duo_attention(lm, True, retrieval_heads=[[0, 1], [0, 2]])  # layer 0 contiguous
    assert all(type(l.self_attn) is Attention and not l.use_duo for l in lm.layers)
    after = dict(tree_flatten(lm.parameters()))
    assert all(mx.array_equal(after[k], v).item() for k, v in before.items())
    # The same heads on a contiguous layout need no reorder and still work.
    set_duo_attention(lm, True, retrieval_heads=[[0, 1], [6, 7]])
    assert not any(l.self_attn.is_reordered for l in lm.layers)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16], ids=str)
@pytest.mark.parametrize("B", [1, 3])
def test_low_precision_batched_chunked_prefill(dtype, B):
    heads = [[1, 3], [0, 2], [1]]
    oracle = make_lm(seed=9)
    lm = make_lm(seed=9)
    lm.set_dtype(dtype)
    oracle32 = make_lm(seed=9)
    set_duo_attention(lm, True, retrieval_heads=heads, sink_size=SINK, recent_size=RECENT)
    for l in lm.layers:
        assert l.self_attn.q_proj.weight.dtype == dtype
    ids = mx.random.randint(0, 100, (B, 37), key=mx.random.key(3))
    embeds = lm.model.embed_tokens(ids)
    want = reference_lm_logits(oracle32, ids, heads, SINK, RECENT)
    outs = {}
    for chunk in [None, 1, 4, 8, 13]:
        cache = make_prompt_cache(lm)
        h = chunked_prefill(lm, ids, cache, input_embeddings=embeds, chunk_size=chunk)
        assert h.dtype == dtype
        outs[chunk] = logits_of(lm, h).astype(mx.float32)
        # decode a few steps with batch
        for t in range(3):
            step = lm(ids[:, -1:], cache=cache).logits
            assert step.shape == (B, 1, 100)
        assert all(c.offset == 37 + 3 for c in cache)
    tol = 0.15
    for chunk, o in outs.items():
        assert close(o, outs[None], tol=tol), chunk
        assert close(o, want[:, -1], tol=tol), chunk
    set_duo_attention(lm, False)
    ref = make_lm(seed=9)
    ref.set_dtype(dtype)
    w, w0 = dict(tree_flatten(lm.parameters())), dict(tree_flatten(ref.parameters()))
    assert all(mx.array_equal(w[k], w0[k]).item() for k in w0)


def test_lora_wrapped_projection_is_rejected_atomically():
    """A LoRALinear keeps its weights under .linear: reordering must refuse
    rather than permute only some of the projections."""
    from mlx_vlm.trainer.peft.lora_layers import LoRALinear

    base, duo, cfg = make_pair(8, 4)
    duo.q_proj = LoRALinear.from_base(duo.q_proj, r=2)
    before = weights(duo)
    with pytest.raises(ValueError, match="LoRA"):
        duo.set_retrieval_heads([1, 3])  # needs a physical reorder
    assert not duo.is_reordered and duo.retrieval_heads == tuple(range(4))
    assert all(mx.array_equal(weights(duo)[k], v).item() for k, v in before.items())
    duo.set_retrieval_heads([0, 1])  # contiguous: no reorder needed, allowed
    assert not duo.is_reordered


def test_save_weights_while_reordered_is_silently_permuted(tmp_path):
    """Nothing guards save_weights / parameters() consumers while reordered.
    The saved model is still a valid full-attention model (head permutation is
    function-preserving), but KV head indices no longer match the originals, so
    applying the same retrieval-head list to the reloaded checkpoint is wrong."""
    heads = [[1, 3], [0, 2], [1]]
    lm = make_lm(seed=2)
    ids = mx.random.randint(0, 100, (1, 10))
    base_logits = lm(ids).logits
    want = reference_lm_logits(make_lm(seed=2), ids, heads, SINK, RECENT)
    set_duo_attention(lm, True, retrieval_heads=heads, sink_size=SINK, recent_size=RECENT)
    path = str(tmp_path / "w.safetensors")
    lm.save_weights(path)
    fresh = make_lm(seed=99)
    fresh.load_weights(path)
    assert close(fresh(ids).logits, base_logits)  # full attention: unchanged
    set_duo_attention(fresh, True, retrieval_heads=heads, sink_size=SINK, recent_size=RECENT)
    assert not close(fresh(ids).logits, want)  # but head indices now point at other heads


def test_load_weights_after_reorder_desyncs_layout():
    """Loading original-order weights into a model whose DuoAttention layers are
    already reordered (e.g. use_duo_attention=True in the config, heads set
    before load, or reloading weights while Duo is on) leaves _kv_order stale."""
    lm = make_lm(seed=2)
    original = list(tree_flatten(lm.parameters()))
    heads = [[1, 3], [0, 2], [1]]
    oracle = make_lm(seed=2)
    want = reference_lm_logits(oracle, mx.random.randint(0, 100, (1, 10), key=mx.random.key(0)), heads, SINK, RECENT)
    set_duo_attention(lm, True, retrieval_heads=heads, sink_size=SINK, recent_size=RECENT)
    lm.load_weights(original)  # original order, layout flag untouched
    got = lm(mx.random.randint(0, 100, (1, 10), key=mx.random.key(0))).logits
    assert not close(got, want)


@pytest.mark.parametrize("mode,group_size,bits", [("mxfp4", 32, 4), ("nvfp4", 16, 4), ("mxfp8", 32, 8)])
def test_fp_quant_modes_reorder(mode, group_size, bits):
    base, duo, cfg = make_pair(8, 4, head_dim=32)
    try:
        nn.quantize(base, group_size=group_size, bits=bits, mode=mode)
    except (ValueError, TypeError) as e:
        pytest.skip(f"{mode} unsupported: {e}")
    nn.quantize(duo, group_size=group_size, bits=bits, mode=mode)
    duo.update(base.parameters())
    mx.eval(base.parameters(), duo.parameters())
    before = weights(duo)
    x = mx.random.normal((1, 9, cfg.hidden_size))
    duo.set_retrieval_heads([1, 3])
    assert duo.is_reordered
    assert close(duo(x, mask="causal"), reference_attention(base, x, (1, 3), SINK, RECENT), tol=1e-3)
    duo.restore_head_order()
    after = weights(duo)
    assert all(mx.array_equal(after[k], v).item() for k, v in before.items())
