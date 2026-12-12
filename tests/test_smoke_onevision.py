"""Smoke test: DuoAttention on the real LLaVA-OneVision-0.5B checkpoint.

Checks the plumbing on real weights, not accuracy. Run only these with:
    pytest -m slow
"""

import mlx.core as mx
import pytest

from mlx_vlm import generate
from mlx_vlm.models.cache import DuoKVCache, KVCache, make_prompt_cache
from mlx_vlm.models.qwen2.duoattention.head_selection import set_duo_attention
from mlx_vlm.prompt_utils import apply_chat_template

pytestmark = pytest.mark.slow

PROMPT = "What is the capital of France? Answer in one word."


def run_generate(onevision, prompt=PROMPT, max_tokens=20):
    model, processor = onevision
    formatted = apply_chat_template(processor, model.config, prompt, num_images=0)
    return generate(model, processor, formatted, max_tokens=max_tokens, temperature=0.0)


def token_ids(onevision, text):
    tokenizer = onevision[1].tokenizer
    return mx.array(tokenizer.encode(text))[None]


def test_baseline_generates(onevision, lm):
    assert all(type(c) is KVCache for c in make_prompt_cache(lm))
    result = run_generate(onevision)
    print("baseline:", repr(result.text))
    assert result.text.strip()


def test_all_retrieval_heads_match_baseline(onevision, lm):
    """With every head as a retrieval head, DuoAttention is normal attention."""
    ids = token_ids(onevision, PROMPT)
    baseline_logits = lm(ids, cache=make_prompt_cache(lm)).logits
    baseline_text = run_generate(onevision).text

    n_kv = lm.layers[0].self_attn.n_kv_heads
    set_duo_attention(lm, True, retrieval_heads=[list(range(n_kv))] * len(lm.layers))
    assert all(isinstance(c, DuoKVCache) for c in make_prompt_cache(lm))

    duo_logits = lm(ids, cache=make_prompt_cache(lm)).logits
    assert mx.allclose(baseline_logits, duo_logits, atol=1e-3, rtol=1e-3).item()
    assert run_generate(onevision).text == baseline_text


def test_streaming_heads_shrink_cache_and_still_generate(onevision, lm):
    """Half the KV heads streaming: smaller cache once decoding starts after a
    long prompt, and generate() still runs end to end with DuoKVCache."""
    long_text = "The quick brown fox jumps over the lazy dog. " * 60  # ~600 tokens
    ids = token_ids(onevision, long_text)

    def cache_bytes_after_prefill():
        caches = make_prompt_cache(lm)
        logits = lm(ids, cache=caches).logits
        # One decode step: the streaming cache only trims itself to sink +
        # recent on the update *after* a prefill chunk.
        next_token = mx.argmax(logits[:, -1:], axis=-1)
        mx.eval(lm(next_token, cache=caches).logits)
        return sum(c.nbytes for c in caches)

    baseline_bytes = cache_bytes_after_prefill()

    # 1 of 2 KV heads streaming in every layer, with an 80-token window.
    set_duo_attention(
        lm, True, retrieval_heads=[[0]] * len(lm.layers), sink_size=16, recent_size=64
    )
    duo_bytes = cache_bytes_after_prefill()
    print(f"prompt tokens: {ids.shape[1]}  cache bytes: {baseline_bytes} -> {duo_bytes}")
    assert duo_bytes < 0.75 * baseline_bytes

    result = run_generate(onevision)
    print("duo:", repr(result.text))
    assert result.text.strip()
