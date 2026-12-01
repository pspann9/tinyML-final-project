"""Adversarial checks: videoqa.inference.answer() with chunk_size on a tiny
random model (encode / prompt building stubbed out)."""

import mlx.core as mx
import pytest

from .duo_reference import close
from .test_duo_reorder import make_lm, reference_lm_logits
from mlx_vlm.models.cache import cache_nbytes
from mlx_vlm.models.qwen2.duoattention.head_selection import set_duo_attention

SINK, RECENT = 3, 5
L = 300


class Tok:
    def encode(self, s, add_special_tokens=False):
        return [ord(s) - ord("A") + 10]


class Proc:
    tokenizer = Tok()


class Model:
    def __init__(self, lm):
        self.language_model = lm
        self.config = None


@pytest.fixture
def inference(monkeypatch):
    import videoqa.inference as inf

    ids = mx.random.randint(0, 100, (1, L), key=mx.random.key(8))
    monkeypatch.setattr(inf, "chat_prompt", lambda m, p, q: "")
    monkeypatch.setattr(inf, "encode", lambda m, p, f, prompt: (ids, m.language_model.model.embed_tokens(ids)))
    return inf, ids


ROW = dict(question="q", options=["a", "b", "c", "d"])


@pytest.mark.parametrize("duo", [False, True], ids=["full", "duo"])
def test_answer_independent_of_chunk_size(inference, duo):
    inf, ids = inference
    heads = [[1, 3], [], [0, 2]]
    lm = make_lm(seed=12)
    if duo:
        set_duo_attention(lm, True, retrieval_heads=heads, sink_size=SINK, recent_size=RECENT)
        want = reference_lm_logits(make_lm(seed=12), ids, heads, SINK, RECENT)[0, -1]
    else:
        want = lm(ids).logits[0, -1]
    letter_ids = mx.array([10, 11, 12, 13])
    want_opts = want[letter_ids]
    results = {}
    for chunk in [None, 1, 7, 64, 256, 299, 300, 1000]:
        letter, opts, kv, tokens = inf.answer(Model(lm), Proc(), None, ROW, chunk)
        assert tokens == L
        assert close(mx.array(opts), want_opts), chunk
        assert letter == "ABCD"[int(mx.argmax(want_opts))]
        results[chunk] = kv
    # kv bytes are allocated capacity: identical except where a chunk size
    # changes how the retrieval KVCache hit its 256-token growth steps.
    assert max(results.values()) - min(results.values()) < 256 * 3 * 4 * 8 * 4 * 2


def test_kv_bytes_include_step_padding(inference):
    """cache_nbytes counts allocated capacity, not tokens: report the spread."""
    inf, ids = inference
    lm = make_lm(seed=12)
    sizes = {}
    for chunk in [None, 7, 255, 299]:
        _, _, kv, _ = inf.answer(Model(lm), Proc(), None, ROW, chunk)
        sizes[chunk] = kv
    # 3 layers x 4 KV heads x head_dim 8 x 4 bytes x 2 (k, v) = 768 bytes/token
    per_token = 3 * 4 * 8 * 4 * 2
    tokens = {c: v / per_token for c, v in sizes.items()}
    # 301 tokens are cached, but the reported size is 512 (one-shot) / 508 (chunk 7).
    assert tokens[None] == 512 and tokens[7] == 508
