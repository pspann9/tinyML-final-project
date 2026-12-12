import mlx.core as mx
import pytest

from mlx_vlm.models.qwen2.duoattention.head_selection import (
    gates_to_retrieval_heads,
    load_retrieval_heads,
    random_retrieval_heads,
    save_retrieval_heads,
    set_duo_attention,
)

GATES = mx.array([[0.9, 0.1], [0.2, 0.8], [0.05, 0.3]])  # 3 layers x 2 KV heads


def test_keeps_the_highest_gates_across_all_layers():
    # sparsity 0.5 -> 3 of 6 heads stay retrieval: 0.9, 0.8, 0.3
    assert gates_to_retrieval_heads(GATES, 0.5) == [[0], [1], [1]]


def test_sparsity_extremes():
    assert gates_to_retrieval_heads(GATES, 0.0) == [[0, 1], [0, 1], [0, 1]]
    assert gates_to_retrieval_heads(GATES, 1.0) == [[], [], []]


def test_ties_keep_the_earlier_head():
    assert gates_to_retrieval_heads(mx.ones((2, 2)), 0.5) == [[0, 1], []]


def test_bad_sparsity_is_rejected():
    with pytest.raises(ValueError):
        gates_to_retrieval_heads(GATES, 1.5)


def test_random_heads_have_the_same_count():
    heads = random_retrieval_heads(24, 2, 12, seed=0)
    assert len(heads) == 24 and sum(len(h) for h in heads) == 12
    assert heads == random_retrieval_heads(24, 2, 12, seed=0)


def tiny_lm():
    from mlx_vlm.models.llava_onevision.config import TextConfig
    from mlx_vlm.models.llava_onevision.language import LanguageModel

    return LanguageModel(
        TextConfig(hidden_size=112, num_hidden_layers=3, intermediate_size=256,
                   num_attention_heads=14, num_key_value_heads=2, vocab_size=100)
    )  # fmt: skip


def retrieval_heads_of(lm):
    return [list(l.self_attn.retrieval_heads) for l in lm.layers]


def test_json_round_trip_and_heads_load_into_the_model(tmp_path):
    heads = gates_to_retrieval_heads(GATES, 0.5)
    path = tmp_path / "heads.json"
    save_retrieval_heads(heads, path)
    assert load_retrieval_heads(path) == heads

    lm = tiny_lm()
    set_duo_attention(lm, True, retrieval_heads=load_retrieval_heads(path))
    assert retrieval_heads_of(lm) == heads


def test_sparsity_loads_trained_gates_from_a_file(tmp_path):
    path = tmp_path / "my_gates.npy"
    mx.save(str(path), GATES)
    lm = tiny_lm()
    set_duo_attention(lm, True, sparsity=0.5, gates_path=path)
    assert retrieval_heads_of(lm) == [[0], [1], [1]]
    set_duo_attention(lm, True, sparsity=0.0, gates_path=path)
    assert retrieval_heads_of(lm) == [[0, 1], [0, 1], [0, 1]]


def test_heads_and_sparsity_together_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        set_duo_attention(tiny_lm(), True, retrieval_heads=[[0]] * 3, sparsity=0.5)
