"""Passkey data port. Fast tests use a character-level tokenizer; the slow
test checks the real Qwen tokenizer."""

import json

import mlx.core as mx
import pytest

from mlx_vlm.models.qwen2.duoattention.data import (
    IGNORE_INDEX,
    MultiplePasskeyRetrievalDataset,
    load_haystack,
)

HAYSTACK = ["The grass is green. The sky is blue. " * 200]


class CharTokenizer:
    """One token per character, so token counts are easy to reason about."""

    model_max_length = 4096

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def make_dataset(tokenizer=None, **kwargs):
    options = dict(
        passkey_length=4,
        num_passkeys=3,
        context_length_min=1500,
        context_length_max=3000,
        context_lengths_num_intervals=4,
        depth_ratio_num_intervals=10,
        buffer_size=50,
        seed=0,
    )
    options.update(kwargs)
    return MultiplePasskeyRetrievalDataset(HAYSTACK, tokenizer or CharTokenizer(), **options)


def label_text(sample, tokenizer):
    labels = sample["labels"]
    return tokenizer.decode([t for t in labels.tolist() if t != IGNORE_INDEX])


def test_labels_cover_only_the_final_qa_section():
    sample = make_dataset()[0]
    ids, labels = sample["input_ids"], sample["labels"]
    assert ids.shape == labels.shape and ids.dtype == mx.int32

    supervised = labels != IGNORE_INDEX
    n = supervised.sum().item()
    assert n > 0
    # All supervised tokens are at the end, and they equal the input there.
    assert mx.all(supervised[-n:]).item() and not mx.any(supervised[:-n]).item()
    assert mx.array_equal(ids[-n:], labels[-n:]).item()

    text = label_text(sample, CharTokenizer())
    assert text.count("passkey to the vault?\nPasskey: ") == 3


def test_every_passkey_answer_appears_in_the_context():
    tok = CharTokenizer()
    sample = make_dataset()[1]
    full = tok.decode(sample["input_ids"].tolist())
    context, qa = full[: -len(label_text(sample, tok))], label_text(sample, tok)
    for ordinal, chunk in zip(["first", "second", "third"], qa.split("Passkey: ")[1:]):
        passkey = chunk.split("\n\n")[0]
        assert f"it's the {ordinal} passkey to the vault: {passkey}" in context


def test_context_length_grows_with_index_and_stays_within_max():
    ds = make_dataset()
    lengths = [ds[i]["input_ids"].shape[0] for i in range(len(ds))]
    # The longest intervals can all hit the haystack cap, so only check the ends.
    assert lengths[0] < lengths[-1]
    assert max(lengths) <= ds.context_length_max


def test_seed_makes_samples_reproducible():
    a, b, c = make_dataset(seed=1), make_dataset(seed=1), make_dataset(seed=2)
    assert mx.array_equal(a[2]["input_ids"], b[2]["input_ids"]).item()
    assert not mx.array_equal(a[2]["input_ids"], c[2]["input_ids"]).item()


def test_too_small_context_is_rejected():
    with pytest.raises(ValueError):
        make_dataset(context_length_min=100, context_length_max=200)


def test_load_haystack_reads_jsonl(tmp_path):
    path = tmp_path / "hay.jsonl"
    path.write_text("\n".join(json.dumps({"text": t}) for t in ["a", "b", "c"]) + "\n")
    assert list(load_haystack(path)) == ["a", "b", "c"]


@pytest.mark.slow
def test_real_qwen_tokenizer(onevision):
    tokenizer = onevision[1].tokenizer
    ds = make_dataset(
        tokenizer, passkey_length=8, num_passkeys=3,
        context_length_min=800, context_length_max=1600,
    )  # fmt: skip
    sample = ds[0]
    text = label_text(sample, tokenizer)
    assert text.count("passkey to the vault?\nPasskey: ") == 3
    assert sample["input_ids"].shape[0] <= 1600
