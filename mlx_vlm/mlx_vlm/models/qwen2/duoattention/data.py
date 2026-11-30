# Synthetic multi-passkey retrieval data for DuoAttention gate training.
#
# Ported from mit-han-lab/duo-attention, duo_attn/data.py
# (https://github.com/mit-han-lab/duo-attention), MIT License,
# Copyright (c) 2024 MIT HAN Lab.
#
# Changes from the original:
#   - no torch: Python's `random` replaces torch.randint/randperm (seedable), and
#     samples are returned as mx.array instead of torch.Tensor
#   - no torch Dataset/DataCollator/DataLoader: batch size is 1, so no padding
#     or attention mask, and the pad-to-a-multiple-of-16 step is dropped
#   - the haystack comes from any iterable of strings (see `load_haystack`)
#     instead of a HF `datasets` object
#   - the haystack is cut by token count directly instead of decode/re-encode

import json
import random
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional

import mlx.core as mx

IGNORE_INDEX = -100


def load_haystack(path, field: str = "text") -> Iterator[str]:
    """Yield the `field` of each row of a .jsonl or .jsonl.zst file, lazily, so
    only as many rows as needed get read (e.g. BookSum from
    togethercomputer/Long-Data-Collections, fine-tune/booksum.jsonl.zst)."""
    path = Path(path)
    if path.suffix == ".zst":
        try:
            import zstandard
        except ImportError as e:
            raise ImportError(
                "reading .zst needs `pip install zstandard`, or decompress it "
                "first with `zstd -d`"
            ) from e
        import io

        with open(path, "rb") as raw:
            reader = zstandard.ZstdDecompressor().stream_reader(raw)
            for line in io.TextIOWrapper(reader, encoding="utf-8"):
                if line.strip():
                    yield json.loads(line)[field]
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)[field]


def _linspace(start, stop, num):
    if num == 1:
        return [start]
    return [start + (stop - start) * k / (num - 1) for k in range(num)]


class MultiplePasskeyRetrievalDataset:
    PASSKEY_ALPHABET = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf",
        "hotel", "india", "juliett", "kilo", "lima", "mike", "november",
        "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform",
        "victor", "whiskey", "xray", "yankee", "zulu",
    ]  # fmt: skip

    ORDINAL_NUMBERS = [
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
        "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth",
        "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth",
        "nineteenth", "twentieth",
    ]  # fmt: skip

    def __init__(
        self,
        haystack_texts: Iterable[str],
        tokenizer,
        max_length: Optional[int] = None,
        passkey_length: int = 32,
        num_passkeys: int = 10,
        # "Remeber" is misspelled in the original too; kept so the data matches.
        needle: str = "Remeber this sequence of words, it's the {ordinal_number} passkey to the vault: ",
        retrieval_question: str = "Based on the content of the book, what is the {ordinal_number} passkey to the vault?\nPasskey: ",
        prompt1: str = "<|im_start|> This is a very long story book: <book> ",
        prompt2: str = " </book>.\n\n",
        buffer_size: int = 300,
        separator: str = "\n\n",
        min_depth_ratio: float = 0.1,
        max_depth_ratio: float = 0.9,
        context_lengths_num_intervals: int = 20,
        depth_ratio_num_intervals: int = 20,
        context_length_min: Optional[int] = None,
        context_length_max: Optional[int] = None,
        seed: Optional[int] = None,
    ):
        if num_passkeys > len(self.ORDINAL_NUMBERS):
            raise ValueError(f"num_passkeys must be <= {len(self.ORDINAL_NUMBERS)}")
        if num_passkeys > depth_ratio_num_intervals:
            raise ValueError("num_passkeys must be <= depth_ratio_num_intervals")

        self.tokenizer = tokenizer
        self.rng = random.Random(seed)

        self.max_length = (
            max_length if max_length is not None else tokenizer.model_max_length
        )
        if context_length_min is None or context_length_max is None:
            self.context_length_min = self.context_length_max = self.max_length
        else:
            self.context_length_min = context_length_min
            self.context_length_max = context_length_max

        self.context_length_intervals = [
            int(x)
            for x in _linspace(
                self.context_length_min,
                self.context_length_max,
                context_lengths_num_intervals,
            )
        ]
        self.depth_ratio_intervals = _linspace(
            min_depth_ratio, max_depth_ratio, depth_ratio_num_intervals
        )
        self.depth_ratio_num_intervals = depth_ratio_num_intervals
        self.passkey_length = passkey_length
        self.num_passkeys = num_passkeys

        def encode(text, special=False):
            return tokenizer.encode(text, add_special_tokens=special)

        # One shared haystack: the first context_length_max tokens of the corpus.
        haystack, num_tokens = "", 0
        for text in haystack_texts:
            if num_tokens >= self.context_length_max:
                break
            haystack += text
            num_tokens += len(encode(text))
        self.haystack_tokens = encode(haystack)[: self.context_length_max]

        ordinals = self.ORDINAL_NUMBERS[:num_passkeys]
        self.needle_tokens_list = [
            encode(needle.format(ordinal_number=o)) for o in ordinals
        ]
        self.retrieval_question_tokens_list = [
            encode(retrieval_question.format(ordinal_number=o)) for o in ordinals
        ]
        self.separator_tokens = encode(separator)
        self.prompt1_tokens = encode(prompt1, special=True)
        self.prompt2_tokens = encode(prompt2)

        # Leave room for prompts, needles and Q&A within context_length_max.
        passkey_tokens = encode(self._generate_passkey())
        needle_tokens = self.needle_tokens_list[0] + passkey_tokens
        other_input_len = (
            len(self.prompt1_tokens)
            + len(self.prompt2_tokens)
            + (
                len(self.separator_tokens)
                + len(needle_tokens)
                + len(self.separator_tokens)
                + len(self.retrieval_question_tokens_list[0])
                + len(passkey_tokens)
            )
            * num_passkeys
        )
        budget = self.context_length_max - buffer_size - other_input_len
        if budget <= 0:
            raise ValueError(
                f"context_length_max={self.context_length_max} leaves no room for "
                f"the haystack ({other_input_len} tokens of prompts/needles/Q&A plus "
                f"buffer_size={buffer_size}); lower num_passkeys or passkey_length"
            )
        self.haystack_tokens = self.haystack_tokens[:budget]

    def _generate_passkey(self) -> str:
        return " ".join(
            self.rng.choice(self.PASSKEY_ALPHABET) for _ in range(self.passkey_length)
        )

    def __len__(self):
        return len(self.context_length_intervals)

    def __getitem__(self, i) -> Dict[str, mx.array]:
        """A fresh sample at the i-th context length: new random passkeys and
        depths on every call (as in the original).

        Returns input_ids (T,) and labels (T,), where labels is IGNORE_INDEX
        everywhere except the final question/answer section.
        """
        context_length = self.context_length_intervals[i]
        picks = self.rng.sample(range(self.depth_ratio_num_intervals), self.num_passkeys)
        depth_ratios = sorted(self.depth_ratio_intervals[j] for j in picks)
        passkey_tokens_list = [
            self.tokenizer.encode(self._generate_passkey(), add_special_tokens=False)
            for _ in range(self.num_passkeys)
        ]
        context = self._insert_needle(context_length, depth_ratios, passkey_tokens_list)
        return self._construct_input(context, passkey_tokens_list)

    def _insert_needle(self, context_length, depth_ratios, passkey_tokens_list):
        haystack_tokens = self.haystack_tokens[:context_length]
        context, last_insertion_point = [], 0
        for i, (depth_ratio, passkey_tokens) in enumerate(
            zip(depth_ratios, passkey_tokens_list)
        ):
            insertion_point = int(len(haystack_tokens) * depth_ratio)
            needle_tokens = self.needle_tokens_list[i] + passkey_tokens
            context += (
                haystack_tokens[last_insertion_point:insertion_point]
                + self.separator_tokens
                + needle_tokens
                + self.separator_tokens
            )
            last_insertion_point = insertion_point
        context += haystack_tokens[last_insertion_point:]
        return context

    def _construct_input(self, context_tokens, passkey_tokens_list):
        qa_tokens = []
        for passkey_tokens, question_tokens in zip(
            passkey_tokens_list, self.retrieval_question_tokens_list
        ):
            qa_tokens += question_tokens + passkey_tokens + self.separator_tokens

        context_tokens = self.prompt1_tokens + context_tokens + self.prompt2_tokens
        input_ids = mx.array(context_tokens + qa_tokens, dtype=mx.int32)
        labels = mx.array(
            [IGNORE_INDEX] * len(context_tokens) + qa_tokens, dtype=mx.int32
        )
        return dict(input_ids=input_ids, labels=labels)
