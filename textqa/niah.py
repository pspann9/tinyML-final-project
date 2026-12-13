"""Needle-in-a-haystack (NIAH) text retrieval, ported from RULER.

Paper: https://arxiv.org/abs/2404.06654
Code:  https://github.com/NVIDIA/RULER (scripts/data/synthetic/niah.py and
       the niah entries in scripts/synthetic.yaml)

Three RULER tasks, chosen because none of them uses the Paul Graham essay
haystack (the text gates were trained on passkeys hidden in those essays):

  niah_single_1    noise haystack, word key -> 7-digit number
  niah_multikey_2  haystack made of other needles (distractors), word -> number
  niah_multikey_3  haystack made of other needles, UUID -> UUID

Templates, needle wording and haystacks follow RULER. Differences: keys are
adjective-noun pairs from the word lists below instead of the wonderwords
package; needle depths are evenly spaced (to fill a length x depth grid)
instead of random; and the main score is stricter (see `score`), with
RULER's own score kept as `ruler_score`. Every sample is generated from a seed, so
nothing needs downloading.
"""

import random
import re
import uuid

import numpy as np

NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
TEMPLATE = (
    "Some special magic {kind} are hidden within the following text. Make sure to "
    "memorize it. I will quiz you about the {kind} afterwards.\n{context}\n"
    "What are all the special magic {kind} for {query} mentioned in the provided text?"
)
ANSWER_PREFIX = " The special magic {kind} for {query} mentioned in the provided text are"
NEEDLE = "One of the special magic {kind} for {key} is: {value}."

TASKS = {
    "niah_single_1": {"haystack": "noise", "key": "words", "value": "numbers"},
    "niah_multikey_2": {"haystack": "needle", "key": "words", "value": "numbers"},
    "niah_multikey_3": {"haystack": "needle", "key": "uuids", "value": "uuids"},
}
MAX_NEW_TOKENS = {"numbers": 32, "uuids": 64}  # enough for the answer sentence

ADJECTIVES = """
abundant agreeable ancient angry bitter brave breezy bright broad calm careful
cheerful chilly clever cloudy clumsy curious damp delightful eager elegant
empty fancy fierce fluffy fragile gentle gigantic glossy graceful grumpy
handsome hollow humble icy jolly kind lazy lively lonely loud lucky mellow
mighty misty modern narrow nervous noisy odd orange polite proud quiet rapid
rough round rusty shiny silent silly sleepy smooth spicy steady sticky stormy
sweet swift tame tender tidy tiny wicked windy wise witty young zealous
""".split()
NOUNS = """
anchor apple arrow badger balloon basket beacon bicycle blanket bottle bridge
bucket butter cabin candle canyon carpet castle cello cherry cloud comet copper
cottage crayon desert dolphin dragon drum eagle engine falcon feather fiddle
forest fountain garden giraffe glacier hammer harbor helmet island jacket
kettle lantern lemon lighthouse marble meadow mirror monkey mountain needle
ocean orchard otter panther pebble pencil piano pigeon pillow planet pocket
pumpkin rabbit river rocket saddle salmon scarf shovel spider spoon tiger
tomato tractor trumpet tunnel turtle violin wagon walnut whistle window wizard
""".split()


def word_keys():
    return [f"{a}-{n}" for a in ADJECTIVES for n in NOUNS]


def make_uuid(rng):
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


def make_values(kind, rng, count):
    if kind == "numbers":
        return [str(rng.randint(10**6, 10**7 - 1)) for _ in range(count)]
    return [make_uuid(rng) for _ in range(count)]


def make_keys(kind, rng, count):
    """`count` distinct keys."""
    if kind == "words":
        return rng.sample(word_keys(), count)
    keys = {}  # a dict, not a set: its order is the draw order, the same in every process
    while len(keys) < count:
        keys[make_uuid(rng)] = None
    return list(keys)


def make_sample(task, length, depth, seed, count_tokens, wrap=lambda question: question):
    """One NIAH prompt of at most `length` tokens.

    count_tokens(text) -> int counts tokens of the full prompt; wrap(question)
    returns the chat-formatted prompt (the answer prefix is added after it).
    The haystack is grown as far as it fits, with the needle inserted at
    `depth` (0 = start of the context, 1 = end)."""
    spec = TASKS[task]
    kind = spec["value"]
    rng = random.Random(seed)

    # The longest haystack ever needed: every unit (sentence or needle line)
    # is at least 10 tokens, so length // 10 units always overflows.
    max_units = length // 10
    if spec["haystack"] == "noise":
        key = make_keys(spec["key"], rng, 1)[0]
        units = [NOISE] * max_units
        joiner = " "
    else:  # distractor needles with other keys
        key, *others = make_keys(spec["key"], rng, max_units + 1)
        values = make_values(kind, rng, max_units)
        units = [NEEDLE.format(kind=kind, key=k, value=v) for k, v in zip(others, values)]
        joiner = "\n"
    value = make_values(kind, rng, 1)[0]
    needle = NEEDLE.format(kind=kind, key=key, value=value)

    def build(n):
        haystack = units[:n]
        haystack.insert(round(depth * n), needle)
        question = TEMPLATE.format(kind=kind, context=joiner.join(haystack), query=key)
        return wrap(question) + ANSWER_PREFIX.format(kind=kind, query=key)

    lo, hi = 0, max_units  # largest n whose prompt fits
    if count_tokens(build(hi)) <= length:
        raise ValueError(f"{task}: {max_units} units still fit in {length} tokens")
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(build(mid)) <= length:
            lo = mid
        else:
            hi = mid - 1
    prompt = build(lo)
    return {
        "id": f"{task}_{length}_{seed}",
        "task": task,
        "length": length,
        "depth": float(depth),
        "prompt": prompt,
        "tokens": count_tokens(prompt),
        "answer": value,
        "kind": kind,
        "max_new_tokens": MAX_NEW_TOKENS[kind],
    }


def make_samples(tasks, lengths, per_cell, count_tokens, wrap=lambda q: q):
    """per_cell samples for each (task, length), needle depths evenly spaced
    from 0 to 1. Same seeds every run, so every config sees the same prompts."""
    samples = []
    for task in tasks:
        for length in lengths:
            for i, depth in enumerate(np.linspace(0.0, 1.0, per_cell)):
                seed = f"{task}-{length}-{i}"
                samples.append(make_sample(task, length, depth, seed, count_tokens, wrap))
    return samples


VALUE_PATTERN = {
    "numbers": r"\d+",
    "uuids": r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
}


def score(prediction, answer, kind):
    """1 if the first value the model generates is the needle's value.

    Stricter than RULER, which counts the answer anywhere in the output: a
    small model often lists several candidates ("8317002, 2387017, ..."), and
    then RULER's score depends on how many tokens it may generate."""
    first = re.search(VALUE_PATTERN[kind], prediction)
    return float(first is not None and first.group(0).lower() == answer.lower())


def ruler_score(prediction, answer):
    """RULER's string_match_all for one needle: is the value anywhere in the output?"""
    return float(answer.lower() in prediction.lower())
