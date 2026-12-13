"""NIAH prompt generation (textqa/niah.py), with a whitespace "tokenizer"."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from textqa.evaluate import report
from textqa.niah import ADJECTIVES, NEEDLE, NOISE, NOUNS, TASKS, make_sample, make_samples, ruler_score, score


def count_words(text):
    return len(text.split())


@pytest.mark.parametrize("task", list(TASKS))
def test_needle_appears_once_and_prompt_fits(task):
    s = make_sample(task, 2000, 0.5, "seed", count_words)
    kind = TASKS[task]["value"]
    assert s["prompt"].count(f"is: {s['answer']}.") == 1
    assert s["tokens"] == count_words(s["prompt"]) <= 2000
    assert s["tokens"] > 2000 - 60  # filled up to within one haystack unit
    assert s["prompt"].endswith(f"mentioned in the provided text are")
    assert f"special magic {kind}" in s["prompt"]


@pytest.mark.parametrize("depth", [0.0, 1.0])
def test_depth_puts_needle_at_start_or_end(depth):
    s = make_sample("niah_single_1", 1000, depth, "seed", count_words)
    context = s["prompt"].split("afterwards.\n", 1)[1].split("\nWhat are all", 1)[0]
    needle_at = context.index(" is: ")
    if depth == 0.0:
        assert context.startswith("One of the special magic")
    else:
        assert needle_at > len(context) - 80 and context.endswith(f"{s['answer']}.")


def test_distractor_keys_are_distinct_from_the_query():
    s = make_sample("niah_multikey_2", 3000, 0.3, "seed", count_words)
    query = s["prompt"].rsplit("numbers for ", 1)[1].split(" mentioned")[0]
    keys = [line.split(" for ", 1)[1].split(" is:")[0] for line in s["prompt"].splitlines() if line.startswith("One of")]
    assert len(keys) == len(set(keys)) > 50
    assert keys.count(query) == 1  # only the real needle


def test_word_list_covers_long_prompts():
    # multikey needs length // 10 + 1 distinct keys; 32K tokens is the most we'd run
    assert len(ADJECTIVES) * len(NOUNS) >= 32768 // 10 + 1
    assert len(set(ADJECTIVES)) == len(ADJECTIVES) and len(set(NOUNS)) == len(NOUNS)


def test_same_seed_same_prompt_and_depths_span_0_to_1():
    a = make_samples(["niah_single_1"], [800], 5, count_words)
    b = make_samples(["niah_single_1"], [800], 5, count_words)
    assert [s["prompt"] for s in a] == [s["prompt"] for s in b]
    assert [s["depth"] for s in a] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert len({s["answer"] for s in a}) == 5


@pytest.mark.parametrize("task", list(TASKS))
def test_same_prompt_in_every_process(task):
    """Prompts must not depend on Python's per-process string hashing (set order)."""
    code = ("from textqa.niah import make_sample; "
            f"print(make_sample({task!r}, 1500, 0.5, 'seed', lambda t: len(t.split()))['prompt'])")
    root = Path(__file__).resolve().parents[1]
    prompts = {subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True,
                              env={**os.environ, "PYTHONHASHSEED": str(h)}).stdout for h in (1, 2, 3)}
    assert len(prompts) == 1


def test_noise_haystack_is_only_noise_and_the_needle():
    s = make_sample("niah_single_1", 1000, 0.5, "seed", count_words)
    context = s["prompt"].split("afterwards.\n", 1)[1].split("\nWhat are all", 1)[0]
    rest = context.replace(NEEDLE.format(kind="numbers", key=context.split(" for ")[1].split(" is:")[0], value=s["answer"]), "")
    assert set(rest.replace(NOISE, "").split()) == set()


def test_score_takes_the_first_value_only():
    assert score(" 1234567.", "1234567", "numbers") == 1.0
    assert score("7654321, 1234567", "1234567", "numbers") == 0.0  # right answer listed second
    assert score("12345678", "1234567", "numbers") == 0.0  # not a prefix match
    assert score("no numbers here", "1234567", "numbers") == 0.0
    u = "1162ded8-163c-4310-9134-e1e6fca50071"
    assert score(f": {u.upper()}, d67fe005-140a-4ddf-9000-000000000000", u, "uuids") == 1.0
    assert ruler_score("7654321, 1234567", "1234567") == 1.0  # RULER's looser metric


def test_report_runs():
    rows = [{"task": "niah_single_1", "length": 4096, "depth": d, "score": d < 0.5, "kv_bytes": 2**20, "seconds": 1.0}
            for d in (0.0, 0.5, 1.0)]  # fmt: skip
    text = report(rows)
    assert "niah_single_1" in text and "0.333" in text
