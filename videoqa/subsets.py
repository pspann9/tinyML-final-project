"""Nested, seeded VNBench question subsets (pure Python, no MLX).

Within each task the questions get a fixed order: the 20 ids of the original
`--subset 60` draw (random.Random(seed).sample(ids, 20), unchanged) first,
then the remaining ids shuffled with random.Random(seed + 1). `--subset N`
takes the first n_t ids of every task, with N split as evenly as possible over
the tasks (remainder to the alphabetically first tasks): 60 -> 20/20/20,
100 -> 34/33/33, 150 -> 50/50/50 (all retrieval questions). So
subset(60) < subset(100) < subset(150), and an extension run
(`--subset 100 --exclude-subset 60`) answers exactly the 40 new ids.
"""

import random

BASE_PER_TASK = 20  # the original --subset 60 draw


def task_order(ids, seed=0):
    ids = sorted(set(ids))
    first = random.Random(seed).sample(ids, min(BASE_PER_TASK, len(ids)))
    rest = sorted(set(ids) - set(first))
    random.Random(seed + 1).shuffle(rest)
    return first + rest


def per_task_counts(n, tasks):
    tasks = sorted(tasks)
    k, r = divmod(n, len(tasks))
    return {t: k + (i < r) for i, t in enumerate(tasks)}


def nested_subset_ids(rows, n, seed=0):
    """ids of the nested subset of size n; rows: dicts with 'id' and 'type'."""
    by_task = {}
    for r in rows:
        by_task.setdefault(r["type"], set()).add(r["id"])
    counts = per_task_counts(n, by_task)
    keep = set()
    for t, ids in by_task.items():
        if counts[t] > len(ids):
            raise ValueError(f"--subset {n}: task {t} has only {len(ids)} questions")
        keep |= set(task_order(ids, seed)[: counts[t]])
    return keep
