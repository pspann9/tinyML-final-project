"""Score result files from videoqa.inference (VNBench or NExT-QA).

  mlx_vlm/.venv/bin/python -m videoqa.evaluate results/vnbench/*.jsonl results/nextqa/*.jsonl

Prints, per file: accuracy per question type, the official VNBench 4-try
accuracy (a question counts only if all 4 tries are right; only shown when
all 4 tries were run), VNBench retrieval accuracy by needle depth, and the
mean KV cache size and time per question.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

DEPTH_BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.01)


def load_results(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def accuracy(rows):
    return sum(r["pred"] == r["gt"] for r in rows) / len(rows) if rows else float("nan")


def four_try_accuracy(rows):
    """Fraction of questions with all 4 tries right, over questions with 4 tries."""
    tries = defaultdict(list)
    for r in rows:
        tries[r["id"]].append(r["pred"] == r["gt"])
    full = [ok for ok in tries.values() if len(ok) == 4]
    return (sum(all(ok) for ok in full) / len(full), len(full)) if full else (None, 0)


def by_depth(rows):
    out = []
    for lo, hi in zip(DEPTH_BINS, DEPTH_BINS[1:]):
        b = [r for r in rows if lo <= r["depth"] < hi]
        out.append((f"{lo:.1f}-{min(hi, 1.0):.1f}", accuracy(b), len(b)))
    return out


def report(rows):
    lines = []
    tasks = sorted({r["type"] for r in rows})
    for task in tasks + ["all"]:
        t = rows if task == "all" else [r for r in rows if r["type"] == task]
        acc4, n4 = four_try_accuracy(t)
        four = f"  4-try {acc4:.3f} (n={n4})" if acc4 is not None else ""
        lines.append(f"  {task:<12} acc {accuracy(t):.3f} (n={len(t)}){four}")
    retrieval = [r for r in rows if r["type"].startswith("ret")]
    if retrieval:
        lines.append("  retrieval by needle depth:")
        lines += [f"    {name}  acc {acc:.3f} (n={n})" for name, acc, n in by_depth(retrieval)]
    kv = [r["kv_bytes"] for r in rows]
    lines.append(f"  mean KV cache {sum(kv) / len(kv) / 2**20:.1f} MiB, "
                 f"mean {sum(r['seconds'] for r in rows) / len(rows):.2f} s/question")  # fmt: skip
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="result .jsonl files")
    for path in p.parse_args().files:
        print(Path(path).name)
        print(report(load_results(path)))


if __name__ == "__main__":
    main()
