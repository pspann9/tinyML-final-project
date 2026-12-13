"""Score result files from textqa.inference.

  mlx_vlm/.venv/bin/python -m textqa.evaluate results/niah/*.jsonl

Prints, per file: accuracy per task and prompt length, accuracy by needle
depth for each length (the NIAH length x depth grid), and the mean KV cache
size and time per prompt for each length.
"""

import argparse
import json
from pathlib import Path

DEPTH_BINS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.01)


def load_results(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def accuracy(rows):
    return sum(r["score"] for r in rows) / len(rows) if rows else float("nan")


def report(rows):
    lengths = sorted({r["length"] for r in rows})
    tasks = sorted({r["task"] for r in rows})
    head = "".join(f"{length:>9}" for length in lengths)
    lines = [f"  {'accuracy':<18}{head}      all"]
    for task in tasks + ["all"]:
        t = rows if task == "all" else [r for r in rows if r["task"] == task]
        cells = "".join(f"{accuracy([r for r in t if r['length'] == n]):9.3f}" for n in lengths)
        lines.append(f"  {task:<18}{cells}  {accuracy(t):7.3f} (n={len(t)})")
    ruler = sum(r.get("ruler_score", r["score"]) for r in rows) / len(rows)
    lines.append(f"  (RULER's looser score, value anywhere in the output: {ruler:.3f})")
    lines.append(f"  {'depth':<18}{head}")
    for lo, hi in zip(DEPTH_BINS, DEPTH_BINS[1:]):
        b = [r for r in rows if lo <= r["depth"] < hi]
        cells = "".join(f"{accuracy([r for r in b if r['length'] == n]):9.3f}" for n in lengths)
        lines.append(f"  {f'{lo:.1f}-{min(hi, 1.0):.1f}':<18}{cells}")
    for n in lengths:
        b = [r for r in rows if r["length"] == n]
        lines.append(f"  {n} tokens: mean KV cache {sum(r['kv_bytes'] for r in b) / len(b) / 2**20:.1f} MiB, "
                     f"mean {sum(r['seconds'] for r in b) / len(b):.2f} s/prompt")  # fmt: skip
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="result .jsonl files")
    for path in p.parse_args().files:
        print(Path(path).name)
        print(report(load_results(path)))


if __name__ == "__main__":
    main()
