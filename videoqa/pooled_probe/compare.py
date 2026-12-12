"""Compact markdown table over VNBench result files (accuracy overall and per
task, mean KV MiB, s/question), plus per-question flips against a reference.

  python -m videoqa.pooled_probe.compare --ref results/vnbench/7b_textgates_s0.75_f64.jsonl \
      results/vnbench/7b_textgates_s0.5_f64.jsonl results/vnbench/7b_textgates_s0.75_pool4_f64.jsonl ...
"""

import argparse
import json
from pathlib import Path

TASKS = ("ret_edit1", "ret_insert1", "ret_insert2")


def load(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def acc(rows):
    return sum(r["pred"] == r["gt"] for r in rows) / len(rows) if rows else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--ref", default=None, help="flips (wrong->right / right->wrong) vs this file")
    args = p.parse_args()
    ref = {(r["id"], r["try"]): r for r in load(args.ref)} if args.ref else None
    head = "| run | n | overall | " + " | ".join(TASKS) + " | KV MiB | s/q |" + (" fixed | broken |" if ref else "")
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    for f in [args.ref] * bool(args.ref) + args.files:
        rows = load(f)
        name = Path(f).stem.removesuffix("_f64")
        cells = [name, str(len(rows)), f"{acc(rows):.3f}"]
        cells += [f"{acc([r for r in rows if r['type'] == t]):.3f}" for t in TASKS]
        cells += [f"{sum(r['kv_bytes'] for r in rows) / len(rows) / 2**20:.1f}",
                  f"{sum(r['seconds'] for r in rows) / len(rows):.1f}"]  # fmt: skip
        if ref:
            pairs = [(ref[(r["id"], r["try"])], r) for r in rows if (r["id"], r["try"]) in ref]
            cells += [str(sum(a["pred"] != a["gt"] and b["pred"] == b["gt"] for a, b in pairs)),
                      str(sum(a["pred"] == a["gt"] and b["pred"] != b["gt"] for a, b in pairs))]  # fmt: skip
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
