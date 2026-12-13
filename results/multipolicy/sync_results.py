"""Copy result files from a run tree into this repo, with absolute paths removed.

    python results/multipolicy/sync_results.py RUN_TREE [--dry-run]

Copies vnbench/niah/nextqa jsonl results, efficiency.jsonl, and the small files of
each trained run (gates, assignments, convergence, health trace). Every absolute
path is rewritten: paths under a results/ folder become repo-relative, model paths
become models/<name>, anything else keeps only its file name. Assignment sha
fields are left as they are, so results still group by the file they were run with.
Training config.json (which holds paths) is written as train_info.json without them.
Checkpoints, logs and check runs are not copied.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

REPO_RESULTS = Path(__file__).resolve().parents[1]
RESULT_DIRS = ("vnbench", "niah", "nextqa")
SKIP_PREFIXES = ("check_", "t1check", "t3check", "smoke_")
RUN_FILES = ("probs.json", "probs_step50.json", "convergence.json", "health_trace.jsonl", "gates_history.jsonl")
ABS = re.compile(r"^(/Users/|/home/|/private/|/tmp/|/var/|/Volumes/|~/|[A-Za-z]:\\)")
LEAK = re.compile(r"/Users/|/home/|/private/|/tmp/|/var/folders/|/Volumes/")
RECENT_S = 120  # files written this recently are taken to be still in progress


def clean_path(s):
    if not ABS.match(s):
        return s
    p = s.replace("\\", "/")
    if "/results/" in p:
        return "results/" + p.rsplit("/results/", 1)[1]
    if "/models/" in p:
        return "models/" + p.rstrip("/").rsplit("/", 1)[1]
    return p.rstrip("/").rsplit("/", 1)[-1]


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, str):
        return clean_path(o)
    return o


def check(text, name):
    if LEAK.search(text):
        sys.exit(f"absolute path left in {name}")


def write_jsonl(src, dst):
    lines = [line for line in src.read_text().splitlines() if line.strip()]
    out = "".join((line if clean(json.loads(line)) == json.loads(line) else json.dumps(clean(json.loads(line)))) + "\n"
                  for line in lines)
    check(out, dst)
    return out


def write_json(src, dst):
    raw = src.read_text()
    obj = json.loads(raw)
    out = raw if clean(obj) == obj else json.dumps(clean(obj), indent=2) + "\n"
    check(out, dst)
    return out


def plan(run_tree):
    rt = Path(run_tree) / "results"
    jobs = []
    for d in RESULT_DIRS:
        for f in sorted((rt / d).glob("*.jsonl")):
            if not f.name.startswith(SKIP_PREFIXES):
                jobs.append((f, REPO_RESULTS / d / f.name, write_jsonl))
    eff = rt / "multipolicy" / "efficiency.jsonl"
    if eff.exists():
        jobs.append((eff, REPO_RESULTS / "multipolicy" / eff.name, write_jsonl))
    for run in sorted(p for p in (rt / "multipolicy").iterdir() if p.is_dir() and (p / "probs.json").exists()):
        dst = REPO_RESULTS / "multipolicy" / run.name
        for f in [run / n for n in RUN_FILES] + sorted(run.glob("assign_*.json")):
            if f.exists():
                jobs.append((f, dst / f.name, write_jsonl if f.suffix == ".jsonl" else write_json))
        if (run / "config.json").exists():
            jobs.append((run / "config.json", dst / "train_info.json", train_info))
    return jobs


def train_info(src, dst):
    cfg = json.loads(src.read_text())
    keep = {k: v for k, v in cfg.items() if not (isinstance(v, str) and ABS.match(v))}
    out = json.dumps(keep, indent=2) + "\n"
    check(out, dst)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_tree")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    counts = {"new": 0, "changed": 0, "same": 0, "in progress": 0}
    for src, dst, fn in plan(a.run_tree):
        if time.time() - src.stat().st_mtime < RECENT_S:
            counts["in progress"] += 1
            print(f"skipped  {src.name} (written in the last {RECENT_S} s, still in progress?)")
            continue
        text = fn(src, dst)
        state = "new" if not dst.exists() else ("same" if dst.read_text() == text else "changed")
        counts[state] += 1
        if state != "same":
            print(f"{state:8s} {dst.relative_to(REPO_RESULTS.parent)}")
            if not a.dry_run:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(text)
    print(counts)


if __name__ == "__main__":
    main()
