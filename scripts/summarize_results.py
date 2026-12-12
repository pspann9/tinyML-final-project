"""Summarize NIAH and VNBench results into one Markdown table per model.

  mlx_vlm/.venv/bin/python scripts/summarize_results.py               # committed results
  mlx_vlm/.venv/bin/python scripts/summarize_results.py --prefix repro_  # scripts/reproduce.sh output

Writes results/<prefix>SUMMARY.md and prints it. A setting whose result file
is missing is shown as "-". "Retrieval heads" is the fraction of attention
heads that keep the full KV cache; the rest are streaming heads (64 sink +
256 recent tokens). Sparsity in the file names is 1 - retrieval heads.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from textqa.evaluate import accuracy as niah_accuracy  # noqa: E402
from videoqa.evaluate import accuracy as video_accuracy  # noqa: E402

R = ROOT / "results"
SPARSITIES = (0.25, 0.5, 0.75)

# setting name -> (NIAH file, VNBench file), names relative to results/niah and results/vnbench.
# {s} is the sparsity, {r} the retrieval-head percentage.
SETTINGS_7B = {
    "full attention": ("7b_full", "videog_v1_7b_full_f64"),
    "text gates": ("7b_textgates_s{s}", "7b_textgates_s{s}_f64"),
    "video gates": ("7b_videogates_s{s}", "videog_v1_7b_r{r}_f64"),
}
SETTINGS_05B = {
    "full attention": ("textg_v1_05b_full", "textg_v1_05b_full_f64"),
    "text gates": ("textg_v1_05b_r{r}", "textg_v1_05b_r{r}_f64"),
    "video gates": ("videog_v1_05b_r{r}", "vnbench_f32gates_s{s}_f64"),
}
REPRO = {  # names written by scripts/reproduce.sh, the same for both models
    "full attention": ("{m}_full", "{m}_full_f64"),
    "text gates": ("{m}_textgates_s{s}", "{m}_textgates_s{s}_f64"),
    "video gates": ("{m}_videogates_s{s}", "{m}_videogates_s{s}_f64"),
}


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else None


def cell(rows, score):
    if not rows:
        return "-", "-"
    kv = sum(r["kv_bytes"] for r in rows) / len(rows) / 2**20
    return f"{score(rows):.3f}", f"{kv:.0f}"


def table(title, settings, prefix, model):
    lines = [f"## {title}", "",
             "| Setting | Retrieval heads | NIAH acc | NIAH KV (MiB) | VNBench retrieval acc | VNBench KV (MiB) |",
             "|---|---|---|---|---|---|"]
    for name, (niah, video) in settings.items():
        levels = [None] if name == "full attention" else SPARSITIES
        for s in levels:
            fmt = dict(m=model) if s is None else dict(m=model, s=s, r=round((1 - s) * 100))
            n_rows = load(R / "niah" / f"{prefix}{niah.format(**fmt)}.jsonl")
            v_rows = load(R / "vnbench" / f"{prefix}{video.format(**fmt)}.jsonl")
            n_acc, n_kv = cell(n_rows, niah_accuracy)
            v_acc, v_kv = cell(v_rows, video_accuracy)
            heads = "100%" if s is None else f"{round((1 - s) * 100)}%"
            lines.append(f"| {name} | {heads} | {n_acc} | {n_kv} | {v_acc} | {v_kv} |")
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prefix", default="", help="result name prefix, e.g. repro_ for scripts/reproduce.sh")
    args = p.parse_args()

    out = ["# Results summary", "",
           "NIAH: RULER needle-in-a-haystack (3 tasks x 4K/8K/16K tokens), exact-match accuracy, "
           "KV cache averaged over prompts.",
           "VNBench: the 3 retrieval tasks at 64 frames, accuracy on try 0, KV cache averaged over questions.",
           "Text gates were trained on passkey retrieval in text, video gates on the VNBench train split.", ""]
    if args.prefix:
        for model, title in (("7b", "LLaVA-OneVision-7B (4-bit)"), ("05b", "LLaVA-OneVision-0.5B")):
            out += table(title, REPRO, args.prefix, model) + [""]
    else:
        out += table("LLaVA-OneVision-7B (4-bit)", SETTINGS_7B, "", "7b") + [""]
        out += table("LLaVA-OneVision-0.5B", SETTINGS_05B, "", "05b") + [""]
    text = "\n".join(out)
    (R / f"{args.prefix}SUMMARY.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
