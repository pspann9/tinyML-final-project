"""Summarize NIAH and VNBench results into one Markdown table per model.

  mlx_vlm/.venv/bin/python scripts/summarize_results.py               # committed results
  mlx_vlm/.venv/bin/python scripts/summarize_results.py --prefix repro_  # scripts/reproduce.sh output

Writes results/<prefix>SUMMARY.md and prints it. With --figure it also draws
results/<prefix>summary_<model>.png (accuracy against KV cache; the README
figure is summary_7b.png). With --prefix, SUMMARY.md also compares every rerun
prompt with the same prompt in the committed results. A setting whose result
file is missing is shown as "-". "Retrieval heads" is the fraction of attention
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
    "video gates": ("7b_videogates_run2_s{s}", "videog_v1_7b_r{r}_f64"),
}
SETTINGS_05B = {
    "full attention": ("textg_v1_05b_full", "textg_v1_05b_full_f64"),
    "text gates": ("textg_v1_05b_r{r}", "textg_v1_05b_r{r}_f64"),
    "video gates": ("videog_v1_05b_r{r}", "vnbench_f32gates_s{s}_f64"),
}
COMMITTED = {"7b": SETTINGS_7B, "05b": SETTINGS_05B}
TITLES = {"7b": "LLaVA-OneVision-7B (4-bit)", "05b": "LLaVA-OneVision-0.5B"}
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


def collect(settings, prefix, model):
    """[(setting, retrieval fraction, NIAH rows, VNBench rows)] for one model."""
    out = []
    for name, (niah, video) in settings.items():
        for s in [None] if name == "full attention" else SPARSITIES:
            fmt = dict(m=model) if s is None else dict(m=model, s=s, r=round((1 - s) * 100))
            out.append((name, 1.0 if s is None else 1 - s,
                        load(R / "niah" / f"{prefix}{niah.format(**fmt)}.jsonl"),
                        load(R / "vnbench" / f"{prefix}{video.format(**fmt)}.jsonl")))
    return out


def figure(settings, prefix, model, path):
    """Accuracy against KV cache, one panel per benchmark, one line per gate set."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = collect(settings, prefix, model)
    if not any(r[2] or r[3] for r in rows):
        return
    full = next(r for r in rows if r[0] == "full attention")
    colors = {"text gates": "#257de0", "video gates": "#f47230"}
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, i, title, score in ((axes[0], 2, "NIAH (text)", niah_accuracy),
                                (axes[1], 3, "VNBench retrieval (video)", video_accuracy)):
        if not full[i]:
            continue
        full_kv = sum(r["kv_bytes"] for r in full[i]) / len(full[i])
        ax.axhline(score(full[i]), color=ink, lw=1, ls="--")
        ax.text(0.02, score(full[i]) + 0.012, f"full attention {score(full[i]):.2f}", color=ink2, fontsize=9)
        for name, color in colors.items():
            pts = sorted((sum(r["kv_bytes"] for r in rs) / len(rs) / full_kv, score(rs))
                         for n, _, *both in rows if n == name for rs in [both[i - 2]] if rs)
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=name)
            ax.annotate(name, (xs[0], ys[0]), xytext=(-10, 0), textcoords="offset points", ha="right", va="center", color=ink2, fontsize=9)
        ax.set_title(title, color=ink, fontsize=11, loc="left")
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("KV cache, fraction of full attention", color=ink2)
        ax.grid(axis="y", color=grid, lw=1)
        ax.tick_params(colors=ink2, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
    axes[0].set_ylabel("accuracy", color=ink2)
    axes[0].set_ylim(0, 1.05)
    axes[1].legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle(f"{TITLES[model]}: DuoAttention gates trained on text vs video",
                 color=ink, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def heads(frac):
    return f"{round(frac * 100)}%"


def table(title, settings, prefix, model):
    lines = [f"## {title}", "",
             "| Setting | Retrieval heads | NIAH acc | NIAH KV (MiB) | VNBench retrieval acc | VNBench KV (MiB) |",
             "|---|---|---|---|---|---|"]
    for name, frac, n_rows, v_rows in collect(settings, prefix, model):
        n_acc, n_kv = cell(n_rows, niah_accuracy)
        v_acc, v_kv = cell(v_rows, video_accuracy)
        lines.append(f"| {name} | {heads(frac)} | {n_acc} | {n_kv} | {v_acc} | {v_kv} |")
    return lines


def agreement(new, old, key, score):
    """Same prompts in a rerun and the committed run: 'same answer / n, acc new vs old'."""
    if not new or not old:
        return "-"
    old = {key(r): r for r in old}
    pairs = [(r, old[key(r)]) for r in new if key(r) in old]
    if not pairs:
        return "no shared prompts"
    same_prompt = [(a, b) for a, b in pairs if a["tokens"] == b["tokens"] and a["gt"] == b["gt"]]
    same = sum(a["pred"] == b["pred"] for a, b in same_prompt)
    return (f"{len(same_prompt)}/{len(pairs)} same prompt, {same}/{len(same_prompt)} of those same answer; "
            f"acc {score([a for a, _ in pairs]):.3f} vs {score([b for _, b in pairs]):.3f}")


def compare(prefix, model):
    """Rerun (prefix) against committed results, prompt by prompt."""
    lines = [f"## {TITLES[model]}: rerun vs committed results", "",
             "Only prompts in both runs count. A prompt is the same if its token count and answer "
             "match. Committed NIAH runs made before the UUID-order fix have different prompts for "
             "the UUID task (niah_multikey_3), so a third of NIAH prompts differ from them.", "",
             "| Setting | Retrieval heads | NIAH | VNBench |", "|---|---|---|---|"]
    new_rows = collect(REPRO, prefix, model)
    old_rows = collect(COMMITTED[model], "", model)
    for (name, frac, n_new, v_new), (_, _, n_old, v_old) in zip(new_rows, old_rows):
        if not n_new and not v_new:
            continue
        n = agreement(n_new, n_old, lambda r: (r["id"], r["depth"]), niah_accuracy)
        v = agreement(v_new, v_old, lambda r: (r["id"], r["try"]), video_accuracy)
        lines.append(f"| {name} | {heads(frac)} | {n} | {v} |")
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prefix", default="", help="result name prefix, e.g. repro_ for scripts/reproduce.sh")
    p.add_argument("--figure", action="store_true", help="also draw results/<prefix>summary_<model>.png (needs matplotlib)")
    p.add_argument("--model", choices=["7b", "05b"], default="7b", help="model for --figure")
    args = p.parse_args()

    out = ["# Results summary", "",
           "NIAH: RULER needle-in-a-haystack (3 tasks x 4K/8K/16K tokens), exact-match accuracy, "
           "KV cache averaged over prompts.",
           "VNBench: the 3 retrieval tasks at 64 frames, accuracy on try 0, KV cache averaged over questions.",
           "Text gates were trained on passkey retrieval in text, video gates on the VNBench train split.", ""]
    for model in ("7b", "05b"):
        if args.prefix:
            if any(r[2] or r[3] for r in collect(REPRO, args.prefix, model)):
                out += table(TITLES[model], REPRO, args.prefix, model) + [""]
                out += compare(args.prefix, model) + [""]
        else:
            out += table(TITLES[model], COMMITTED[model], "", model) + [""]
    text = "\n".join(out)
    (R / f"{args.prefix}SUMMARY.md").write_text(text)
    print(text)
    if args.figure:
        settings = REPRO if args.prefix else COMMITTED[args.model]
        figure(settings, args.prefix, args.model, R / f"{args.prefix}summary_{args.model}.png")


if __name__ == "__main__":
    main()
