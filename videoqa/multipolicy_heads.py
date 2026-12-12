"""Head-specialization analysis for a multi-policy assignment.

Joins the 7B full-attention attention profile (videoqa.pooled_probe.profile_attention:
per question, layer and query head, the question tokens' attention mass on
video tokens outside sink + recent-256, and on the needle frames) with the
learned per-head type of an assignment (videoqa.assign_multipolicy), and with
each head's margin p(C) - p(S) from the type gate.

Writes to --out (default results/multipolicy/head_analysis/):
  heads.csv          one row per KV head: layer, head, type, p_R, p_S, p_C,
                     margin, visual mass, needle mass
  type_by_layer.png  learned type counts per layer + the margin per head
  mass_by_type.png   out-of-window visual mass and needle mass per learned type
  summary.md         table per type, and the tests of the hypothesis
                     (S early / C late; C more out-of-window visual mass than S)

Needs numpy + matplotlib only (no mlx), e.g. with the system python3:
  python3 videoqa/multipolicy_heads.py results/multipolicy/profile_7b.jsonl \
    results/multipolicy/exp1_3types/assign_B0.25.json
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

COLORS = {"R": "#257de0", "S": "#f47230", "C": "#00b894", "D": "#a0522d"}  # categorical slots 1-3 (+ D)
LABELS = {"R": "R (full)", "S": "S (sink+recent)", "C": "C (+ per-frame summaries)", "D": "D (+ k_f exact tokens per frame)"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load_profile(path):
    """{(layer, kv_head): (mean visual, mean needle)} averaged over questions
    and the query heads of each KV head."""
    vis, ned = defaultdict(list), defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        key = (r["layer"], r["kv_head"])
        vis[key].append(r["visual"])
        if r.get("needle") is not None:
            ned[key].append(r["needle"])
    n_q = len({json.loads(l)["id"] for l in open(path)})
    return {k: (float(np.mean(vis[k])), float(np.mean(ned[k])) if ned[k] else float("nan")) for k in vis}, n_q


def mann_whitney(a, b):
    """U statistic and a normal-approximation two-sided p (no ties correction)."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan")
    allv = np.concatenate([a, b])
    ranks = allv.argsort().argsort() + 1.0
    u = ranks[: len(a)].sum() - len(a) * (len(a) + 1) / 2
    mu, sd = len(a) * len(b) / 2, np.sqrt(len(a) * len(b) * (len(a) + len(b) + 1) / 12)
    from math import erfc, sqrt

    z = (u - mu) / sd if sd else 0.0
    return float(u), float(erfc(abs(z) / sqrt(2)))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("profile")
    p.add_argument("assignment")
    p.add_argument("--out", default="results/multipolicy/head_analysis")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    prof, n_q = load_profile(a.profile)
    asg = json.loads(Path(a.assignment).read_text())
    types = asg["types"]
    p_type = np.array(asg["p_type"])  # (L, Hkv, T)
    if "log_w_tau1" in asg:  # tau = 1, from the logits: comparable across runs
        lw = np.exp(np.array(asg["log_w_tau1"]))
        p_type = np.stack([lw[..., [i for i, n in enumerate(asg["policies"]) if n[0] == t]].sum(-1) for t in types], -1)
    names = asg["assignment"]
    nl, nh = len(names), len(names[0])
    pt = {t: p_type[..., types.index(t)] if t in types else np.zeros((nl, nh)) for t in "RSCD"}
    kinds = [t for t in "RSCD" if t in types or t in "RSC"]

    rows = []
    for l in range(nl):
        for h in range(nh):
            vis, ned = prof.get((l, h), (float("nan"), float("nan")))
            rows.append({
                "layer": l, "head": h, "type": names[l][h][0], "policy": names[l][h],
                "p_R": pt["R"][l, h], "p_S": pt["S"][l, h], "p_C": pt["C"][l, h], **({"p_D": pt["D"][l, h]} if "D" in types else {}),
                "margin_C_minus_S": pt["C"][l, h] - pt["S"][l, h],
                "visual_out_of_window": vis, "needle": ned,
            })  # fmt: skip
    with open(out / "heads.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()})

    by = {t: [r for r in rows if r["type"] == t] for t in kinds}
    lines = [f"# Head specialization: {a.assignment}", "",
             f"Profile: {a.profile} ({n_q} VNBench test questions, 64 frames, full attention; "
             "mass = question-token attention, averaged over questions and the query heads of each KV head).",
             f"Assignment: budget {asg.get('budget')}, kv fraction {asg.get('kv_fraction', float('nan')):.4f}, "
             f"counts {asg.get('type_counts', asg.get('counts'))}.", "",
             "| type | heads | mean layer | visual out-of-window (mean / median) | needle (mean / median) | margin p(C)-p(S) (mean) |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    for t in kinds:
        g = by[t]
        if not g:
            lines.append(f"| {t} | 0 | | | | |")
            continue
        v = np.array([r["visual_out_of_window"] for r in g])
        n = np.array([r["needle"] for r in g])
        lines.append(
            f"| {t} | {len(g)} | {np.mean([r['layer'] for r in g]):.1f} | {np.nanmean(v):.4f} / {np.nanmedian(v):.4f} "
            f"| {np.nanmean(n):.4f} / {np.nanmedian(n):.4f} | {np.mean([r['margin_C_minus_S'] for r in g]):+.3f} |"
        )
    ls, lc = [r["layer"] for r in by["S"]], [r["layer"] for r in by["C"]]
    vs = [r["visual_out_of_window"] for r in by["S"]]
    vc = [r["visual_out_of_window"] for r in by["C"]]
    u1, p1 = mann_whitney(lc, ls)
    u2, p2 = mann_whitney(vc, vs)
    m = np.array([r["margin_C_minus_S"] for r in rows if r["type"] != "R"])
    lines += ["", "Hypothesis tests (Mann-Whitney U, normal approximation, two-sided):",
              f"- C heads sit in later layers than S heads: mean layer C {np.mean(lc) if lc else float('nan'):.1f} vs S {np.mean(ls) if ls else float('nan'):.1f}, U={u1:.0f}, p={p1:.3g}",
              f"- C heads have more out-of-window visual mass than S heads: median C {np.median(vc) if vc else float('nan'):.4f} vs S {np.median(vs) if vs else float('nan'):.4f}, U={u2:.0f}, p={p2:.3g}",
              f"- Margin p(C)-p(S) over non-R heads: |margin| > 0.5 for {int((abs(m) > 0.5).sum())}/{len(m)} heads (clear preference), < 0.1 for {int((abs(m) < 0.1).sum())} (indifferent).",
              "", "S and C cost nearly the same KV (320 vs 384 tokens per head at 64 frames), so the learned non-R choice is about quality, not memory."]  # fmt: skip
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure 1: type counts per layer, and the margin per head.
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    x = np.arange(nl)
    bottom = np.zeros(nl)
    for t in kinds:
        cnt = np.array([sum(names[l][h][0] == t for h in range(nh)) for l in range(nl)])
        ax1.bar(x, cnt, 0.8, bottom=bottom, color=COLORS[t], edgecolor="white", linewidth=1, label=LABELS[t])
        bottom += cnt
    ax1.set_ylabel("KV heads", color=TEXT2)
    ax1.set_yticks(range(nh + 1))
    ax1.legend(frameon=False, fontsize=9, ncol=len(kinds), loc="upper left", bbox_to_anchor=(0, 1.18))
    style(ax1)
    for t in kinds:
        g = by[t]
        ax2.scatter([r["layer"] for r in g], [r["margin_C_minus_S"] for r in g], s=36, color=COLORS[t],
                    edgecolor="white", linewidth=1, zorder=3)
    ax2.axhline(0, color=TEXT2, linewidth=0.8)
    ax2.set_ylabel("p(C) − p(S)", color=TEXT2)
    ax2.set_xlabel("layer", color=TEXT2)
    ax2.set_ylim(-1.05, 1.05)
    style(ax2)
    fig.suptitle(f"Learned head type per layer (budget {asg.get('budget')})", color=TEXT, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "type_by_layer.png", dpi=150)
    plt.close(fig)

    # Figure 2: out-of-window visual mass and needle mass per learned type.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    rng = np.random.default_rng(0)
    for ax, key, label in zip(axes, ["visual_out_of_window", "needle"], ["visual mass outside sink + recent-256", "needle-frame mass"]):
        for i, t in enumerate(kinds):
            v = np.array([r[key] for r in by[t]])
            if len(v) == 0:
                continue
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=22, color=COLORS[t], alpha=0.8, edgecolor="white", linewidth=0.6, zorder=3)
            ax.hlines(np.nanmedian(v), i - 0.3, i + 0.3, color=TEXT, linewidth=2, zorder=4)
            ax.text(i, ax.get_ylim()[1] if False else np.nanmax(v), f"n={len(v)}", ha="center", va="bottom", fontsize=8, color=TEXT2)
        ax.set_xticks(range(len(kinds)), kinds)
        ax.set_title(label, fontsize=10, color=TEXT, loc="left")
        style(ax)
    fig.suptitle("Full-attention mass per KV head, by learned type (bar = median)", color=TEXT, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "mass_by_type.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
