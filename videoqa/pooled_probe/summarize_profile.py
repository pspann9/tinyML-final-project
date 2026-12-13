"""Summary tables (markdown) and a heatmap for profile_attention.py output.

  mlx_vlm/.venv/bin/python -m videoqa.pooled_probe.summarize_profile results/pooled_probe/profile_05b.jsonl
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

COLS = [
    ("sink", "sink"), ("recent", "recent"), ("text", "text (c)"), ("visual", "visual out (d)"),
    ("visual_last", "(d) answer pos"), ("needle", "needle (e)"), ("needle_last", "(e) answer pos"),
    ("needle_share", "(e)/(d)"), ("needle_enrich_d", "(e)/(d) ÷ needle frame share"), ("eff_frames", "eff. frames"), ("frames_80", "frames for 80%"),
    ("eff_patches", "eff. patches/frame"), ("eff_patches_agg", "eff. patches (agg)"),
    ("top10_patch_share", "top-10 patch idx share"), ("quadrant_entropy", "quadrant H (max 1.39)"),
]  # fmt: skip


def load(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
    for r in rows:
        r["needle_share"] = (r["needle"] / r["visual"]) if r.get("needle") is not None and r["visual"] > 1e-6 else None
        # needle mass relative to a uniform spread over all frames (1 = no preference)
        n_frames = 64
        r["needle_enrich"] = (r["needle"] / (r["sink"] + r["recent"] + r["text"] + r["visual"]) / (len(r["needle_frames"]) / n_frames)
                              if r.get("needle") is not None else None)
        r["needle_enrich_d"] = r["needle_share"] / (len(r["needle_frames"]) / n_frames) if r["needle_share"] is not None else None
    return rows


def mean(rows, key, weight=None):
    xs = [(r[key], r[weight] if weight else 1.0) for r in rows if r.get(key) is not None]
    if not xs:
        return float("nan")
    w = sum(b for _, b in xs)
    return sum(a * b for a, b in xs) / w if w else float("nan")


def table(groups, title):
    lines = [f"**{title}**", "", "| group | n | " + " | ".join(c for _, c in COLS) + " |",
             "|---" * (len(COLS) + 2) + "|"]  # fmt: skip
    for name, rows in groups:
        cells = []
        for key, _ in COLS:
            # distribution stats describe the (d) mass: weight by it
            w = "visual" if key in ("eff_frames", "frames_80", "eff_patches", "eff_patches_agg", "top10_patch_share", "quadrant_entropy") else None
            v = mean(rows, key, w)
            cells.append(f"{v:.1f}" if key.startswith(("eff", "frames")) else f"{v:.3f}")
        lines.append(f"| {name} | {len(rows)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("profile", help="profile_attention.py output (.jsonl)")
    path = p.parse_args().profile
    rows = load(path)
    out_dir = Path(path).parent
    n_q = len({r["id"] for r in rows})
    n_layers = max(r["layer"] for r in rows) + 1
    print(f"{n_q} questions, {len(rows)} (question, layer, query head) rows\n")
    kinds = [(k, [r for r in rows if r["kind"] == k]) for k in ("streaming", "retrieval")]
    print(table(kinds + [("all", rows)], "By head type (0.5B video gates, s0.5); means over question x layer x query head"))
    print()
    third = n_layers // 3
    bands = [("layers 0-%d" % (third - 1), 0, third), ("layers %d-%d" % (third, 2 * third - 1), third, 2 * third),
             ("layers %d-%d" % (2 * third, n_layers - 1), 2 * third, n_layers)]  # fmt: skip
    groups = [(f"{k} {b}", [r for r in rows if r["kind"] == k and lo <= r["layer"] < hi]) for k in ("streaming", "retrieval") for b, lo, hi in bands]
    print(table(groups, "By layer band"))
    print()
    tasks = sorted({r["type"] for r in rows})
    groups = [(f"{k} {t}", [r for r in rows if r["kind"] == k and r["type"] == t]) for k in ("streaming", "retrieval") for t in tasks]
    print(table(groups, "By task"))
    print()
    # Top heads by (d), averaged over questions
    agg = defaultdict(list)
    for r in rows:
        agg[(r["layer"], r["q_head"], r["kind"])].append(r)
    top = sorted(agg.items(), key=lambda kv: -mean(kv[1], "visual"))[:12]
    print("**Query heads with the most visual mass outside sink+recent**\n")
    print("| layer | q head | kind | (d) | (e) | (e)/(d) | eff. frames | eff. patches/frame | eff. patches agg |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (l, h, k), rs in top:
        print(f"| {l} | {h} | {k} | {mean(rs, 'visual'):.3f} | {mean(rs, 'needle'):.3f} | {mean(rs, 'needle_share'):.3f} | "
              f"{mean(rs, 'eff_frames', 'visual'):.1f} | {mean(rs, 'eff_patches', 'visual'):.1f} | {mean(rs, 'eff_patches_agg', 'visual'):.1f} |")  # fmt: skip
    n_needle_missing = len({r["id"] for r in rows if not r["needle_frames"]})
    print(f"\nquestions whose needle falls between sampled frames (no (e)): {n_needle_missing}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: no heatmap")
        return
    n_heads = max(r["q_head"] for r in rows) + 1
    grid = np.zeros((n_layers, n_heads))
    streaming = np.zeros((n_layers, n_heads), bool)
    for (l, h, k), rs in agg.items():
        grid[l, h] = mean(rs, "visual")
        streaming[l, h] = k == "streaming"
    fig, ax = plt.subplots(figsize=(6, 7))
    im = ax.imshow(grid, cmap="Blues", aspect="auto", vmin=0)
    ys, xs = np.where(streaming)
    ax.scatter(xs, ys, marker="s", s=10, facecolors="none", edgecolors="#c2410c", linewidths=0.8, label="streaming at s0.5")
    ax.set_xlabel("query head (KV head = q // 7)")
    ax.set_ylabel("layer")
    ax.set_title("0.5B: attention mass on video tokens outside\nsink + recent, question queries (mean of 20)", fontsize=10)
    fig.colorbar(im, ax=ax, label="mass (d)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "profile_05b_visual_mass.png", dpi=150)
    print(f"\nheatmap: {out_dir / 'profile_05b_visual_mass.png'}")


if __name__ == "__main__":
    main()
