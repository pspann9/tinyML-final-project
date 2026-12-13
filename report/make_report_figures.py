"""Figures and numbers for the final report, read from the result files.

    mlx_vlm/.venv/bin/python report/make_report_figures.py [RESULTS_DIR]

RESULTS_DIR defaults to the repository's results/ folder.
Writes report/figures/*.pdf and prints every number the report quotes.
"""
import json
import sys
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
R = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results"
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "font.family": "serif"})


def rows(name, ds="vnbench"):
    return [json.loads(l) for l in open(R / ds / name) if l.strip()]


def by_id(rs):
    return {r["id"]: float(r["score"]) if "score" in r else float(r["pred"] == r["gt"]) for r in rs}


def acc(rs):
    d = by_id(rs)
    return sum(d.values()) / len(d)


def kv_mib(rs):
    return sum(r["kv_bytes"] for r in rs) / len(rs) / 2**20


def mcnemar(a, b):
    ids = set(a) & set(b)
    x = sum(a[i] > b[i] for i in ids)
    y = sum(b[i] > a[i] for i in ids)
    n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(x, y) + 1)) / 2**n)
    return x, y, p


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ---- Figure 1: VNBench retrieval accuracy vs retained KV (60-question subset, 64 frames)
full60 = acc([r for r in rows("videog_v1_7b_full_f64.jsonl")
              if r["id"] in by_id(rows("mp_duo_retrain_B0.25_f64.jsonl"))])
series = {
    "DuoAttention, original text gates": (VIOLET, "v", ["7b_textgates_s0.75_f64.jsonl", "7b_textgates_s0.5_f64.jsonl", "7b_textgates_s0.25_f64.jsonl"]),
    "DuoAttention, original video gates": (AQUA, "^", ["videog_v1_7b_r25_f64.jsonl", "videog_v1_7b_r50_f64.jsonl"]),
    "DuoAttention, retrained (R/S)": (ORANGE, "s", [f"mp_duo_retrain_B{b}_f64.jsonl" for b in ("0.15", "0.25", "0.5")]),
    "Four-policy (R/S/C/D)": (BLUE, "o", [f"mp_exp1_4types_B{b}_f64.jsonl" for b in ("0.15", "0.25", "0.5")]),
}
ids60 = set(by_id(rows("mp_duo_retrain_B0.25_f64.jsonl")))
fig, ax = plt.subplots(figsize=(3.4, 2.9))
print("Fig 1 (60-question retrieval subset):")
for label, (c, m, files) in series.items():
    pts = []
    for f in files:
        rs = [r for r in rows(f) if r["id"] in ids60]
        assert len(rs) == 60, (f, len(rs))
        pts.append((kv_mib(rs), acc(rs)))
        print(f"  {f}: KV {pts[-1][0]:.1f} MiB, acc {pts[-1][1]:.3f}")
    ax.plot(*zip(*pts), color=c, marker=m, markersize=5, linewidth=1.5, label=label,
            markeredgecolor="white", markeredgewidth=0.8)
ax.axhline(full60, color=TEXT2, linestyle="--", linewidth=0.8)
ax.text(700, full60 + 0.006, f"full attention ({full60:.2f}, 700 MiB)", ha="right", va="bottom", color=TEXT2, fontsize=7)
ax.set_xlabel("Retained KV cache (MiB, 64 frames)")
ax.set_ylabel("VNBench retrieval accuracy")
ax.set_xlim(0, 720)
ax.set_ylim(0.66, 0.89)
style(ax)
ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=1)
fig.tight_layout()
fig.savefig(OUT / "fig_retrieval_vs_kv.pdf", bbox_inches="tight")

# ---- Figure 2: ordering accuracy on 60 questions at B = 0.25
order = [("Full attention", "7b_full_ord60_f64.jsonl", "#999999"),
         ("Init. gates (R/S)", "init_meangates_B0.25_ord60_f64.jsonl", VIOLET),
         ("DuoAttn. retrained (R/S)", "mp_duo_retrain_B0.25_ord60_f64.jsonl", ORANGE),
         ("Multi-W (R/S/C/D)", "mp_exp2_4types_B0.25_ord60_f64.jsonl", AQUA),
         ("Four-policy (R/S/C/D)", "mp_exp1_4types_B0.25_ord60_f64.jsonl", BLUE)]
duo = by_id(rows("mp_duo_retrain_B0.25_ord60_f64.jsonl"))
fig, ax = plt.subplots(figsize=(3.4, 2.1))
print("Fig 2 (ordering, 60 questions):")
for i, (label, f, c) in enumerate(order):
    rs = rows(f)
    assert len(rs) == 60
    a = acc(rs)
    ax.barh(i, a, color=c, height=0.62)
    ax.text(a + 0.01, i, f"{a:.3f}", va="center", fontsize=7, color=TEXT)
    print(f"  {f}: acc {a:.3f}, vs duo {mcnemar(by_id(rs), duo)}")
ax.set_yticks(range(len(order)), [o[0] for o in order])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_xlabel("Ordering accuracy (60 questions)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.xaxis.grid(True, color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUT / "fig_ordering.pdf", bbox_inches="tight")

# ---- Figure 3: learned head types of the four-policy model at B = 0.25
a = json.load(open(R / "multipolicy/exp1_4types/assign_B0.25.json"))

duo_a = json.load(open(R / "multipolicy/duo_retrain/assign_B0.25.json"))["assignment"]
types = {"R": (0, BLUE), "S": (1, ORANGE), "C": (2, AQUA), "D": (3, VIOLET)}
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
grid = [[types[p[0]][0] for p in layer] for layer in a["assignment"]]  # layer x head
fig, ax = plt.subplots(figsize=(6.8, 1.45))
ax.imshow([list(col) for col in zip(*grid)], cmap=ListedColormap([BLUE, ORANGE, AQUA, VIOLET]),
          vmin=-0.5, vmax=3.5, aspect="auto")
for L, layer in enumerate(duo_a):
    for h, p in enumerate(layer):
        if p == "R":
            ax.plot(L, h, marker="o", markersize=2.5, color="white")
ax.set_xticks(range(0, 28, 2))
ax.set_yticks(range(4))
ax.set_xlabel("layer")
ax.set_ylabel("KV head")
ax.set_xticks([x - 0.5 for x in range(29)], minor=True)
ax.set_yticks([y - 0.5 for y in range(5)], minor=True)
ax.grid(which="minor", color="white", linewidth=1.5)
ax.tick_params(which="minor", length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.legend(handles=[Patch(color=c, label=f"{t} ({a['type_counts'].get(t, 0)})") for t, (_, c) in types.items()]
          + [plt.Line2D([], [], marker="o", color="white", markeredgecolor="#666666", linestyle="", markersize=3, label="R in retrained DuoAttention")],
          frameon=False, fontsize=6.5, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
fig.savefig(OUT / "fig_heads.pdf", bbox_inches="tight")
r4 = {(L, h) for L, layer in enumerate(a["assignment"]) for h, p in enumerate(layer) if p == "R"}
rd = {(L, h) for L, layer in enumerate(duo_a) for h, p in enumerate(layer) if p == "R"}
print(f"R heads: four-policy {len(r4)}, duo {len(rd)}, shared {len(r4 & rd)}, Jaccard {len(r4 & rd) / len(r4 | rd):.2f}")
print("R heads per layer (four-policy):", [sum(p == "R" for p in layer) for layer in a["assignment"]])
