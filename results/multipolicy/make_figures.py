"""Figures and tables for the multi-policy experiments. CPU only (numpy +
matplotlib, no mlx); runs on partial results and skips whatever is missing.

  python3 results/multipolicy/make_figures.py      # from the worktree root

Reads results/vnbench/*.jsonl, results/niah/*.jsonl, results/nextqa/*.jsonl,
results/multipolicy/<run>/assign_*.json and results/multipolicy/efficiency.jsonl.
Writes results/multipolicy/figures/fig{1,2,3}_*.png and results/multipolicy/tables.md.

All VNBench comparisons use the same 60 question ids: the fixed seeded subset
(20 per retrieval task, try 0) of the 150 questions in the 7B full-attention
run results/vnbench/videog_v1_7b_full_f64.jsonl, which is the full-attention
reference (not rerun). NIAH uses results/niah/7b_full.jsonl the same way.
Paired tests: exact McNemar on the same ids.
"""

import json
import random
import shutil
import sys
import re
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
MP = R / "multipolicy"
FIG = MP / "figures"
FULL_VN = R / "vnbench/videog_v1_7b_full_f64.jsonl"
FULL_NIAH = R / "niah/7b_full.jsonl"
COLORS = {"full": "#191919", "duo": "#f47230", "exp1": "#00b894", "exp2": "#008a17", "old": "#ee7fac", "oldtext": "#6a4ce2", "init": "#999999", "probe": "#d28e05",
          "R": "#257de0", "S": "#f47230", "C": "#00b894", "swap": "#f2a600", "swap4": "#7a5195", "D": "#a0522d", "exp1d": "#a0522d", "exp1d_text": "#0097a7", "exp1d_video": "#c2185b", "duo_text": "#8d6e63", "duo_video": "#ff8a65", "exp2d": "#5d4037", "exp1d_f32": "#008a17"}  # fmt: skip
TEXT2, GRID = "#666666", "#e6e6e6"
KV_BYTES_PER_TOKEN_HEAD = 2 * 128 * 2  # K and V, head_dim 128, fp16 (7B)


def sparsity_to_budget(s, tokens, n_heads=112, local=320):
    """Old DuoAttention sparsity -> KV fraction with actual token counts
    (same as multipolicy.sparsity_to_budget)."""
    n_r = round((1 - s) * n_heads)
    return (n_r * tokens + (n_heads - n_r) * min(local, tokens)) / (n_heads * tokens)


def load(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


# Model folders known to hold the same weights under another name. Teammate 3's
# llava-ov-7b-4bit gave bit-identical answer logits to ours on 4 VNBench questions
# rerun with their exact assignment (2026-12-12), so their runs merge with ours.
MODEL_ALIASES = {"llava-ov-7b-4bit": "llava-onevision-qwen2-7b-ov-4bit"}


def model_name(path):
    name = Path(str(path)).name
    return MODEL_ALIASES.get(name, name)


# Full-attention KV bytes per prompt token: 2 (K, V) x layers x KV heads x head_dim x 2 bytes (fp16).
KV_PER_TOKEN = {"7B": 2 * 28 * 4 * 128 * 2, "0.5B": 2 * 24 * 2 * 64 * 2}


def model_of_full(rows):
    """'7B' / '0.5B' / None for a full-attention result file, from its KV bytes per prompt token
    (the cache is allocated in whole steps, so bytes/token sits slightly above the exact value)."""
    ratios = [r["kv_bytes"] / r["tokens"] for r in rows if r.get("kv_bytes") and r.get("tokens")]
    if not ratios:
        return None
    x = float(np.median(ratios))
    return next((m for m, b in KV_PER_TOKEN.items() if b * 0.97 <= x <= b * 1.15), None)


def check_full_references(paths):
    """Every full-attention reference must be the 7B model: the 0.5B run was once named plain
    'full_f64.jsonl' and silently mistaken for it (now results/vnbench/05b_full_f64.jsonl)."""
    for p in paths:
        rows = load(p)
        m = model_of_full(rows) if rows else "7B"
        if m is None:
            print(f"warning: {p}: cannot tell the model from KV bytes per token; assuming the 7B reference")
        elif m != "7B":
            sys.exit(f"{p}: full-attention reference is the {m} model, not 7B; refusing to compare against it")


def subset_ids(full_rows, per_task=20, seed=0):
    """Same selection as videoqa.inference.fixed_subset."""
    keep = set()
    for task in sorted({r["type"] for r in full_rows}):
        ids = sorted({r["id"] for r in full_rows if r["type"] == task})
        keep |= set(random.Random(seed).sample(ids, min(per_task, len(ids))))
    return keep


def merge_nested(full_rows):
    """[(name, n, rows)] for every base 60-question file X_f64.jsonl with
    extension files X_ext100 (and X_ext150) that complete the nested subsets.
    Raises on overlapping ids or mixed assignments/models/frames."""
    import sys

    sys.path.insert(0, str(ROOT))
    from videoqa.subsets import nested_subset_ids

    out = []
    for ext in sorted(R.glob("vnbench/*_ext100_f64.jsonl")):
        name = ext.name[: -len("_ext100_f64.jsonl")]
        parts = [R / f"vnbench/{name}_f64.jsonl", ext]
        for n in (100, 150):
            if n == 150:
                parts.append(R / f"vnbench/{name}_ext150_f64.jsonl")
            files = [load(f) for f in parts]
            if any(not f for f in files):
                break
            rows = [r for f in files for r in f]
            ids = [r["id"] for r in rows]
            if len(ids) != len(set(ids)):
                print(f"WARNING {name}: overlapping ids across {[p.name for p in parts]}; not merged")
                break
            if set(ids) != nested_subset_ids(full_rows, n):
                print(f"{name}: merged ids are not the nested {n} yet ({len(ids)} rows); skipped")
                break
            keys = {(r.get("run_args", {}).get("assignment_sha"), model_name(r.get("run_args", {}).get("model")), r["frames"]) for r in rows}
            if len(keys) != 1 or any("run_args" not in r for r in rows):
                print(f"WARNING {name}: files mix assignments/models/frames {keys}; not merged")
                break
            out.append((name, n, rows))
    return out


def correct(r):
    return float(r["score"]) if "score" in r else float(r["pred"] == r["gt"])


def mcnemar(a, b):
    """a, b: {id: 0/1} on shared ids. Returns (n, b_only, c_only, exact two-sided p)."""
    ids = sorted(set(a) & set(b))
    x = sum(1 for i in ids if a[i] and not b[i])
    y = sum(1 for i in ids if b[i] and not a[i])
    n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(x, y) + 1)) / 2**n)
    return len(ids), x, y, p


def by_id(rows):
    return {r["id"]: correct(r) for r in rows}


def acc(d):
    return float(np.mean(list(d.values()))) if d else float("nan")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def method_of(name):
    if name.startswith("init_meangates"):
        return "init"
    if name.startswith("mp_exp2_4types"):
        return "exp2d"
    if name.startswith("mp_exp2"):
        return "exp2"
    if name.startswith("mp_exp1_4types_f32"):  # same 4 types, trained on 32-frame videos
        return "exp1d_f32"
    if name.startswith(("mp_exp1_4types_textonly", "mp_exp1_4types_videoonly")):  # teammates' single-kind runs
        return "exp1d_text" if "_textonly" in name else "exp1d_video"
    if name.startswith("mp_exp1") and ("swapC" in name or "swapD" in name or "_swap_" in name):
        return "swap4" if name.startswith("mp_exp1_4types") else "swap"
    if name.startswith("mp_exp1_4types"):
        return "exp1d"
    if name.startswith("mp_exp1"):
        return "exp1"
    if name.startswith(("mp_duo_textonly", "mp_duo_videoonly")):  # teammates' matched single-kind duo
        return "duo_text" if "_textonly" in name else "duo_video"
    if name.startswith("mp_duo"):
        return "duo"
    return None


def twin16(name):
    """The 16-frame-trained 4-type run with the same eval tag, for a 32-frame-trained one."""
    return name.replace("mp_exp1_4types_f32", "mp_exp1_4types", 1) if name.startswith("mp_exp1_4types_f32") else None


INIT_LABEL = "starting gates (mean of earlier DuoAttention text+video gates)"
TEXT_ONLY = "n/a (text only)"
FAMILY = {"duo": "duo (R/S)", "exp1": "3-type", "exp1_4types": "4-type", "exp2": "Exp2 (R/S/C)", "exp2_4types": "12-branch 4-type"}


def run_info(run):
    """A training run's settings: train_info.json (the synced, path-free copy) else config.json."""
    for f in ("train_info.json", "config.json"):
        p = MP / run / f
        if p.exists():
            return json.loads(p.read_text())
    return {}


def run_data(run):
    d = run_info(run).get("data") or "mixed"
    return "text" if run.endswith("_textonly") else "video" if run.endswith("_videoonly") else d


def train_frames(run):
    """Training frame count, e.g. '32f'; text-only runs never see video."""
    c = run_info(run)
    if run_data(run) == "text":
        return TEXT_ONLY
    if c.get("frames_choices"):
        return "/".join(f"{f}f" for f in str(c["frames_choices"]).split(","))
    return f"{c['frames']}f" if c.get("frames") else ""


def run_label(run):
    """e.g. '3-type, mixed, 32f' or 'duo (R/S), text-only'; '' if the run has no settings file."""
    c = run_info(run)
    if not c:
        return ""
    fam = FAMILY.get(c.get("policies"), c.get("policies") or run)
    data = run_data(run)
    if data == "text":
        return f"{fam}, text-only"
    return ", ".join(x for x in (fam, data + ("-only" if data == "video" else ""), train_frames(run)) if x)


def run_of(name):
    """Training run dir behind an eval tag like mp_exp1_4types_f32_B0.25_ext100 (longest match)."""
    runs = [d.name for d in MP.iterdir() if d.is_dir()] if MP.exists() else []
    hits = [r for r in runs if name.startswith(f"mp_{r}_B")]
    return max(hits, key=len) if hits else None


def describe(name):
    """What an eval tag ran: training run label, or the starting-gates label."""
    if name.startswith("init_meangates"):
        return INIT_LABEL
    r = run_of(name)
    return run_label(r) if r else ""


RUN_PALETTE = ["#f47230", "#a0522d", "#008a17", "#00b894", "#0097a7", "#c2185b", "#8d6e63", "#ff8a65", "#7a5195", "#257de0"]
TRAIN_RUNS = ["duo_retrain", "duo_textonly", "duo_videoonly", "exp1_4types", "exp1_4types_f32", "exp1_4types_textonly",
              "exp1_4types_videoonly", "exp1_3types", "exp2_4types"]  # fmt: skip
STEP_RE = re.compile(r"^step (\d+): (video|text) tokens \d+ .*?distill ([-0-9.e]+) mem ([-0-9.e]+)")


def training_trace(run_dir):
    """Per-step dicts (step, kind, distill, mem, entropy_tau1 if logged) from
    health_trace.jsonl, else parsed from log.txt (older runs)."""
    rows = load(run_dir / "health_trace.jsonl")
    if rows:
        return rows
    out = []
    lt = run_dir / "log.txt"
    if lt.exists():
        for l in lt.read_text().splitlines():
            m = STEP_RE.match(l)
            if m:
                e = re.search(r"H_type\(tau=1\) ([0-9.]+)", l)
                out.append({"step": int(m.group(1)), "kind": m.group(2), "distill": float(m.group(3)),
                            "mem": float(m.group(4)), **({"entropy_tau1": float(e.group(1))} if e else {})})  # fmt: skip
    return out


def smooth(v, w=5):
    v = np.asarray(v, float)
    if len(v) < w:
        return v
    c = np.convolve(v, np.ones(w) / w, mode="valid")
    return np.concatenate([np.full(w - 1, np.nan), c])


def training_runs():
    """Run dirs with training logs, in a fixed order (known runs first)."""
    found = [d for d in sorted(MP.iterdir()) if d.is_dir() and ((d / "health_trace.jsonl").exists() or (d / "log.txt").exists())
             and not d.name.startswith(("bench", "smoke"))] if MP.exists() else []  # fmt: skip
    order = {n: i for i, n in enumerate(TRAIN_RUNS)}
    return sorted(found, key=lambda d: (order.get(d.name, len(order)), d.name))


def fig4_training(plt, out):
    runs = [(d, training_trace(d)) for d in training_runs()]
    runs = [(d, t) for d, t in runs if t]
    if not runs:
        return
    if plt:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for i, (d, tr) in enumerate(runs):
            col = RUN_PALETTE[i % len(RUN_PALETTE)]
            for kind, ls in (("video", "-"), ("text", "--")):
                pts = [(t["step"], t["distill"]) for t in tr if t.get("kind") == kind]
                if pts:
                    x, y = zip(*pts)
                    axes[0].plot(x, smooth(y), ls, color=col, lw=1.8, label=f"{d.name}, {train_frames(d.name) or '?'} ({kind})")
            pts = [(t["step"], t["mem"]) for t in tr if "mem" in t]
            if pts:
                x, y = zip(*pts)
                axes[1].plot(x, y, "-", color=col, lw=1.8, label=d.name)
            pts = [(t["step"], t["entropy_tau1"]) for t in tr if "entropy_tau1" in t]
            if pts:
                x, y = zip(*pts)
                axes[2].plot(x, y, "-", color=col, lw=1.8, label=d.name)
        for ax, t in zip(axes, ("distill loss (5-step mean; solid video, dashed text)",
                                "mem term: expected KV fraction", "mean type-gate entropy at tau = 1 (nats)")):  # fmt: skip
            ax.set_title(t, fontsize=10, loc="left")
            ax.set_xlabel("step", color=TEXT2)
            style(ax)
        axes[0].legend(frameon=False, fontsize=7)
        axes[1].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "fig4_training.png", dpi=150)
        plt.close(fig)
    conv = [(d, json.loads((d / "convergence.json").read_text())) for d, _ in runs if (d / "convergence.json").exists()]
    if conv:
        out += ["## Training convergence (hard assignment at B=0.25 between logit snapshots)", "",
                "| run | snapshots | R-set Jaccard | non-R heads changing type | entropy tau=1, last 50 steps (first half -> second half) |",
                "|---|---|---|---|---|"]  # fmt: skip
        for d, c in conv:
            pairs = c.get("pairs", [])
            jac = ", ".join(f"{p['from']}->{p['to']}: {p['r_jaccard']:.2f}" for p in pairs)
            chg = ", ".join(f"{p['from']}->{p['to']}: {p['non_r_type_changed_frac']:.2f}" for p in pairs)
            e = c.get("entropy_tau1", {})
            et = f"{e['first_half_mean']:.3f} -> {e['second_half_mean']:.3f}" if e else ""
            lab = run_label(d.name)
            out.append(f"| {d.name}{f' ({lab})' if lab else ''} | {c.get('snapshots')} | {jac} | {chg} | {et} |")
        out.append("")


def acc_file(path, ids=None):
    rows = [r for r in load(path) if ids is None or r["id"] in ids]
    return (acc(by_id(rows)), len(rows)) if rows else (None, 0)


def training_data_table(out, ids60):
    """Mixed vs text-only vs video-only training (duo and exp1_4types), plus
    the original DuoAttention text / video gates."""
    rows = []
    for run in ("duo_retrain", "duo_textonly", "duo_videoonly", "exp1_4types", "exp1_4types_textonly", "exp1_4types_videoonly",
                "exp1_4types_f32", "exp1_3types"):  # fmt: skip
        tag = f"mp_{run}_B0.25"
        aj = MP / run / "assign_B0.25.json"
        counts = json.loads(aj.read_text()).get("type_counts") if aj.exists() else None
        lab = run_label(run)
        rows.append((f"{lab} ({run})" if lab else run, train_frames(run), R / f"vnbench/{tag}_f64.jsonl", R / f"niah/{tag}.jsonl",
                     R / f"nextqa/{tag}_f32.jsonl", R / f"vnbench/{tag}_ord_f64.jsonl", counts))  # fmt: skip
    rows.append(("original DuoAttention text gates s0.75", TEXT_ONLY, R / "vnbench/7b_textgates_s0.75_f64.jsonl",
                 R / "niah/7b_textgates_s0.75.jsonl", None, None, None))  # fmt: skip
    rows.append(("original DuoAttention video gates (r25 / s0.75)", "", R / "vnbench/videog_v1_7b_r25_f64.jsonl",
                 R / "niah/7b_videogates_run2_s0.75.jsonl", None, None, None))  # fmt: skip
    body = []
    for label, frames, vn, ni, nx, vo, counts in rows:
        cells = []
        for path, ids in ((vn, ids60), (ni, None), (nx, None), (vo, None)):
            a, n = acc_file(path, ids) if path else (None, 0)
            cells.append(f"{a:.3f} ({n})" if a is not None else "")
        if any(cells):
            body.append(f"| {label} | {frames} | " + " | ".join(cells) + f" | {counts or ''} |")
    if body:
        out += ["## Training data: mixed vs text-only vs video-only (B=0.25; original gates at their nearest budget)", "",
                "acc (n). VNBench on the 60-question subset.", "",
                "| run | train frames | VNBench 60 | NIAH | NExT-QA | VNBench ordering | head types |", "|---|---|---|---|---|---|---|"] + body + [""]  # fmt: skip


def type_counts_by_layer(names, types=("R", "S", "C", "D")):
    return np.array([[sum(n[0] == t for n in row) for t in types] for row in names])


def d_analysis(plt, out, ids60):
    for run in ("exp1_4types", "exp2_4types"):
        aj = MP / run / "assign_B0.25.json"
        if not aj.exists():
            continue
        a = json.loads(aj.read_text())
        types = ("R", "S", "C", "D")
        cnt = type_counts_by_layer(a["assignment"], types)
        if plt:
            fig, ax = plt.subplots(figsize=(10, 3.2))
            bottom = np.zeros(len(cnt))
            for j, t in enumerate(types):
                ax.bar(range(len(cnt)), cnt[:, j], bottom=bottom, color=COLORS[t], edgecolor="white", linewidth=1, label=t)
                bottom += cnt[:, j]
            ax.set_xlabel("layer", color=TEXT2)
            ax.set_ylabel("KV heads", color=TEXT2)
            ax.set_title(f"{run}: head types per layer at B=0.25 (counts {a.get('type_counts')})", fontsize=10, loc="left")
            ax.set_ylim(0, cnt.sum(1).max())
            ax.set_yticks(range(int(cnt.sum(1).max()) + 1))
            ax.legend(frameon=False, fontsize=8, ncol=4, loc="lower right", bbox_to_anchor=(1, 1.08))
            style(ax)
            fig.tight_layout()
            fig.savefig(FIG / f"fig5_types_per_layer_{run}.png", dpi=150)
            plt.close(fig)
        out += [f"## Head types per layer: {run} B=0.25", "", "| layer | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
        out += [f"| {l} | " + " | ".join(str(int(x)) for x in row) + " |" for l, row in enumerate(cnt)] + [""]
    # D controls: same heads, D selection / D -> C swaps, vs the trained base
    base_rows = [r for r in load(R / "vnbench/mp_exp1_4types_B0.25_f64.jsonl") if r["id"] in ids60]
    swaps = [f for f in sorted(R.glob("vnbench/mp_exp1_4types_B0.25_swap*_f64.jsonl")) if not f.stem.endswith("_ord_f64")]
    if base_rows and swaps:
        b = by_id(base_rows)
        out += ["## D controls (exp1_4types, B=0.25, VNBench 60; same heads, only D changed)", "",
                "vs parent: for a chained swap, against the longest other swap row whose name is a prefix of it "
                "(accuracy difference and exact McNemar on shared ids).", "",
                "| config | n | acc | KV frac | vs base (b/c, p) | vs parent (Δacc, b/c, p) |", "|---|---|---|---|---|---|",
                f"| base (trained D, novelty selection) | {len(b)} | {acc(b):.3f} | {np.mean([r.get('kv_fraction', np.nan) for r in base_rows]):.3f} | | – |"]  # fmt: skip
        labs = {}
        for f in swaps:
            rows = [r for r in load(f) if r["id"] in ids60]
            if rows:
                labs[f.stem[len("mp_exp1_4types_B0.25_"):-len("_f64")]] = rows
        for lab, rows in labs.items():
            c = by_id(rows)
            parents = [p_ for p_ in labs if p_ != lab and lab.startswith(p_ + "_")]
            vs_parent = "–"
            if parents:
                par = max(parents, key=len)
                pc = by_id(labs[par])
                shared = sorted(set(c) & set(pc))
                d = acc({i: c[i] for i in shared}) - acc({i: pc[i] for i in shared})
                vs_parent = f"{par}: {d:+.3f}, " + "{1}/{2}, p={3:.3g}".format(*mcnemar(c, pc))
            out.append(f"| {lab} | {len(c)} | {acc(c):.3f} | {np.mean([r.get('kv_fraction', np.nan) for r in rows]):.3f} | "
                       + "{1}/{2}, p={3:.3g}".format(*mcnemar(c, b)) + f" | {vs_parent} |")  # fmt: skip
        out.append("")


D_ABLATION = ("exp1_3types", "exp1_4types_f32")  # same 32-frame training, with / without D


def d_ablation(out, ids60, merged):
    """3-type vs 4-type, both trained at 32 frames: every benchmark, plus paired McNemar on shared ids."""
    nested = {nm: rs for nm, n_, rs in merged if n_ == 100}
    benches = [("VNBench 60", lambda t: [r for r in load(R / f"vnbench/{t}_f64.jsonl") if r["id"] in ids60]),
               ("VNBench nested 100", lambda t: nested.get(t, [])),
               ("ordering 30", lambda t: load(R / f"vnbench/{t}_ord_f64.jsonl")),
               ("NIAH", lambda t: load(R / f"niah/{t}.jsonl")),
               ("NExT-QA", lambda t: load(R / f"nextqa/{t}_f32.jsonl"))]  # fmt: skip
    res = {run: [by_id(get(f"mp_{run}_B0.25")) for _, get in benches] for run in D_ABLATION}
    if not any(any(r) for r in res.values()):
        return
    out += ["## D ablation (matched 32-frame training)", "",
            "Both runs trained on mixed text + video at 32 frames, evaluated at B=0.25; only the D type differs. acc (n). "
            "Last row: paired exact McNemar on the ids both runs have (b = only 3-type right, c = only 4-type right).", "",
            "| run | gates (training data, train frames) | " + " | ".join(b for b, _ in benches) + " | head types |",
            "|---|---|" + "---|" * len(benches) + "---|"]  # fmt: skip
    for run in D_ABLATION:
        aj = MP / run / "assign_B0.25.json"
        counts = json.loads(aj.read_text()).get("type_counts") if aj.exists() else ""
        cells = [f"{acc(c):.3f} ({len(c)})" if c else "" for c in res[run]]
        out.append(f"| {run} | {run_label(run)} | " + " | ".join(cells) + f" | {counts} |")
    a, b = (res[r] for r in D_ABLATION)
    cells = []
    for x, y in zip(a, b):
        n, bo, co, pv = mcnemar(x, y) if x and y else (0, 0, 0, 1.0)
        cells.append(f"n={n}: {bo}/{co}, p={pv:.3g}" if n else "")
    out += [f"| 3-type vs 4-type (b/c, p) | | " + " | ".join(cells) + " | |", ""]


def kl_from(ref, rows):
    """Mean KL(ref || config) of the answer-option softmax over shared ids: {id: kl}."""
    def sm(x):
        x = np.asarray(x, float)
        e = np.exp(x - x.max())
        return e / e.sum()

    out = {}
    for r in rows:
        if r["id"] in ref and r.get("logits") and ref[r["id"]].get("logits"):
            p, q = sm(ref[r["id"]]["logits"]), sm(r["logits"])
            out[r["id"]] = float((p * (np.log(p) - np.log(q))).sum())
    return out


def ord60_table(out):
    """VNBench ordering, 60-question subset (--subset-ord 60, 20 per task; contains
    the 30-question set): McNemar and KL(full || config) vs full, and vs duo."""
    files = sorted(R.glob("vnbench/*_ord60_f64.jsonl"))
    full = {r["id"]: r for r in load(R / "vnbench/7b_full_ord60_f64.jsonl")}
    if not files or not full:
        return
    duo = {r["id"]: r for r in load(R / "vnbench/mp_duo_retrain_B0.25_ord60_f64.jsonl")}
    four = by_id(load(R / "vnbench/mp_exp1_4types_B0.25_ord60_f64.jsonl"))
    tasks = ("ord_edit1", "ord_insert1", "ord_insert2")
    fc, dc = by_id(full.values()), by_id(duo.values())
    kl_duo = kl_from(full, duo.values())
    out += ["## VNBench ordering, 60-question subset (20 per ord task, 64 frames)", "",
            "KL = mean KL(full || config) of the answer-option softmax; ΔKL vs duo = mean paired difference on shared ids. "
            "vs 4-type: against mp_exp1_4types_B0.25 (16f-trained). init_meangates = " + INIT_LABEL + ".", "",
            "| config | n | acc | " + " | ".join(tasks) + " | vs full (b/c, p) | KL from full | vs duo (b/c, p) | ΔKL vs duo | vs 4-type (b/c, p) | KV frac |",
            "|---|---|---|" + "---|" * len(tasks) + "---|---|---|---|---|---|"]  # fmt: skip
    for f in files:
        rows = load(f)
        name = f.name[: -len("_f64.jsonl")]
        c = by_id(rows)
        per = [acc({r["id"]: correct(r) for r in rows if r["type"] == t}) for t in tasks]
        is_full, is_duo = name == "7b_full_ord60", name == "mp_duo_retrain_B0.25_ord60"
        is_four = name == "mp_exp1_4types_B0.25_ord60"
        vs_four = "" if is_full or is_four or not four else "{1}/{2}, p={3:.3g}".format(*mcnemar(c, four))
        what = describe(name)
        kl = kl_from(full, rows)
        vs_full = "" if is_full else "{1}/{2}, p={3:.3g}".format(*mcnemar(c, fc))
        kl_s = "" if is_full or not kl else f"{np.mean(list(kl.values())):.3f}"
        vs_duo = "" if is_full or is_duo or not dc else "{1}/{2}, p={3:.3g}".format(*mcnemar(c, dc))
        shared = sorted(set(kl) & set(kl_duo))
        dkl = "" if is_full or is_duo or not shared else f"{np.mean([kl[i] - kl_duo[i] for i in shared]):+.3f}"
        out.append(f"| {name}{f' ({what})' if what else ''} | {len(rows)} | {acc(c):.3f} | " + " | ".join(f"{a:.2f}" for a in per)
                   + f" | {vs_full} | {kl_s} | {vs_duo} | {dkl} | {vs_four} | {np.mean([r.get('kv_fraction', 1.0) for r in rows]):.3f} |")  # fmt: skip
    out.append("")


def full_refs():
    """Full-attention VNBench references by eval frame count (64 = the original 7B reference)."""
    return {16: R / "vnbench/7b_full_f16.jsonl", 32: R / "vnbench/7b_full_f32.jsonl", 64: FULL_VN}


def vn_name_frames(filename):
    """'mp_exp1_4types_f32_B0.25_f64.jsonl' -> ('mp_exp1_4types_f32_B0.25', 64): the LAST _f<N> is the eval
    frame count; a _f32 inside the name is the training frame count of the exp1_4types_f32 run."""
    m = re.fullmatch(r"(.+)_f(\d+)\.jsonl", filename)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def length_sweep(out, ids60, configs):
    """VNBench 60 at 16 / 32 / 64 eval frames: full vs duo_retrain vs exp1_4types (16f-trained), B=0.25."""
    full = {F: by_id(r for r in load(p) if r["id"] in ids60) for F, p in full_refs().items()}
    get = lambda name, F: by_id(configs[f"{name} (f{F})"]["rows"].values()) if f"{name} (f{F})" in configs else {}
    rows = [(F, full[F], get("mp_duo_retrain_B0.25", F), get("mp_exp1_4types_B0.25", F)) for F in (16, 32, 64)]
    if sum(bool(f or d or e) for _, f, d, e in rows) < 2:  # only the 64-frame point: no sweep yet
        return
    mc = lambda a, b: "{1}/{2}, p={3:.3g}".format(*mcnemar(a, b)) if a and b else ""
    ac = lambda c: f"{acc(c):.3f} ({len(c)})" if c else ""
    out += ["## Length sweep (VNBench 60, B=0.25)", "",
            "Same 60 questions at every frame count; duo = duo_retrain, 4-type = exp1_4types (both trained at 16 frames). "
            "Paired exact McNemar on shared ids at the same frame count.", "",
            "| eval frames | full | duo | 4-type | duo vs full (b/c, p) | 4-type vs full (b/c, p) | 4-type vs duo (b/c, p) |",
            "|---|---|---|---|---|---|---|"]  # fmt: skip
    for F, f, d, e in rows:
        out.append(f"| {F} | {ac(f)} | {ac(d)} | {ac(e)} | {mc(d, f)} | {mc(e, f)} | {mc(e, d)} |")
    out.append("")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    out = ["# Multi-policy results (auto-generated by make_figures.py)", ""]
    check_full_references([*full_refs().values(), FULL_NIAH, R / "nextqa/7b_full_f32.jsonl",
                           R / "vnbench/7b_full_ord_f64.jsonl", R / "vnbench/7b_full_ord60_f64.jsonl"])
    full_rows = load(FULL_VN)
    ids60 = subset_ids(full_rows) if full_rows else set()
    full60 = {r["id"]: r for r in full_rows if r["id"] in ids60}
    full_tokens = np.mean([r["tokens"] for r in full60.values()]) if full60 else 12620

    # ---------------- VNBench configs
    configs = {}  # label -> dict(rows by id, method, frames, kv_fraction)
    if full60:
        configs["full (7B, f64)"] = dict(rows=full60, method="full", frames=64, kv=1.0)
    for f in sorted(R.glob("vnbench/mp_*_f*.jsonl")) + sorted(R.glob("vnbench/init_meangates_*_f*.jsonl")):
        name, frames = vn_name_frames(f.name)
        if name is None or re.search(r"_ext\d+$", name) or re.search(r"_ord\d*$", name):  # other question sets: own tables
            continue
        rows = {r["id"]: r for r in load(f) if r["id"] in ids60}
        if not rows or method_of(name) is None:
            continue
        kv = np.mean([r.get("kv_fraction", np.nan) for r in rows.values()])
        configs[f"{name} (f{frames})"] = dict(rows=rows, method=method_of(name), frames=frames, kv=kv, name=name)
    for tag, frac in (("r25", 0.25), ("r50", 0.5)):  # original binary video gates (DuoAttention)
        rows = {r["id"]: r for r in load(R / f"vnbench/videog_v1_7b_{tag}_f64.jsonl") if r["id"] in ids60}
        if rows and full60:
            kv = np.mean([rows[i]["kv_bytes"] / full60[i]["kv_bytes"] for i in rows if i in full60])
            configs[f"duo original video gates {tag} (f64)"] = dict(rows=rows, method="old", frames=64, kv=kv)

    for s_ in (0.75, 0.5, 0.25):  # original text gates (DuoAttention), B from actual token counts
        rows = {r["id"]: r for r in load(R / f"vnbench/7b_textgates_s{s_}_f64.jsonl") if r["id"] in ids60}
        if rows:
            kv = np.mean([sparsity_to_budget(s_, r["tokens"]) for r in rows.values()])
            configs[f"duo original text gates s{s_} (f64)"] = dict(rows=rows, method="oldtext", frames=64, kv=kv)

    # Training-free probe from the -pooled worktree (text gates s0.75 + p=4 pooled
    # frames on streaming heads), copied in once it is complete.
    probe = R / "vnbench/7b_textgates_s0.75_pool4_f64.jsonl"
    src = ROOT.parent / "tinyML-final-project-pooled/results/vnbench" / probe.name  # sibling worktree, if any
    if src.exists() and len(load(src)) >= 150 and (not probe.exists() or len(load(probe)) < 150):
        shutil.copy(src, probe)
    rows = {r["id"]: r for r in load(probe) if r["id"] in ids60}
    if rows:
        kv = np.mean([sparsity_to_budget(0.75, r["tokens"], local=320 + 4 * 64) for r in rows.values()])
        configs["probe: text gates s0.75 + pooled p=4 (f64)"] = dict(rows=rows, method="probe", frames=64, kv=kv)

    full_c = by_id(full60.values()) if full60 else {}
    tasks = sorted({r["type"] for r in full60.values()}) if full60 else []
    # ---------------- Headline: each 64-frame mp_* config on its largest complete nested set (150 > 100 > 60)
    merged = merge_nested(full_rows) if full_rows else []
    best = {}
    for name, n, rows in merged:
        if n > best.get(name, (0,))[0]:
            best[name] = (n, rows)
    for c in configs.values():
        if c.get("name") and c["frames"] == 64 and c["name"] not in best:
            best[c["name"]] = (len(c["rows"]), list(c["rows"].values()))
    if best and full_rows:
        fa = by_id(full_rows)
        # headline pair = the B=0.25 runs (no swaps); compared on the largest nested set ALL of them complete
        # the headline pair (+ the 3-type run if any); complete base files only (>= 60 rows)
        head = sorted(n for n in best if re.fullmatch(r"mp_(duo_retrain|exp1_4types|exp1_3types)_B0\.25", n) and best[n][0] >= 60)
        n_common = min((best[n][0] for n in head), default=60)
        extra_rows = [n for n in ("init_meangates_B0.25", "mp_exp2_4types_B0.25", "mp_exp1_4types_f32_B0.25") if n in best]  # shown on their own n
        import sys

        sys.path.insert(0, str(ROOT))
        from videoqa.subsets import nested_subset_ids

        common = nested_subset_ids(full_rows, n_common) if n_common in (60, 100, 150) else None
        out += ["## Headline: VNBench retrieval at 64 frames (B=0.25 runs on shared ids)", "",
                f"Headline B=0.25 runs (duo_retrain, exp1_4types, exp1_3types) on the same {n_common} questions (the largest nested set complete for all of them); the other rows on their own n. "
                "'own n' = the run's largest complete set (base 60 + ext100 + ext150 merged by id). Paired exact McNemar.", "",
                f"| config | gates (training data, train frames) | acc (n={n_common}) | full acc (same ids) | vs full (b/c, p) | vs duo B=0.25 (b/c, p) | own n | acc (own n) | KV frac |",
                "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        duo_c = None
        if "mp_duo_retrain_B0.25" in best:
            duo_c = {i: v for i, v in by_id(best["mp_duo_retrain_B0.25"][1]).items() if common is None or i in common}
        for name in head + extra_rows:
            n, rows = best[name]
            c_all = by_id(rows)
            own = name not in head
            c = {i: v for i, v in c_all.items() if own or common is None or i in common}
            f_ = {i: fa[i] for i in c if i in fa}
            vs_duo = ""
            if duo_c is not None and name != "mp_duo_retrain_B0.25":
                vs_duo = "{1}/{2}, p={3:.3g}".format(*mcnemar(c, duo_c))
            out.append(f"| {name} | {describe(name)} | {acc(c):.3f} | {acc(f_):.3f} | " + "{1}/{2}, p={3:.3g}".format(*mcnemar(c, f_))
                       + f" | {vs_duo} | {n} | {acc(c_all):.3f} | {np.mean([r.get('kv_fraction', 1.0) for r in rows]):.3f} |")  # fmt: skip
        out.append("")

    out += ["## VNBench, 60-question subset (20 per task, same ids for every row)", "",
            "| config | n | KV frac | KV MiB | acc | " + " | ".join(tasks) + " | vs full (b/c, p) | vs duo same B (b/c, p) | vs 16f-trained 4-type (b/c, p) |",
            "|---|---|---|---|---|" + "---|" * len(tasks) + "---|---|---|"]  # fmt: skip
    for label, c in configs.items():
        rows = c["rows"]
        cc = by_id(rows.values())
        per_task = [acc({i: v for i, v in cc.items() if rows[i]["type"] == t}) for t in tasks]
        kv_mib = np.mean([r["kv_bytes"] for r in rows.values()]) / 2**20
        vs_full = ""
        if full_c and c["method"] != "full" and c["frames"] == 64:
            n, x, y, p = mcnemar(cc, full_c)
            vs_full = f"{x}/{y}, p={p:.3g}"
        vs_duo = ""
        if c["method"] in ("exp1", "exp1d", "exp1d_f32", "exp1d_text", "exp1d_video", "exp2", "exp2d", "swap", "swap4", "init"):
            b = re.search(r"_B([0-9.]+)", c.get("name", ""))
            twin = f"mp_duo_retrain_B{b.group(1)} (f{c['frames']})" if b else None
            if twin in configs:
                n, x, y, p = mcnemar(cc, by_id(configs[twin]["rows"].values()))
                vs_duo = f"{x}/{y}, p={p:.3g}"
        vs_16 = ""
        tw = twin16(c.get("name", "")) and f"{twin16(c['name'])} (f{c['frames']})"
        if tw in configs:
            n, x, y, p = mcnemar(cc, by_id(configs[tw]["rows"].values()))
            vs_16 = f"{x}/{y}, p={p:.3g}"
        out.append(f"| {label} | {len(rows)} | {c['kv']:.3f} | {kv_mib:.0f} | {acc(cc):.3f} | "
                   + " | ".join(f"{a:.2f}" for a in per_task) + f" | {vs_full} | {vs_duo} | {vs_16} |")  # fmt: skip
    out += ["", "b/c = questions only this config got right / only the other got right; exact McNemar p.",
            "KV MiB: measured cache for full / original gates; analytic (what a real cache would hold) for mp_* runs, whose C heads are simulated with masks.", ""]  # fmt: skip
    length_sweep(out, ids60, configs)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
        out.append("(matplotlib missing: no figures)")

    # ---------------- Fig 1: accuracy vs KV budget (64 frames)
    if plt and configs:
        fig, ax = plt.subplots(figsize=(10.5, 4.2))
        for meth, lab in (("duo", "DuoAttention retrained (R/S)"), ("exp1", "Exp1 (R/S/C-frame)"), ("exp1d", "Exp1 + D (R/S/C-frame/D-k4)"), ("exp1d_f32", "Exp1 + D (R/S/C-frame/D-k4)"), ("duo_text", "DuoAttention, text-only training (matched)"), ("duo_video", "DuoAttention, video-only training (matched)"), ("exp1d_text", "Exp1 + D, text-only training"), ("exp1d_video", "Exp1 + D, video-only training"), ("exp2", "Exp2 (R/S/C, W x granularity)"), ("exp2d", "Exp2 + D (12 branches)"), ("old", "DuoAttention, original video gates"), ("oldtext", "DuoAttention, original text gates"), ("init", INIT_LABEL), ("probe", "training-free probe (pooled p=4)")):
            sel = [c for c in configs.values() if c["method"] == meth and c["frames"] == 64]
            pts = sorted((c["kv"], acc(by_id(c["rows"].values()))) for c in sel)
            fr = sorted({train_frames(run_of(c["name"])) for c in sel if c.get("name") and run_of(c["name"])} - {"", TEXT_ONLY})
            if pts:
                ax.plot(*zip(*pts), "-o", color=COLORS[meth], lw=2, ms=7, mec="white", mew=1.5, label=lab + (f", {'/'.join(fr)}" if fr else ""))
        for label, c in configs.items():
            if c["method"] in ("swap", "swap4") and c["frames"] == 64:
                m = re.search(r"_(swap[^ ]*) \(", label)
                g = m.group(1) if m else label
                a = acc(by_id(c["rows"].values()))
                ax.plot(c["kv"], a, "D" if c["method"] == "swap" else "s", color=COLORS[c["method"]], ms=7, mec="white", mew=1.5)
                who = "Exp1" if c["method"] == "swap" else "Exp1+D"
                ax.annotate(f"{who}, {g}", (c["kv"], a), textcoords="offset points", xytext=(6, -3), fontsize=8, color=TEXT2)
        if full_c:
            ax.axhline(acc(full_c), color=COLORS["full"], lw=1, ls="--")
            ax.annotate(f"full attention {acc(full_c):.2f}", (1.0, acc(full_c)), textcoords="offset points", xytext=(-4, 4), ha="right", fontsize=8, color=TEXT2)
        ax.set_xlabel("KV cache, fraction of full (64 frames)", color=TEXT2)
        ax.set_ylabel("VNBench accuracy (60 questions)", color=TEXT2)
        ax.set_xlim(0, 1.05)
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
        style(ax)
        fig.tight_layout()
        fig.savefig(FIG / "fig1_acc_vs_kv.png", dpi=150)
        plt.close(fig)

    # ---------------- Fig 2: accuracy vs frames (B = 0.25)
    if plt:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        drawn = False
        for meth, lab in (("duo", "DuoAttention retrained, B=0.25"), ("exp1", "Exp1, B=0.25"), ("exp1d", "Exp1 + D, B=0.25"), ("exp2d", "Exp2 + D, B=0.25")):
            pts = sorted((c["frames"], acc(by_id(c["rows"].values()))) for c in configs.values()
                         if c["method"] == meth and "_B0.25" in c.get("name", "") and "swap" not in c.get("name", ""))  # fmt: skip
            if pts:
                ax.plot(*zip(*pts), "-o", color=COLORS[meth], lw=2, ms=7, mec="white", mew=1.5, label=lab)
                drawn = True
        fpts = [(F, acc(by_id(r for r in load(p_) if r["id"] in ids60))) for F, p_ in full_refs().items()]
        fpts = [(F, a) for F, a in fpts if not np.isnan(a)]
        if fpts:
            ax.plot(*zip(*fpts), "--s", color=COLORS["full"], lw=1.5, ms=7,
                    label="full attention" if len(fpts) > 1 else f"full attention ({fpts[0][0]} frames only)")
        ax.set_xticks([16, 32, 64])
        ax.set_xlabel("frames", color=TEXT2)
        ax.set_ylabel("VNBench accuracy (60 questions)", color=TEXT2)
        ax.legend(frameon=False, fontsize=8)
        style(ax)
        fig.tight_layout()
        if drawn:
            fig.savefig(FIG / "fig2_acc_vs_frames.png", dpi=150)
        plt.close(fig)

    # ---------------- Fig 3: learned head types (+ margins)
    for run in ("exp1_3types", "exp1_4types", "exp2", "exp2_4types"):
        aj = MP / run / "assign_B0.25.json"
        if not aj.exists():
            continue
        a = json.loads(aj.read_text())
        names = a["assignment"]
        nl, nh = len(names), len(names[0])
        types = a["types"]
        pt = np.array(a["p_type"])
        if "log_w_tau1" in a:  # type probabilities at tau = 1 from the logits (comparable across runs)
            lw = np.exp(np.array(a["log_w_tau1"]))
            pt = np.stack([lw[..., [i for i, n in enumerate(a["policies"]) if n[0] == t]].sum(-1) for t in types], -1)
        if plt:  # figure; the tables below need no matplotlib
            code = {"R": 0, "S": 1, "C": 2, "D": 3}
            grid = np.array([[code[n[0]] for n in row] for row in names]).T  # (nh, nl)
            from matplotlib.colors import ListedColormap

            param_types = [t for t in a.get("p_param", {}) if len(a.get("options", {}).get(t, [])) > 1]
            has_margin = "C" in types and "S" in types
            panels = 1 + has_margin + len(param_types)
            fig, axes = plt.subplots(panels, 1, figsize=(10, 1.4 * nh / 4 * panels + 1.2), sharex=True, squeeze=False)
            axes = axes[:, 0]
            ax = axes[0]
            ax.imshow(grid, cmap=ListedColormap([COLORS["R"], COLORS["S"], COLORS["C"], COLORS["D"]]), vmin=0, vmax=3, aspect="auto")
            ax.set_yticks(range(nh))
            ax.set_ylabel("KV head", color=TEXT2)
            ax.set_title(f"{run}: learned type at B=0.25 (blue R, orange S, green C, brown D; x = indifferent, |p(C)-p(S)| < 0.1)\n"
                             f"type counts {a.get('type_counts')}", fontsize=10, loc="left")
            if "C" in types and "S" in types:
                mg = pt[..., types.index("C")] - pt[..., types.index("S")]
                for l in range(nl):
                    for h in range(nh):
                        if names[l][h][0] != "R" and abs(mg[l, h]) < 0.1:
                            ax.text(l, h, "x", ha="center", va="center", fontsize=8, color="white")
            if "C" in types and "S" in types:
                margin = (pt[..., types.index("C")] - pt[..., types.index("S")]).T
                im = axes[1].imshow(margin, cmap="PuOr", vmin=-1, vmax=1, aspect="auto")
                axes[1].set_yticks(range(nh))
                axes[1].set_ylabel("KV head", color=TEXT2)
                axes[1].set_title("type-gate margin p(C) − p(S) (purple: prefers C, orange: prefers S)", fontsize=10, loc="left")
                fig.colorbar(im, ax=axes[1], fraction=0.02, pad=0.01)
            from matplotlib import cm

            for j, t in enumerate(param_types):  # chosen option of the heads that got type t (blank: other types)
                ax_ = axes[1 + has_margin + j]
                opts = a["options"][t]
                chosen = np.full((nh, nl), np.nan)
                for l in range(nl):
                    for h in range(nh):
                        if names[l][h] in opts:
                            chosen[h, l] = opts.index(names[l][h])
                ax_.imshow(np.ma.masked_invalid(chosen), cmap=ListedColormap(cm.viridis(np.linspace(0.1, 0.9, len(opts)))),
                           vmin=-0.5, vmax=len(opts) - 0.5, aspect="auto")  # fmt: skip
                ax_.set_title(f"{t} option of the {t} heads: " + ", ".join(f"{i}={o}" for i, o in enumerate(opts)), fontsize=10, loc="left")
                ax_.set_yticks(range(nh))
            axes[-1].set_xlabel("layer", color=TEXT2)
            axes[-1].set_xticks(range(0, nl, 2))
            fig.tight_layout()
            fig.savefig(FIG / f"fig3_heads_{run}.png", dpi=150)
            plt.close(fig)
        out += [f"## Learned heads: {run} B=0.25", "", f"type counts {a.get('type_counts')}, kv fraction {a['kv_fraction']:.4f}", ""]
        if a.get("counts") and len(a["counts"]) > len(a.get("type_counts") or {}):
            out += ["policy counts: " + ", ".join(f"{k} {v}" for k, v in a["counts"].items()), ""]
        if a.get("stability"):
            st = a["stability"]
            out += [f"stability vs {st['compared_to']}: {st['s_c_flips']} S<->C flips, {st['r_changes']} R changes, {st['same']}/{st['total']} unchanged", ""]
        if "C" in types and "S" in types:
            m = (pt[..., types.index("C")] - pt[..., types.index("S")])
            nonr = np.array([[n[0] != "R" for n in row] for row in names])
            mm = m[nonr]
            out += [f"non-R heads: margin p(C)-p(S) > 0.5: {(mm > 0.5).sum()}, < -0.5: {(mm < -0.5).sum()}, indifferent (|margin| < 0.1): {(abs(mm) < 0.1).sum()} of {len(mm)}", ""]

    # ---------------- VNBench, nested 100 / 150 (base 60 run + extension runs, merged by id)
    if merged:
        fa = by_id(full_rows)
        out += ["## VNBench, nested 100 / 150 questions (64 frames; base 60-question run + extension runs)", "",
                "Merged only when the files hold disjoint ids, together exactly the nested subset, all from the same "
                "assignment file (sha), model and frame count.", "",
                "| config | n | acc | full acc (same ids) | vs full (b/c, p) | vs duo same B, n (b/c, p) | vs 16f-trained 4-type, n (b/c, p) | KV frac |",
                "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        by_nn = {(nm, n_): by_id(rs) for nm, n_, rs in merged}
        for name, n, rows in merged:
            c = by_id(rows)
            f_ = {i: fa[i] for i in c}
            b = re.search(r"_B([0-9.]+)$", name)
            duo = by_nn.get((f"mp_duo_retrain_B{b.group(1)}", n)) if b and not name.startswith("mp_duo") else None
            t16 = by_nn.get((twin16(name), n))
            vs = ["{1}/{2}, p={3:.3g}".format(*mcnemar(c, o)) if o else "" for o in (duo, t16)]
            out.append(f"| {name} | {n} | {acc(c):.3f} | {acc(f_):.3f} | " + "{1}/{2}, p={3:.3g}".format(*mcnemar(c, f_))
                       + f" | {vs[0]} | {vs[1]} | {np.mean([r.get('kv_fraction', 1.0) for r in rows]):.3f} |")  # fmt: skip
        out.append("")

    # ---------------- VNBench ordering subset (10 per ord task)
    ord_full = by_id(load(R / "vnbench/7b_full_ord_f64.jsonl"))
    ord_files = sorted(R.glob("vnbench/*_ord_f64.jsonl"))
    if ord_files:
        out += ["## VNBench ordering, 30-question subset (10 per ord task, 64 frames)", "",
                "| config | n | acc | ord_edit1 | ord_insert1 | ord_insert2 | vs full (b/c, p) | KV frac |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for f in ord_files:
            rows = load(f)
            c = by_id(rows)
            per = [acc({r["id"]: correct(r) for r in rows if r["type"] == t}) for t in ("ord_edit1", "ord_insert1", "ord_insert2")]
            vs = "" if f.stem.startswith("7b_full") or not ord_full else "{1}/{2}, p={3:.3g}".format(*mcnemar(c, ord_full))
            out.append(f"| {f.stem} | {len(rows)} | {acc(c):.3f} | " + " | ".join(f"{a:.2f}" for a in per)
                       + f" | {vs} | {np.mean([r.get('kv_fraction', 1.0) for r in rows]):.3f} |")  # fmt: skip
        out.append("")

    ord60_table(out)

    # ---------------- NIAH by length
    full_n = load(FULL_NIAH)
    if full_n:
        fn = by_id(full_n)
        lengths = sorted({r["length"] for r in full_n})
        out += ["## NIAH (RULER-style; 3 tasks x 10 depths per length)", "",
                "| config | n | " + " | ".join(str(L) for L in lengths) + " | all | vs full (b/c, p) | KV frac |",
                "|---|---|" + "---|" * len(lengths) + "---|---|---|"]  # fmt: skip
        olds = [R / f"niah/7b_{g}_s{s_}.jsonl" for g in ("textgates", "videogates_run2") for s_ in (0.75, 0.5)]
        for f in [FULL_NIAH] + olds + sorted(R.glob("niah/mp_*.jsonl")):
            rows = load(f)
            if not rows or "smoke" in f.name:
                continue
            m = re.search(r"_s([0-9.]+)$", f.stem)
            if m:  # old DuoAttention run: B from actual token counts
                for r in rows:
                    r["kv_fraction"] = sparsity_to_budget(float(m.group(1)), r["tokens"])
            c = by_id(rows)
            per = [acc({r["id"]: correct(r) for r in rows if r["length"] == L}) for L in lengths]
            vs = "" if f == FULL_NIAH else "{1}/{2}, p={3:.3g}".format(*mcnemar(c, fn))
            kv = np.mean([r.get("kv_fraction", 1.0) for r in rows])
            out.append(f"| {f.stem} | {len(rows)} | " + " | ".join(f"{a:.2f}" for a in per) + f" | {acc(c):.3f} | {vs} | {kv:.3f} |")
        out.append("")

    # ---------------- NExT-QA
    nx = sorted(R.glob("nextqa/*_f32.jsonl"))
    if nx:
        ref = {f.stem: by_id(load(f)) for f in nx}
        full_key = next((k for k in ref if k.startswith("7b_full")), None)
        out += ["## NExT-QA (fixed 100-question subset, 32 frames)", "", "| config | n | acc | vs full (b/c, p) | KV frac |", "|---|---|---|---|---|"]
        for f in nx:
            rows = load(f)
            c = ref[f.stem]
            vs = "" if not full_key or f.stem == full_key else "{1}/{2}, p={3:.3g}".format(*mcnemar(c, ref[full_key]))
            out.append(f"| {f.stem} | {len(rows)} | {acc(c):.3f} | {vs} | {np.mean([r.get('kv_fraction', 1.0) for r in rows]):.3f} |")
        out.append("")

    # ---------------- Efficiency
    eff = [r for r in load(MP / "efficiency.jsonl") if not r.get("warmup")]
    if eff:
        g = defaultdict(list)
        for r in eff:
            g[(r["config"], r["chunk"])].append(r)
        out += ["## Measured efficiency (7B, 64 frames; warmup prompt excluded)", "",
                "Medians over the n timed prompts per row.", "",
                "| config | prefill | n | prefill s | decode ms/token | peak GiB | KV MiB after prefill (measured / analytic) | after decode (measured / analytic) |",
                "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for (cfg, ch), rs in sorted(g.items()):
            m = lambda k: np.median([r.get(k, np.nan) for r in rs])
            out.append(f"| {cfg} | {rs[0].get('prefill', ch or 'single pass')} | {len(rs)} | {m('prefill_s'):.1f} | {m('decode_ms_per_token'):.1f} | {m('peak_gib'):.2f} "
                       f"| {m('kv_mib_after_prefill'):.1f} / {m('kv_mib_analytic_after_prefill'):.1f} | {m('kv_mib_after_decode'):.1f} / {m('kv_mib_analytic_after_decode'):.1f} |")  # fmt: skip
        out += ["", "Peak memory is only comparable between rows with the same prefill mode: the bounded C cache prefills in a single pass "
                "(segments must be complete), so compare it with full/DuoAttention single-pass rows, not chunked ones. "
                "Analytic KV counts S/C heads as sink + W (the window one decode step attends); the bounded cache holds sink + W - 1 "
                "between steps. R heads grow with decoded tokens.", ""]  # fmt: skip

    # ---------------- Training dynamics, training data, D analysis
    fig4_training(plt, out)
    training_data_table(out, ids60)
    d_analysis(plt, out, ids60)
    d_ablation(out, ids60, merged)

    # ---------------- Analytic KV per policy
    out += ["## Analytic KV per head (7B: 28 layers x 4 KV heads, fp16, head_dim 128)", "",
            "| policy | tokens at 16 / 32 / 64 frames | MiB per head at 64 frames |", "|---|---|---|"]  # fmt: skip
    pol_rows = [("R", lambda F: F * 196 + 76)]
    for w in (128, 256, 512):
        pol_rows.append((f"S{w}", lambda F, w=w: 64 + w))
    for w in (128, 256):
        pol_rows += [(f"C{w}:global", lambda F, w=w: 64 + w + 1), (f"C{w}:4frames", lambda F, w=w: 64 + w + -(-F // 4)),
                     (f"C{w}:frame", lambda F, w=w: 64 + w + F)]  # fmt: skip
        pol_rows += [(f"D{w}:k{k}", lambda F, w=w, k=k: 64 + w + k * F) for k in (1, 4)]
    pol_rows.append(("C256:quad", lambda F: 64 + 256 + 4 * F))
    for name, f in pol_rows:
        out.append(f"| {name} | {f(16)} / {f(32)} / {f(64)} | {f(64) * KV_BYTES_PER_TOKEN_HEAD / 2**20:.3f} |")
    (MP / "tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {MP / 'tables.md'} and {FIG}")


if __name__ == "__main__":
    main()
