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
          "R": "#257de0", "S": "#f47230", "C": "#00b894", "swap": "#f2a600", "swap4": "#7a5195", "D": "#a0522d", "exp1d": "#a0522d", "exp1d_text": "#0097a7", "exp1d_video": "#c2185b", "duo_text": "#8d6e63", "duo_video": "#ff8a65"}  # fmt: skip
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
            keys = {(r.get("run_args", {}).get("assignment_sha"), r.get("run_args", {}).get("model"), r["frames"]) for r in rows}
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
    if name.startswith("mp_exp2"):
        return "exp2"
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


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    out = ["# Multi-policy results (auto-generated by make_figures.py)", ""]
    full_rows = load(FULL_VN)
    ids60 = subset_ids(full_rows) if full_rows else set()
    full60 = {r["id"]: r for r in full_rows if r["id"] in ids60}
    full_tokens = np.mean([r["tokens"] for r in full60.values()]) if full60 else 12620

    # ---------------- VNBench configs
    configs = {}  # label -> dict(rows by id, method, frames, kv_fraction)
    if full60:
        configs["full (7B, f64)"] = dict(rows=full60, method="full", frames=64, kv=1.0)
    for f in sorted(R.glob("vnbench/mp_*_f*.jsonl")) + sorted(R.glob("vnbench/init_meangates_*_f*.jsonl")):
        m = re.match(r"(.+)_f(\d+)\.jsonl", f.name)
        name, frames = m.group(1), int(m.group(2))
        if re.search(r"_ext\d+$", name) or name.endswith("_ord"):  # other question sets: own tables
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
    src = Path("/Users/parker/tinyML-final-project-pooled/results/vnbench") / probe.name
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
        extra_rows = [n for n in ("init_meangates_B0.25",) if n in best]  # shown on its own n
        import sys

        sys.path.insert(0, str(ROOT))
        from videoqa.subsets import nested_subset_ids

        common = nested_subset_ids(full_rows, n_common) if n_common in (60, 100, 150) else None
        out += ["## Headline: VNBench retrieval at 64 frames (B=0.25 runs on shared ids)", "",
                f"Headline B=0.25 runs (duo_retrain, exp1_4types, exp1_3types) on the same {n_common} questions (the largest nested set complete for all of them); init_meangates on its own n. "
                "'own n' = the run's largest complete set (base 60 + ext100 + ext150 merged by id). Paired exact McNemar.", "",
                f"| config | acc (n={n_common}) | full acc (same ids) | vs full (b/c, p) | vs duo B=0.25 (b/c, p) | own n | acc (own n) | KV frac |",
                "|---|---|---|---|---|---|---|---|"]  # fmt: skip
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
            out.append(f"| {name} | {acc(c):.3f} | {acc(f_):.3f} | " + "{1}/{2}, p={3:.3g}".format(*mcnemar(c, f_))
                       + f" | {vs_duo} | {n} | {acc(c_all):.3f} | {np.mean([r.get('kv_fraction', 1.0) for r in rows]):.3f} |")  # fmt: skip
        out.append("")

    out += ["## VNBench, 60-question subset (20 per task, same ids for every row)", "",
            "| config | n | KV frac | KV MiB | acc | " + " | ".join(tasks) + " | vs full (b/c, p) | vs duo same B (b/c, p) |",
            "|---|---|---|---|---|" + "---|" * len(tasks) + "---|---|"]  # fmt: skip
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
        if c["method"] in ("exp1", "exp1d", "exp1d_text", "exp1d_video", "exp2", "swap", "swap4", "init"):
            b = re.search(r"_B([0-9.]+)", c.get("name", ""))
            twin = f"mp_duo_retrain_B{b.group(1)} (f{c['frames']})" if b else None
            if twin in configs:
                n, x, y, p = mcnemar(cc, by_id(configs[twin]["rows"].values()))
                vs_duo = f"{x}/{y}, p={p:.3g}"
        out.append(f"| {label} | {len(rows)} | {c['kv']:.3f} | {kv_mib:.0f} | {acc(cc):.3f} | "
                   + " | ".join(f"{a:.2f}" for a in per_task) + f" | {vs_full} | {vs_duo} |")  # fmt: skip
    out += ["", "b/c = questions only this config got right / only the other got right; exact McNemar p.",
            "KV MiB: measured cache for full / original gates; analytic (what a real cache would hold) for mp_* runs, whose C heads are simulated with masks.", ""]  # fmt: skip

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
        out.append("(matplotlib missing: no figures)")

    # ---------------- Fig 1: accuracy vs KV budget (64 frames)
    if plt and configs:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for meth, lab in (("duo", "DuoAttention retrained (R/S)"), ("exp1", "Exp1 (R/S/C-frame)"), ("exp1d", "Exp1 + D (R/S/C-frame/D-k4)"), ("duo_text", "DuoAttention, text-only training (matched)"), ("duo_video", "DuoAttention, video-only training (matched)"), ("exp1d_text", "Exp1 + D, text-only training"), ("exp1d_video", "Exp1 + D, video-only training"), ("exp2", "Exp2 (R/S/C, W x granularity)"), ("old", "DuoAttention, original video gates"), ("oldtext", "DuoAttention, original text gates"), ("init", "init only: mean of old gates, no training"), ("probe", "training-free probe (pooled p=4)")):
            pts = sorted((c["kv"], acc(by_id(c["rows"].values()))) for c in configs.values() if c["method"] == meth and c["frames"] == 64)
            if pts:
                ax.plot(*zip(*pts), "-o", color=COLORS[meth], lw=2, ms=7, mec="white", mew=1.5, label=lab)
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
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        style(ax)
        fig.tight_layout()
        fig.savefig(FIG / "fig1_acc_vs_kv.png", dpi=150)
        plt.close(fig)

    # ---------------- Fig 2: accuracy vs frames (B = 0.25)
    if plt:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        drawn = False
        for meth, lab in (("duo", "DuoAttention retrained, B=0.25"), ("exp1", "Exp1, B=0.25"), ("exp1d", "Exp1 + D, B=0.25")):
            pts = sorted((c["frames"], acc(by_id(c["rows"].values()))) for c in configs.values()
                         if c["method"] == meth and "_B0.25" in c.get("name", "") and "swap" not in c.get("name", ""))  # fmt: skip
            if pts:
                ax.plot(*zip(*pts), "-o", color=COLORS[meth], lw=2, ms=7, mec="white", mew=1.5, label=lab)
                drawn = True
        if full_c:
            ax.plot([64], [acc(full_c)], "s", color=COLORS["full"], ms=7, label="full attention (64 frames only)")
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
    for run in ("exp1_3types", "exp1_4types", "exp2"):
        aj = MP / run / "assign_B0.25.json"
        if not aj.exists() or not plt:
            continue
        a = json.loads(aj.read_text())
        names = a["assignment"]
        nl, nh = len(names), len(names[0])
        types = a["types"]
        pt = np.array(a["p_type"])
        if "log_w_tau1" in a:  # type probabilities at tau = 1 from the logits (comparable across runs)
            lw = np.exp(np.array(a["log_w_tau1"]))
            pt = np.stack([lw[..., [i for i, n in enumerate(a["policies"]) if n[0] == t]].sum(-1) for t in types], -1)
        code = {"R": 0, "S": 1, "C": 2, "D": 3}
        grid = np.array([[code[n[0]] for n in row] for row in names]).T  # (nh, nl)
        from matplotlib.colors import ListedColormap

        panels = 3 if "C" in a.get("p_param", {}) else 2
        fig, axes = plt.subplots(panels, 1, figsize=(10, 1.4 * nh / 4 * panels + 1.2), sharex=True)
        ax = axes[0]
        ax.imshow(grid, cmap=ListedColormap([COLORS["R"], COLORS["S"], COLORS["C"], COLORS["D"]]), vmin=0, vmax=3, aspect="auto")
        ax.set_yticks(range(nh))
        ax.set_ylabel("KV head", color=TEXT2)
        ax.set_title(f"{run}: learned type at B=0.25 (blue R, orange S, green C, brown D; x = indifferent, |p(C)-p(S)| < 0.1); counts {a.get('type_counts')}", fontsize=10, loc="left")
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
        if panels == 3:
            opts = a["options"]["C"]
            pc = np.array(a["p_param"]["C"]).argmax(-1).T
            from matplotlib import cm

            im = axes[2].imshow(pc, cmap=ListedColormap(cm.viridis(np.linspace(0.1, 0.9, len(opts)))), aspect="auto")
            axes[2].set_title("C option (argmax p_param|C): " + ", ".join(f"{i}={o}" for i, o in enumerate(opts)), fontsize=10, loc="left")
            axes[2].set_yticks(range(nh))
        axes[-1].set_xlabel("layer", color=TEXT2)
        axes[-1].set_xticks(range(0, nl, 2))
        fig.tight_layout()
        fig.savefig(FIG / f"fig3_heads_{run}.png", dpi=150)
        plt.close(fig)
        out += [f"## Learned heads: {run} B=0.25", "", f"type counts {a.get('type_counts')}, kv fraction {a['kv_fraction']:.4f}", ""]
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
                "| config | n | acc | full acc (same ids) | vs full (b/c, p) | KV frac |", "|---|---|---|---|---|---|"]  # fmt: skip
        for name, n, rows in merged:
            c = by_id(rows)
            f_ = {i: fa[i] for i in c}
            out.append(f"| {name} | {n} | {acc(c):.3f} | {acc(f_):.3f} | " + "{1}/{2}, p={3:.3g}".format(*mcnemar(c, f_))
                       + f" | {np.mean([r.get('kv_fraction', 1.0) for r in rows]):.3f} |")  # fmt: skip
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
                "| config | prefill | prompts | prefill s | decode ms/token | peak GiB | KV MiB after prefill (measured / analytic) | after decode (measured / analytic) |",
                "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for (cfg, ch), rs in sorted(g.items()):
            m = lambda k: np.mean([r.get(k, np.nan) for r in rs])
            out.append(f"| {cfg} | {rs[0].get('prefill', ch or 'single pass')} | {len(rs)} | {m('prefill_s'):.1f} | {m('decode_ms_per_token'):.1f} | {m('peak_gib'):.2f} "
                       f"| {m('kv_mib_after_prefill'):.1f} / {m('kv_mib_analytic_after_prefill'):.1f} | {m('kv_mib_after_decode'):.1f} / {m('kv_mib_analytic_after_decode'):.1f} |")  # fmt: skip
        out += ["", "Peak memory is only comparable between rows with the same prefill mode: the bounded C cache prefills in a single pass "
                "(segments must be complete), so compare it with full/DuoAttention single-pass rows, not chunked ones. "
                "Analytic KV counts S/C heads as sink + W (the window one decode step attends); the bounded cache holds sink + W - 1 "
                "between steps. R heads grow with decoded tokens.", ""]  # fmt: skip

    # ---------------- Analytic KV per policy
    out += ["## Analytic KV per head (7B: 28 layers x 4 KV heads, fp16, head_dim 128)", "",
            "| policy | tokens at 16 / 32 / 64 frames | MiB per head at 64 frames |", "|---|---|---|"]  # fmt: skip
    for name, f in (("R", lambda F: F * 196 + 76), ("S256", lambda F: 320), ("C256:global", lambda F: 321),
                    ("C256:4frames", lambda F: 320 + -(-F // 4)), ("C256:frame", lambda F: 320 + F)):  # fmt: skip
        out.append(f"| {name} | {f(16)} / {f(32)} / {f(64)} | {f(64) * KV_BYTES_PER_TOKEN_HEAD / 2**20:.3f} |")
    (MP / "tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"wrote {MP / 'tables.md'} and {FIG}")


if __name__ == "__main__":
    main()
