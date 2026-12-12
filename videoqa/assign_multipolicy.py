"""Hard per-head policy assignment at a KV budget from trained multi-policy
gates (results/multipolicy/<run>/probs.json), for videoqa.inference --assignment.

  python -m videoqa.assign_multipolicy results/multipolicy/exp1_3types --budget 0.25
  # ablation: restrict to a subset of the run's policies
  python -m videoqa.assign_multipolicy RUN --budget 0.25 --allowed R,S256
  # same heads, every C head switched to another grouping (no retraining)
  python -m videoqa.assign_multipolicy RUN/assign_B0.25.json --swap-c global

R goes to the heads with the highest p_R while total KV <= budget x full KV
(costs at 64 frames, ~12.6k tokens); the others take argmax over the non-R
types, then argmax over that type's options. Writes
<run>/assign_B<budget>[_<tag>].json with both gate levels per head.
"""

import argparse
import json

import numpy as np
from collections import Counter
from pathlib import Path

from mlx_vlm.models.qwen2.duoattention.multipolicy import (
    EVAL_FRAMES,
    EVAL_TOKENS,
    GateSpec,
    Policy,
    hard_assignment,
    log_weights_from_probs,
    parse_policies,
    parse_policy,
)


def log_w_of(spec, probs, name="probs"):
    """Tie-free log branch weights from the logits when the file has them."""
    if "log_w_tau1" in probs:
        return np.array(probs["log_w_tau1"])
    print(f"WARNING: {name} has no log_w_tau1; ranking from saved probabilities (saturated heads tie)")
    return log_weights_from_probs(spec, probs["p_type"], probs["p_param"])


def type_probs_tau1(spec, log_w):
    """p_type at tau = 1, (L, Hkv, T), from the log branch weights."""
    lw = np.array(log_w)
    cols = [np.exp(lw[..., spec.options[t]]).sum(-1) for t in spec.types]
    return np.stack(cols, -1)


def summarize(names):
    """Counts per policy and per type (S vs C matters: their KV cost is
    nearly identical, so the learned choice is effectively R vs C)."""
    flat = [n for row in names for n in row]
    return dict(Counter(flat)), dict(Counter(n[0] for n in flat))


def kv_fraction(names, policies, n_frames=EVAL_FRAMES, total=EVAL_TOKENS):
    by = {p.name: p for p in policies}
    flat = [n for row in names for n in row]
    return sum(by[n].kv_tokens(n_frames, total) for n in flat) / (len(flat) * total)


def swap_c(assign_path, grouping, out=None):
    """Same heads, but every C head uses `grouping` (no retraining)."""
    src = json.loads(Path(assign_path).read_text())
    old = parse_policies(src["policies"])
    new = [Policy("C", p.window, grouping) if p.kind == "C" else p for p in old]
    new = list(dict.fromkeys(new))
    rename = {o.name: n.name for o, n in zip(old, [Policy("C", p.window, grouping) if p.kind == "C" else p for p in old])}
    names = [[rename[n] for n in row] for row in src["assignment"]]
    res = dict(src)
    # The gate weights refer to the source policy list; drop them so nothing
    # indexes them with the new (deduplicated) list. p_type / margins stay
    # valid (same types).
    res.pop("log_w_tau1", None)
    res.pop("p_param", None)
    counts, type_counts = summarize(names)
    res.update(policies=[p.name for p in new], assignment=names, counts=counts, type_counts=type_counts,
               kv_fraction=kv_fraction(names, new, src.get("eval_frames", EVAL_FRAMES), src.get("eval_tokens", EVAL_TOKENS)), swapped_from=str(assign_path), swap_c=grouping)
    out = Path(out) if out else Path(assign_path).with_name(Path(assign_path).stem + f"_swapC{grouping}.json")
    out.write_text(json.dumps(res))
    print(f"{out}: kv fraction {res['kv_fraction']:.4f} counts {counts} types {type_counts}")
    return out


def swap_policies(assign_path, mapping, out=None, tag=None):
    """Same heads, every head with policy FROM now uses TO (no retraining):
    mapping {FROM: TO} of policy names, e.g. {"D256:k4": "D256:k4:random"}
    (selection controls), {"D256:k4": "C256:frame"} (D heads -> C64 at 64
    frames), {"C256:frame": "D256:k4"}, {"D256:k4": "D256:k1"}."""
    src = json.loads(Path(assign_path).read_text())
    old = parse_policies(src["policies"])
    by = {p.name: p for p in old}
    mapping = {parse_policy(a).name: parse_policy(b) for a, b in mapping.items()}
    missing = set(mapping) - set(by)
    if missing:
        raise ValueError(f"{sorted(missing)} not in {sorted(by)}")
    new = list(dict.fromkeys(mapping.get(p.name, p) for p in old))
    names = [[mapping[n].name if n in mapping else n for n in row] for row in src["assignment"]]
    res = dict(src)
    for k in ("log_w_tau1", "p_param", "p_type", "types", "options", "r_margin_tau1"):
        res.pop(k, None)  # refer to the source policy list
    counts, type_counts = summarize(names)
    frames, total = src.get("eval_frames", EVAL_FRAMES), src.get("eval_tokens", EVAL_TOKENS)
    res.update(policies=[p.name for p in new], assignment=names, counts=counts, type_counts=type_counts,
               kv_fraction=kv_fraction(names, new, frames, total), swapped_from=str(assign_path),
               swap={a: b.name for a, b in mapping.items()})  # fmt: skip
    if tag is None:
        tag = "_".join(f"{a}-{b.name}" for a, b in mapping.items()).replace(":", "")
    out = Path(out) if out else Path(assign_path).with_name(Path(assign_path).stem + f"_swap{tag}.json")
    out.write_text(json.dumps(res))
    print(f"{out}: kv fraction {res['kv_fraction']:.4f} counts {counts} types {type_counts}")
    return out


def swap_d_select(assign_path, select, out=None):
    """Every D head keeps W, k_f and sim but uses selection `select`
    (random / reversed / uniform / novelty): eval-only controls."""
    src = json.loads(Path(assign_path).read_text())
    mapping = {}
    for p in parse_policies(src["policies"]):
        if p.kind == "D":
            mapping[p.name] = Policy("D", p.window, k_f=p.k_f, sim=p.sim, select=select).name
    if not mapping:
        raise ValueError(f"no D policy in {assign_path}")
    return swap_policies(assign_path, mapping, out, tag=f"D{select}")


def eval_tokens(frames):
    """Prompt length at `frames` frames: frames x 196 + newline + ~75 text tokens."""
    return EVAL_TOKENS - EVAL_FRAMES * 196 + frames * 196


def from_init(gates_path, policies, run_dir):
    """probs.json for the untrained warm start (tau = 1), so the init-only
    baseline goes through exactly the same hardening as the trained runs."""
    import mlx.core as mx

    pols = parse_policies(policies)
    spec = GateSpec(pols)
    g = mx.load(gates_path)
    params = spec.init(g.shape[0], g.shape[1], g)
    p_type, p_param = spec.probs(params, 1.0)
    log_w = spec.log_weights(params, 1.0).tolist()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "probs.json").write_text(json.dumps({
        "tau": 1.0, "policies": [p.name for p in pols], "types": spec.types,
        "options": {t: [pols[i].name for i in idx] for t, idx in spec.options.items()},
        "p_type": p_type.tolist(), "p_param": {t: v.tolist() for t, v in p_param.items()},
        "init_gates": str(gates_path), "log_w_tau1": log_w,
    }))  # fmt: skip
    print(f"wrote {run_dir / 'probs.json'} from {gates_path}")


def margins(spec, log_w):
    """Per head p(C) - p(S) of the type gate at tau = 1, from the logits, so
    it is comparable across runs (None without both types)."""
    t = spec.types
    if "C" not in t or "S" not in t:
        return None
    pt = type_probs_tau1(spec, log_w)
    return np.round(pt[..., t.index("C")] - pt[..., t.index("S")], 4).tolist()


def make_assignment(run_dir, budget, allowed=None, tag=None, out=None, frames=EVAL_FRAMES, r_heads_from=None):
    run_dir = Path(run_dir)
    total = eval_tokens(frames)
    probs = json.loads((run_dir / "probs.json").read_text())
    policies = parse_policies(probs["policies"])
    spec = GateSpec(policies)
    allowed_list = allowed.split(",") if isinstance(allowed, str) else allowed
    lw = log_w_of(spec, probs)
    r_heads = None
    if r_heads_from:  # same R heads as another assignment (e.g. 64 frames), at this length
        src = json.loads(Path(r_heads_from).read_text())
        r_heads = [(l, h) for l, row in enumerate(src["assignment"]) for h, n in enumerate(row) if n == "R"]
        budget = src["budget"]
    names, frac = hard_assignment(spec, lw, budget, allowed_list, frames, total, r_heads=r_heads)
    counts, type_counts = summarize(names)
    stability = None
    mid = sorted(run_dir.glob("probs_step*.json"))
    if mid and r_heads is None:  # S<->C (and R) stability vs the earlier checkpoint
        pm = json.loads(mid[0].read_text())
        n2, _ = hard_assignment(spec, log_w_of(spec, pm, mid[0].name), budget, allowed_list, frames, total)
        pairs = [(a[0], b[0]) for ra, rb in zip(n2, names) for a, b in zip(ra, rb)]
        stability = {
            "compared_to": mid[0].name,
            "s_c_flips": sum(1 for a, b in pairs if {a, b} == {"S", "C"}),
            "r_changes": sum(1 for a, b in pairs if (a == "R") != (b == "R")),
            "same": sum(1 for a, b in pairs if a == b),
            "total": len(pairs),
        }  # fmt: skip
    result = {
        "run": str(run_dir),
        "budget": budget,
        "kv_fraction": frac,
        "eval_frames": frames,
        "eval_tokens": total,
        "policies": [p.name for p in policies],
        "allowed": allowed_list,
        "counts": counts,
        "type_counts": type_counts,
        "assignment": names,
        "types": probs["types"],
        "options": probs["options"],
        "tau": probs["tau"],
        "p_type": probs["p_type"],
        "p_param": probs["p_param"],
        "margin_C_minus_S": margins(spec, lw),
        "log_w_tau1": lw.tolist(),
        "r_heads_from": str(r_heads_from) if r_heads_from else None,
        "stability": stability,
    }
    name = f"assign_B{budget:g}" + (f"_f{frames}" if frames != EVAL_FRAMES else "") + (f"_{tag}" if tag else "") + ".json"
    out = Path(out) if out else run_dir / name
    out.write_text(json.dumps(result))
    m = margins(spec, lw)
    ind = ""
    if m is not None:
        flat = [x for l, row in enumerate(m) for h, x in enumerate(row) if names[l][h][0] != "R"]
        ind = f" | non-R heads with |p(C)-p(S)| < 0.1 (indifferent): {sum(abs(x) < 0.1 for x in flat)}/{len(flat)}"
    print(f"{out}: kv fraction {frac:.4f} counts {counts} types {type_counts}{ind}"
          + (f" | vs {stability['compared_to']}: {stability['s_c_flips']} S<->C flips, {stability['r_changes']} R changes" if stability else ""))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", nargs="?", help="run folder, or with --swap-c an assignment json")
    p.add_argument("--budget", type=float, default=None, help="fraction of full KV, e.g. 0.25")
    p.add_argument("--swap-c", default=None, help="rewrite an assignment json: every C head uses this grouping")
    p.add_argument("--swap-d-select", default=None, choices=["novelty", "reversed", "random", "uniform"],
                   help="rewrite an assignment json: every D head uses this selection (eval-only controls)")
    p.add_argument("--swap", default=None, metavar="FROM=TO[,FROM=TO]",
                   help="rewrite an assignment json: heads with policy FROM use TO, e.g. D256:k4=C256:frame")
    p.add_argument("--allowed", default=None, help="comma-separated policy subset (ablations)")
    p.add_argument("--tag", default=None, help="suffix for the output name")
    p.add_argument("--out", default=None)
    p.add_argument("--frames", type=int, default=EVAL_FRAMES, help="frame count whose token costs define the budget")
    p.add_argument("--sparsity-to-budget", type=float, nargs="+", default=None, metavar="S",
                   help="just print the budget B of old DuoAttention runs at these sparsities (7B, --frames)")
    p.add_argument("--r-heads-from", default=None, metavar="JSON", help="reuse that assignment's R heads (and its budget label); with --frames for the length sweep")
    p.add_argument("--from-init", default=None, metavar="GATES", help="write <run_dir>/probs.json from untrained warm-start gates")
    p.add_argument("--policies", default="R,S256", help="with --from-init")
    a = p.parse_args()
    if a.from_init:
        from_init(a.from_init, a.policies, a.run_dir)
        raise SystemExit
    if a.sparsity_to_budget:
        from mlx_vlm.models.qwen2.duoattention.multipolicy import sparsity_to_budget

        for s in a.sparsity_to_budget:
            print(f"sparsity {s:g} -> B = {sparsity_to_budget(s, n_frames=a.frames):.4f} at {a.frames} frames")
        raise SystemExit
    if a.swap_c:
        swap_c(a.run_dir, a.swap_c, a.out)
        raise SystemExit
    if a.swap_d_select:
        swap_d_select(a.run_dir, a.swap_d_select, a.out)
        raise SystemExit
    if a.swap:
        swap_policies(a.run_dir, dict(x.split("=", 1) for x in a.swap.split(",")), a.out)
        raise SystemExit
    if a.budget is None and not a.r_heads_from:
        p.error("--budget is required")
    make_assignment(a.run_dir, a.budget, a.allowed, a.tag, a.out, a.frames, a.r_heads_from)
