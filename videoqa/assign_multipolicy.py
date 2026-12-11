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
from collections import Counter
from pathlib import Path

from mlx_vlm.models.qwen2.duoattention.multipolicy import (
    EVAL_FRAMES,
    EVAL_TOKENS,
    GateSpec,
    Policy,
    hard_assignment,
    parse_policies,
)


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
    counts, type_counts = summarize(names)
    res.update(policies=[p.name for p in new], assignment=names, counts=counts, type_counts=type_counts,
               kv_fraction=kv_fraction(names, new, src.get("eval_frames", EVAL_FRAMES), src.get("eval_tokens", EVAL_TOKENS)), swapped_from=str(assign_path), swap_c=grouping)
    out = Path(out) if out else Path(assign_path).with_name(Path(assign_path).stem + f"_swapC{grouping}.json")
    out.write_text(json.dumps(res))
    print(f"{out}: kv fraction {res['kv_fraction']:.4f} counts {counts} types {type_counts}")
    return out


def eval_tokens(frames):
    """Prompt length at `frames` frames: frames x 196 + newline + ~75 text tokens."""
    return EVAL_TOKENS - EVAL_FRAMES * 196 + frames * 196


def make_assignment(run_dir, budget, allowed=None, tag=None, out=None, frames=EVAL_FRAMES):
    run_dir = Path(run_dir)
    total = eval_tokens(frames)
    probs = json.loads((run_dir / "probs.json").read_text())
    policies = parse_policies(probs["policies"])
    spec = GateSpec(policies)
    allowed_list = allowed.split(",") if isinstance(allowed, str) else allowed
    names, frac = hard_assignment(spec, probs["p_type"], probs["p_param"], budget, allowed_list, frames, total)
    counts, type_counts = summarize(names)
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
    }
    name = f"assign_B{budget:g}" + (f"_f{frames}" if frames != EVAL_FRAMES else "") + (f"_{tag}" if tag else "") + ".json"
    out = Path(out) if out else run_dir / name
    out.write_text(json.dumps(result))
    print(f"{out}: kv fraction {frac:.4f} counts {counts} types {type_counts}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", nargs="?", help="run folder, or with --swap-c an assignment json")
    p.add_argument("--budget", type=float, default=None, help="fraction of full KV, e.g. 0.25")
    p.add_argument("--swap-c", default=None, help="rewrite an assignment json: every C head uses this grouping")
    p.add_argument("--allowed", default=None, help="comma-separated policy subset (ablations)")
    p.add_argument("--tag", default=None, help="suffix for the output name")
    p.add_argument("--out", default=None)
    p.add_argument("--frames", type=int, default=EVAL_FRAMES, help="frame count whose token costs define the budget")
    p.add_argument("--sparsity-to-budget", type=float, nargs="+", default=None, metavar="S",
                   help="just print the budget B of old DuoAttention runs at these sparsities (7B, --frames)")
    a = p.parse_args()
    if a.sparsity_to_budget:
        from mlx_vlm.models.qwen2.duoattention.multipolicy import sparsity_to_budget

        for s in a.sparsity_to_budget:
            print(f"sparsity {s:g} -> B = {sparsity_to_budget(s, n_frames=a.frames):.4f} at {a.frames} frames")
        raise SystemExit
    if a.swap_c:
        swap_c(a.run_dir, a.swap_c, a.out)
        raise SystemExit
    if a.budget is None:
        p.error("--budget is required")
    make_assignment(a.run_dir, a.budget, a.allowed, a.tag, a.out, a.frames)
