"""Hard per-head policy assignment at a KV budget from trained multi-policy
gates (results/multipolicy/<run>/probs.json), for videoqa.inference --assignment.

  python -m videoqa.assign_multipolicy results/multipolicy/exp1_3types --budget 0.25
  # ablation: restrict to a subset of the run's policies
  python -m videoqa.assign_multipolicy RUN --budget 0.25 --allowed R,S256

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
    hard_assignment,
    parse_policies,
)


def make_assignment(run_dir, budget, allowed=None, tag=None, out=None):
    run_dir = Path(run_dir)
    probs = json.loads((run_dir / "probs.json").read_text())
    policies = parse_policies(probs["policies"])
    spec = GateSpec(policies)
    allowed_list = allowed.split(",") if isinstance(allowed, str) else allowed
    names, frac = hard_assignment(spec, probs["p_type"], probs["p_param"], budget, allowed_list)
    counts = Counter(n for row in names for n in row)
    result = {
        "run": str(run_dir),
        "budget": budget,
        "kv_fraction": frac,
        "eval_frames": EVAL_FRAMES,
        "eval_tokens": EVAL_TOKENS,
        "policies": [p.name for p in policies],
        "allowed": allowed_list,
        "counts": dict(counts),
        "assignment": names,
        "types": probs["types"],
        "options": probs["options"],
        "tau": probs["tau"],
        "p_type": probs["p_type"],
        "p_param": probs["p_param"],
    }
    name = f"assign_B{budget:g}" + (f"_{tag}" if tag else "") + ".json"
    out = Path(out) if out else run_dir / name
    out.write_text(json.dumps(result))
    print(f"{out}: kv fraction {frac:.4f} counts {dict(counts)}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--budget", type=float, required=True, help="fraction of full KV, e.g. 0.25")
    p.add_argument("--allowed", default=None, help="comma-separated policy subset (ablations)")
    p.add_argument("--tag", default=None, help="suffix for the output name")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    make_assignment(a.run_dir, a.budget, a.allowed, a.tag, a.out)
