"""Dry run of the prepared (commented) EXP2 block of queue.txt through the
real runner do(): training and evals stubbed, assign / swap for real on a
realistic exp2_4types probs.json (28 x 4 heads, all 12 branches)."""

import importlib.util
import json
import os
import shlex
import subprocess
from pathlib import Path

import mlx.core as mx

from mlx_vlm.models.qwen2.duoattention.multipolicy import GateSpec, parse_policies
from videoqa.train_gates_multipolicy import PRESETS, save_probs

REPO = Path(__file__).parents[1]


def exp2_block():
    lines = (REPO / "results/multipolicy/queue.txt").read_text().splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith("# --- EXP2 block"))
    out = []
    for l in lines[h + 1 :]:
        if l.startswith("# ---"):
            break
        out.append(l[2:])
    return out


def test_exp2_block_dry_run(tmp_path, monkeypatch):
    monkeypatch.setenv("RUN_ROOT", str(tmp_path))
    out = tmp_path / "results/multipolicy"
    out.mkdir(parents=True)
    spec_ = importlib.util.spec_from_file_location("mp_runner_exp2", REPO / "scripts/jobs/multipolicy_runner.py")
    R = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(R)
    block = exp2_block()
    assert [l.split()[0] for l in block] == ["train", "assign", "assign", "vnbench", "vnbench", "niah", "assign", "nextqa", "vnord", "vnbench"]
    evals = []

    def fake_run(cmd, log, poll=None):
        mod = cmd[cmd.index("-m") + 1]
        if mod == "videoqa.train_gates_multipolicy":
            d = out / cmd[cmd.index("--run-name") + 1]
            d.mkdir(parents=True, exist_ok=True)
            spec = GateSpec(parse_policies(PRESETS[cmd[cmd.index("--policies") + 1]]))
            mx.random.seed(3)
            params = spec.init(28, 4, mx.random.uniform(shape=(28, 4)))
            params = {k: v + 2 * mx.random.normal(v.shape) for k, v in params.items()}
            save_probs(d / "probs.json", spec, params, 0.1)
            (d / "log.txt").write_text("done: stub\n")
            return 0
        if mod in ("videoqa.inference", "textqa.inference"):
            evals.append(cmd)
            name = cmd[cmd.index("--name") + 1]
            if mod == "textqa.inference":
                f = tmp_path / f"results/niah/{name}.jsonl"
                rows = [{"id": i, "score": 1.0} for i in range(90)]
            else:
                ds = cmd[cmd.index("--dataset") + 1]
                fr = cmd[len(cmd) - 1 - cmd[::-1].index("--frames") + 1] if "--frames" in cmd else {"vnbench": "64", "nextqa": "32"}[ds]
                f = tmp_path / f"results/{ds}/{name}_f{fr}.jsonl"
                rows = [{"id": i, "pred": "A", "gt": "A"} for i in range(150)]
            assert Path(cmd[cmd.index("--assignment") + 1]).exists()
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("".join(json.dumps(r) + "\n" for r in rows))
            return 0
        env = dict(os.environ, PYTHONPATH=str(REPO / "mlx_vlm"), HF_HUB_OFFLINE="1")
        return subprocess.run(cmd, cwd=REPO, env=env).returncode  # assign / swap for real

    monkeypatch.setattr(R, "run", fake_run)
    monkeypatch.setattr(R, "wait_gpu", lambda: None)
    for line in block:
        assert R.do(line), line

    d = out / "exp2_4types"
    a25, a50, a32 = (json.loads((d / f).read_text()) for f in ("assign_B0.25.json", "assign_B0.5.json", "assign_B0.25_f32.json"))
    assert len(a25["policies"]) == 12 and len(a25["assignment"]) == 28
    assert a25["kv_fraction"] <= 0.25 and a50["kv_fraction"] <= 0.5
    # 32-frame length sweep: the same R heads, every non-R head keeps its policy, costs at 32 frames
    r = lambda a: {(l, h) for l, row in enumerate(a["assignment"]) for h, n in enumerate(row) if n == "R"}
    assert r(a32) == r(a25)
    assert all(x == y for ra, rb in zip(a25["assignment"], a32["assignment"]) for x, y in zip(ra, rb))
    by = {p.name: p for p in parse_policies(a25["policies"])}
    total32 = 32 * 196 + 76
    expect = sum(by[n].kv_tokens(32, total32) for row in a32["assignment"] for n in row) / (112 * total32)
    assert abs(a32["kv_fraction"] - expect) < 1e-6
    assert by["S512"].kv_tokens(32, total32) == 576 and by["D128:k1"].kv_tokens(32, total32) == 64 + 128 + 32
    # eval command lines as the runner builds them
    ext = next(c for c in evals if "mp_exp2_4types_B0.25_ext100" in c)
    assert ext[-4:] == ["--subset", "100", "--exclude-subset", "60"]
    nx = next(c for c in evals if c[c.index("--name") + 1] == "mp_exp2_4types_B0.25" and "nextqa" in c)
    assert nx[nx.index("--assignment") + 1].endswith("assign_B0.25_f32.json")
    assert shlex.join(ext)  # printable
