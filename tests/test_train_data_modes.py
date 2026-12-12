"""--data mixed|text|video in videoqa/train_gates_multipolicy.py: a tiny stub
run (random 2-layer LM, synthetic samples) compared with the efa7e67 script (pre --data)."""

import importlib.util
import subprocess
import types
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from tests.duo_reference import config
from videoqa import train_gates as tg

ROOT = Path(__file__).parents[1]
VT = 150


def load_module(src, name):
    spec = importlib.util.spec_from_file_location(name, src)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def stub_run(M, monkeypatch, out, run, extra):
    """Train with stubbed model/data; returns (draw log, final gates)."""
    from mlx_vlm.models.qwen2.language import LanguageModel

    mx.random.seed(0)
    lm = LanguageModel(config(28, 4, 8, layers=2, vocab=200))
    mx.eval(lm.parameters())
    model = types.SimpleNamespace(language_model=lm, config=types.SimpleNamespace(video_token_index=VT))
    draws = []

    def video_samples(rows, f, seed=0):
        def make(model, processor):
            def sample(k):
                draws.append(("video", k, f))
                rng = np.random.default_rng(1000 + k)
                ids = [1] * 14 + [VT] * (2 * 196 + 1) + [2] + [int(x) for x in rng.integers(3, 100, 20)]
                return mx.array([ids]), None, 21

            return sample

        return make

    def text_samples(processor, lo, hi):
        def sample(k):
            draws.append(("text", k))
            rng = np.random.default_rng(k)
            return mx.array([[int(x) for x in rng.integers(3, 100, 120)]]), None, 30

        return sample

    monkeypatch.setattr(tg, "training_rows", lambda ds: [{"id": i} for i in range(7)])
    monkeypatch.setattr(tg, "video_samples", video_samples)
    monkeypatch.setattr(M, "text_samples", text_samples)
    monkeypatch.setattr(M, "check_split_disjoint", lambda rows: (7, 3))
    monkeypatch.setattr(M, "load", lambda path: (model, None))
    args = M.build_parser().parse_args(
        ["--policies", "exp1", "--run-name", run, "--out-dir", str(out), "--steps", "6", "--model", "stub"] + extra
    )
    M.train(args)
    return draws, mx.load(str(Path(out) / run / "gates_final.safetensors"))


@pytest.fixture(scope="module")
def old_script(tmp_path_factory):
    r = subprocess.run(["git", "show", "efa7e67:videoqa/train_gates_multipolicy.py"], cwd=ROOT,
                       capture_output=True, text=True)  # fmt: skip
    if r.returncode != 0:
        pytest.skip("needs full git history (commit efa7e67)")
    src = r.stdout
    p = tmp_path_factory.mktemp("old") / "train_gates_multipolicy_d09e3e4.py"
    p.write_text(src)
    return p


def test_mixed_identical_to_d09e3e4(tmp_path, monkeypatch, old_script):
    old = load_module(old_script, "tgm_old")
    new = load_module(ROOT / "videoqa/train_gates_multipolicy.py", "tgm_new")
    d_old, g_old = stub_run(old, monkeypatch, tmp_path / "a", "r", [])
    d_new, g_new = stub_run(new, monkeypatch, tmp_path / "b", "r", ["--data", "mixed"])
    assert d_old == d_new and [d[0] for d in d_new] == ["video", "text"] * 3
    assert set(g_old) == set(g_new)
    for k in g_old:
        assert np.array_equal(np.array(g_old[k]), np.array(g_new[k])), k


@pytest.mark.parametrize("kind", ["text", "video"])
def test_single_kind_runs(tmp_path, monkeypatch, kind):
    M = load_module(ROOT / "videoqa/train_gates_multipolicy.py", "tgm_new_" + kind)
    d_mixed, _ = stub_run(M, monkeypatch, tmp_path / "m", "r", ["--steps", "12"])
    d_one, _ = stub_run(M, monkeypatch, tmp_path / "o", "r", ["--data", kind])
    assert all(d[0] == kind for d in d_one) and len(d_one) == 6
    # the same draws, in the same order, as the mixed run's samples of that kind
    assert d_one == [d for d in d_mixed if d[0] == kind]


def test_hash_rule(tmp_path):
    M = load_module(ROOT / "videoqa/train_gates_multipolicy.py", "tgm_hash")
    old = load_module(ROOT / "videoqa/train_gates_multipolicy.py", "tgm_hash2")
    base = ["--run-name", "x"]
    h_default = M.config_hash(M.build_parser().parse_args(base))
    h_mixed = M.config_hash(M.build_parser().parse_args(base + ["--data", "mixed"]))
    assert h_default == h_mixed
    # unchanged from the d09e3e4 hash definition (no 'data' key)
    a = old.build_parser().parse_args(base)
    del a.data
    assert old.config_hash(a) == h_default
    hs = {M.config_hash(M.build_parser().parse_args(base + ["--data", d])) for d in ("text", "video")}
    assert len(hs) == 2 and h_default not in hs


def test_health_single_kind():
    from mlx_vlm.models.qwen2.duoattention.multipolicy import GateSpec, parse_policies
    from videoqa.train_gates_multipolicy import health_report

    spec = GateSpec(parse_policies("R,S256,C256:frame"))
    params = spec.init(4, 2, mx.full((4, 2), 0.5))
    trace = [{"step": i, "kind": "text", "distill": 1.0, "finite": True} for i in range(21)]
    r = health_report(trace, spec, params, 0.5, 20)
    assert r["healthy"] and np.isnan(r["distill_ratio_video"]) and r["distill_ratio_text"] == 1.0
    assert any("no video steps" in n for n in r["notes"])
