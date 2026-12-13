import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sync_results", ROOT / "results/multipolicy/sync_results.py")
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)


def test_paths_become_relative():
    row = {"run_args": {"model": "/Users/a/models/llava-ov-7b-4bit",
                        "assignment": "/Users/b/x y/repo/results/multipolicy/exp1/assign_B0.25.json",
                        "assignment_sha": "abc"}, "pred": "A", "note": "/tmp/scratch/out.txt"}
    out = sync.clean(row)
    assert out["run_args"]["model"] == "models/llava-ov-7b-4bit"
    assert out["run_args"]["assignment"] == "results/multipolicy/exp1/assign_B0.25.json"
    assert out["run_args"]["assignment_sha"] == "abc"
    assert out["note"] == "out.txt" and out["pred"] == "A"


def test_sync_copies_and_strips(tmp_path, monkeypatch):
    rt = tmp_path / "run" / "results"
    (rt / "vnbench").mkdir(parents=True)
    (rt / "niah").mkdir()
    run = rt / "multipolicy" / "exp1"
    run.mkdir(parents=True)
    (rt / "vnbench/mp_exp1_B0.25_f64.jsonl").write_text(json.dumps({"id": 1, "run_args": {"model": "/Users/a/models/m"}}) + "\n")
    (rt / "vnbench/check_x_f64.jsonl").write_text("{}\n")
    (run / "probs.json").write_text('{"p": 1}')
    (run / "config.json").write_text(json.dumps({"frames": 32, "init_gates": "/Users/a/g.npy"}))
    (run / "checkpoint.safetensors").write_text("x")
    repo = tmp_path / "repo" / "results"
    monkeypatch.setattr(sync, "REPO_RESULTS", repo)
    monkeypatch.setattr(sync, "RECENT_S", -1)
    monkeypatch.setattr("sys.argv", ["sync", str(tmp_path / "run")])
    sync.main()
    assert json.loads((repo / "vnbench/mp_exp1_B0.25_f64.jsonl").read_text())["run_args"]["model"] == "models/m"
    assert not (repo / "vnbench/check_x_f64.jsonl").exists()
    assert (repo / "multipolicy/exp1/probs.json").read_text() == '{"p": 1}'
    assert json.loads((repo / "multipolicy/exp1/train_info.json").read_text()) == {"frames": 32}
    assert not (repo / "multipolicy/exp1/checkpoint.safetensors").exists()
    assert not (repo / "multipolicy/exp1/config.json").exists()


def test_recent_files_are_skipped_and_leaks_refused(tmp_path, monkeypatch):
    import os
    import pytest
    rt = tmp_path / "run" / "results"
    (rt / "vnbench").mkdir(parents=True)
    (rt / "multipolicy").mkdir()
    old = rt / "vnbench/a_f64.jsonl"
    old.write_text('{"id": 1}\n')
    os.utime(old, (0, 0))
    (rt / "vnbench/b_f64.jsonl").write_text('{"id": 2}\n')
    repo = tmp_path / "repo" / "results"
    monkeypatch.setattr(sync, "REPO_RESULTS", repo)
    monkeypatch.setattr("sys.argv", ["sync", str(tmp_path / "run")])
    sync.main()
    assert (repo / "vnbench/a_f64.jsonl").exists()
    assert not (repo / "vnbench/b_f64.jsonl").exists()
    with pytest.raises(SystemExit):
        sync.check('{"note": "see /Volumes/x/y"}', "f")
