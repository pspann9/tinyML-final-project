"""make_figures on synthetic result files: training dynamics, training-data
table, D analysis and exp2_4types (12 branches)."""

import importlib.util
import json
import random
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_vlm.models.qwen2.duoattention.multipolicy import GateSpec, parse_policies
from videoqa.assign_multipolicy import make_assignment, swap_d_select, swap_policies
from videoqa.train_gates_multipolicy import PRESETS, save_probs

ROOT = Path(__file__).parents[1]
FULL = ROOT / "results/vnbench/videog_v1_7b_full_f64.jsonl"


def fake_run(mp, run, preset, seed=0):
    """A trained-looking run dir: probs.json from random logits + assign_B0.25.json."""
    d = mp / run
    d.mkdir(parents=True)
    spec = GateSpec(parse_policies(PRESETS[preset]))
    mx.random.seed(seed)
    params = spec.init(28, 4, mx.random.uniform(shape=(28, 4)))
    params = {k: v + 2 * mx.random.normal(v.shape) for k, v in params.items()}
    save_probs(d / "probs.json", spec, params, 0.1)
    (d / "config.json").write_text(json.dumps({"policies": preset}))
    make_assignment(d, 0.25)
    return d / "assign_B0.25.json"


def rows_for(ids, full, kv, seed):
    rng = random.Random(seed)
    return [{**full[i], "pred": full[i]["gt"] if rng.random() < 0.7 else "Z", "kv_fraction": kv,
             "run_args": {"assignment_sha": "x", "model": "m"}} for i in ids]  # fmt: skip


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_make_figures_synthetic(tmp_path):
    spec_ = importlib.util.spec_from_file_location("mf", ROOT / "results/multipolicy/make_figures.py")
    mf = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mf)
    R, MP = tmp_path / "results", tmp_path / "results/multipolicy"
    mf.R, mf.MP, mf.FIG = R, MP, MP / "figures"
    mf.FULL_VN, mf.FULL_NIAH = R / "vnbench/videog_v1_7b_full_f64.jsonl", R / "niah/7b_full.jsonl"
    full_rows = [json.loads(l) for l in FULL.read_text().splitlines()]
    write(mf.FULL_VN, full_rows)
    full = {r["id"]: r for r in full_rows}
    ids60 = sorted(mf.subset_ids(full_rows))

    a4 = fake_run(MP, "exp1_4types", "exp1_4types")
    a12 = fake_run(MP, "exp2_4types", "exp2_4types", seed=1)
    fake_run(MP, "duo_retrain", "duo", seed=2)
    for sel in ("random", "reversed", "uniform"):
        swap_d_select(a4, sel)
    swap_policies(a4, {"D256:k4": "C256:quad"})
    swap_policies(a4, {"D256:k4": "D256:k1"})
    vn = R / "vnbench"
    for i, tag in enumerate(["mp_duo_retrain_B0.25", "mp_exp1_4types_B0.25", "mp_exp2_4types_B0.25",
                             "mp_exp1_4types_textonly_B0.25", "mp_exp1_4types_videoonly_B0.25",
                             "mp_exp1_4types_B0.25_swapDrandom", "mp_exp1_4types_B0.25_swapDreversed",
                             "mp_exp1_4types_B0.25_swapDuniform", "mp_exp1_4types_B0.25_swapD256k4-C256quad",
                             "mp_exp1_4types_B0.25_swapD256k4-D256k1", "7b_textgates_s0.75", "videog_v1_7b_r25"]):  # fmt: skip
        write(vn / f"{tag}_f64.jsonl", rows_for(ids60, full, 0.25, i))
    ordr = [{"id": f"o{i}", "type": "ord_edit1", "gt": "A", "pred": "A" if i % 2 else "B", "kv_fraction": 0.25} for i in range(30)]
    for tag in ("7b_full_ord", "mp_duo_retrain_B0.25_ord", "mp_exp1_4types_B0.25_ord"):
        write(vn / f"{tag}_f64.jsonl", ordr)
    niah = [{"id": f"n{i}", "length": 4096, "score": float(i % 3 > 0), "kv_fraction": 0.25, "tokens": 4096} for i in range(9)]
    for tag in ("7b_full", "mp_duo_retrain_B0.25", "mp_exp1_4types_B0.25", "mp_exp1_4types_textonly_B0.25", "7b_textgates_s0.75"):
        write(R / f"niah/{tag}.jsonl", niah)
    nx = [{"id": f"x{i}", "gt": "A", "pred": "A" if i % 4 else "C", "kv_fraction": 0.25} for i in range(10)]
    for tag in ("7b_full", "mp_duo_retrain_B0.25", "mp_exp1_4types_B0.25"):
        write(R / f"nextqa/{tag}_f32.jsonl", nx)
    # training traces: new-style (health_trace + convergence) and an old log.txt-only run
    for run in ("duo_retrain", "exp1_4types"):
        tr = [{"step": s, "kind": "video" if s % 2 == 0 else "text", "distill": 0.1 / (s + 1), "mem": 0.5 - s / 400,
               "entropy_tau1": 1.0 - s / 300, "finite": True} for s in range(150)]  # fmt: skip
        write(MP / run / "health_trace.jsonl", tr)
        (MP / run / "convergence.json").write_text(json.dumps({"snapshots": [20, 50, 100, 150], "pairs": [
            {"from": a, "to": b, "r_jaccard": 0.8, "non_r_type_changed_frac": 0.1} for a, b in ((20, 50), (50, 100), (100, 150))],
            "entropy_tau1": {"first_half_mean": 0.6, "second_half_mean": 0.55}}))  # fmt: skip
    (MP / "exp1_3types").mkdir()
    (MP / "exp1_3types/log.txt").write_text("".join(
        f"step {s}: {'video' if s % 2 == 0 else 'text'} tokens 3000 n 50 tau 1.0 loss 0.5 distill {0.1 / (s + 1):.4f} mem 0.4 mem2 0.1 | x\n"
        for s in range(20)))  # fmt: skip
    assert len(mf.training_trace(MP / "exp1_3types")) == 20

    mf.main()
    t = (MP / "tables.md").read_text()
    for section in ("## Training convergence", "## Training data", "## Head types per layer: exp1_4types",
                    "## Head types per layer: exp2_4types", "## D controls", "## Learned heads: exp2_4types",
                    "## Headline"):  # fmt: skip
        assert section in t, section
    d_ctrl = t.split("## D controls")[1].split("\n## ")[0]
    for lab in ("swapDrandom", "swapDreversed", "swapDuniform", "swapD256k4-C256quad", "swapD256k4-D256k1"):
        assert f"| {lab} |" in d_ctrl, lab
    td = t.split("## Training data")[1].split("\n## ")[0]
    assert "exp1_4types, text-only" in td and "original DuoAttention text gates" in td
    assert "duo, text-only" not in td  # no files -> no row
    a = json.loads(a12.read_text())
    assert len(a["policies"]) == 12
    learned = t.split("## Learned heads: exp2_4types")[1].split("\n## ")[0]
    assert "policy counts" in learned
    assert "| D128:k1 |" in t and "| S512 |" in t  # analytic KV rows
    assert "mp_exp2_4types_B0.25" in t.split("## Headline")[1].split("\n## ")[0]
    layers = t.split("## Head types per layer: exp1_4types")[1].split("\n\n")[1].splitlines()
    assert len(layers) == 2 + 28 and all(sum(map(int, l.strip("|").split("|")[1:])) == 4 for l in layers[2:])


def test_d_controls_vs_parent(tmp_path):
    spec_ = importlib.util.spec_from_file_location("mf2", ROOT / "results/multipolicy/make_figures.py")
    mf = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mf)
    mf.R, mf.MP = tmp_path / "results", tmp_path / "results/multipolicy"
    ids = [f"q{i}" for i in range(10)]

    def rows(correct_ids, kv=0.25):
        return [{"id": i, "type": "ret_edit1", "gt": "A", "pred": "A" if i in correct_ids else "B", "kv_fraction": kv} for i in ids]

    vn = mf.R / "vnbench"
    pre = "mp_exp1_4types_B0.25_"
    write(vn / f"{pre[:-1]}_f64.jsonl", rows(ids[:5]))
    write(vn / f"{pre}swapC256frame-D256k4_f64.jsonl", rows(ids[:6]))  # parent: q0..q5 right
    write(vn / f"{pre}swapC256frame-D256k4_swapDrandom_f64.jsonl", rows(ids[2:9]))  # +q6..q8, -q0,q1
    write(vn / f"{pre}swapC256frame-D256k4_swapDuniform_f64.jsonl", rows(ids[:6]))
    write(vn / f"{pre}swapDrandom_f64.jsonl", rows(ids[:4]))  # no parent
    write(vn / f"{pre}swapC256frame-D256k4_swapDrandom_ord_f64.jsonl", rows(ids))  # ignored
    out = []
    mf.d_analysis(None, out, set(ids))
    t = "\n".join(out)
    line = lambda lab: next(l for l in out if l.startswith(f"| {lab} |"))
    assert line("swapDrandom").endswith("| – |")
    assert line("swapC256frame-D256k4").endswith("| – |")  # 'swapC256frame-D256k4' has no parent
    r = line("swapC256frame-D256k4_swapDrandom")
    assert "swapC256frame-D256k4: +0.100, 3/2, p=1" in r  # 7/10 vs 6/10; 3 only-child, 2 only-parent
    assert "swapC256frame-D256k4: +0.000, 0/0, p=1" in line("swapC256frame-D256k4_swapDuniform")
    assert r.split(" | ")[4] == "4/2, p=0.688"  # vs base unchanged: q5..q8 only child, q0,q1 only base
    assert "_ord" not in t


def test_f32_trained_run_is_its_own_method(tmp_path):
    from videoqa.subsets import nested_subset_ids

    spec_ = importlib.util.spec_from_file_location("mf3", ROOT / "results/multipolicy/make_figures.py")
    mf = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mf)
    R, MP = tmp_path / "results", tmp_path / "results/multipolicy"
    mf.R, mf.MP, mf.FIG = R, MP, MP / "figures"
    mf.FULL_VN, mf.FULL_NIAH = R / "vnbench/videog_v1_7b_full_f64.jsonl", R / "niah/7b_full.jsonl"
    full_rows = [json.loads(l) for l in FULL.read_text().splitlines()]
    write(mf.FULL_VN, full_rows)
    full = {r["id"]: r for r in full_rows}
    ids60 = sorted(mf.subset_ids(full_rows))
    ext = sorted(nested_subset_ids(full_rows, 100) - set(ids60))
    assert mf.method_of("mp_exp1_4types_f32_B0.25") == "exp1d_f32" and mf.method_of("mp_exp1_4types_B0.25") == "exp1d"
    vn = R / "vnbench"
    for i, tag in enumerate(["mp_duo_retrain_B0.25", "mp_exp1_4types_B0.25", "mp_exp1_4types_f32_B0.25"]):
        write(vn / f"{tag}_f64.jsonl", rows_for(ids60, full, 0.25, i))
        write(vn / f"{tag}_ext100_f64.jsonl", rows_for(ext, full, 0.25, 10 + i))
    mf.main()
    t = (MP / "tables.md").read_text()
    head = t.split("## Headline")[1].split("\n## ")[0]
    assert "on the same 100 questions" in head  # n_common from the duo / exp1_4types pair only
    assert "| mp_exp1_4types_f32_B0.25 |" in head  # extra row on its own n
    t60 = t.split("## VNBench, 60-question subset")[1].split("\n## ")[0]
    row = next(l for l in t60.splitlines() if l.startswith("| mp_exp1_4types_f32_B0.25 (f64) |"))
    vs_duo, vs_16 = row.strip("|").split("|")[-2:]
    assert "p=" in vs_duo and "p=" in vs_16
    assert next(l for l in t60.splitlines() if l.startswith("| mp_exp1_4types_B0.25 (f64) |")).endswith("|  |")
    nested = t.split("## VNBench, nested 100 / 150")[1].split("\n## ")[0]
    row = next(l for l in nested.splitlines() if l.startswith("| mp_exp1_4types_f32_B0.25 | 100 |"))
    assert row.count("p=") == 3  # vs full, vs duo, vs the 16-frame-trained twin
    assert next(l for l in nested.splitlines() if l.startswith("| mp_exp1_4types_B0.25 | 100 |")).count("p=") == 2


def test_ord60_table(tmp_path):
    spec_ = importlib.util.spec_from_file_location("mf4", ROOT / "results/multipolicy/make_figures.py")
    mf = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mf)
    mf.R = tmp_path / "results"
    vn = mf.R / "vnbench"
    tasks = ("ord_edit1", "ord_insert1", "ord_insert2")
    ids = [(f"o{t}_{i}", t) for t in tasks for i in range(20)]
    sharp, flat = [8.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]

    def rows(right, logits):
        return [{"id": i, "type": t, "gt": "A", "pred": "A" if k in right else "B", "logits": logits, "kv_fraction": 0.25}
                for k, (i, t) in enumerate(ids)]  # fmt: skip

    write(vn / "7b_full_ord60_f64.jsonl", rows(range(60), sharp))
    write(vn / "mp_duo_retrain_B0.25_ord60_f64.jsonl", rows(range(40), flat))
    write(vn / "mp_exp1_4types_B0.25_ord60_f64.jsonl", rows(range(50), sharp))
    write(vn / "mp_exp2_4types_B0.25_ord60_f64.jsonl", rows(range(45), flat))
    write(vn / "mp_duo_retrain_B0.25_ord_f64.jsonl", rows(range(30), flat)[:30])  # 30-question file: not in this table
    out = []
    mf.ord60_table(out)
    t = "\n".join(out)
    line = lambda name: next(l for l in out if l.startswith(f"| {name} |"))
    assert "_ord_f64" not in t and "| mp_duo_retrain_B0.25_ord |" not in t
    p = np.exp(8.0) / (np.exp(8.0) + 3)
    kl_flat = p * np.log(p / 0.25) + (1 - p) * np.log((1 - p) / 3 / 0.25)
    cells = [c.strip() for c in line("mp_duo_retrain_B0.25_ord60").strip("|").split("|")]
    assert cells[1] == "60" and cells[2] == "0.667" and cells[6] == "0/20, p=1.91e-06" and cells[7] == f"{kl_flat:.3f}"
    assert cells[8] == "" and cells[9] == ""  # duo vs itself: blank
    cells = [c.strip() for c in line("mp_exp1_4types_B0.25_ord60").strip("|").split("|")]
    assert cells[7] == "0.000" and cells[8] == "10/0, p=0.00195" and cells[9] == f"{-kl_flat:+.3f}"
    cells = [c.strip() for c in line("mp_exp2_4types_B0.25_ord60").strip("|").split("|")]
    assert cells[8] == "5/0, p=0.0625" and cells[9] == "+0.000"
    assert [c.strip() for c in line("7b_full_ord60").strip("|").split("|")][6:10] == ["", "", "", ""]


def test_full_reference_must_be_7b(tmp_path):
    """A 0.5B full-attention file (12288 B/token) must never pass as the 7B reference (57344 B/token)."""
    import importlib.util
    import json

    import pytest

    spec = importlib.util.spec_from_file_location("mf", Path(__file__).resolve().parents[1] / "results/multipolicy/make_figures.py")
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    rows7 = [{"id": "a", "tokens": 12589, "kv_bytes": 734003200}]  # real 7B row (cache allocated to 12800)
    rows05 = [{"id": "a", "tokens": 12589, "kv_bytes": 157286400}]  # real 0.5B row
    assert mf.model_of_full(rows7) == "7B" and mf.model_of_full(rows05) == "0.5B"
    good, bad = tmp_path / "good.jsonl", tmp_path / "bad.jsonl"
    good.write_text(json.dumps(rows7[0]) + "\n")
    bad.write_text(json.dumps(rows05[0]) + "\n")
    mf.check_full_references([good, tmp_path / "missing.jsonl"])  # missing files are skipped
    with pytest.raises(SystemExit):
        mf.check_full_references([good, bad])


def test_model_alias_merges_teammate_folder():
    import importlib.util

    spec = importlib.util.spec_from_file_location("mf", Path(__file__).resolve().parents[1] / "results/multipolicy/make_figures.py")
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    assert mf.model_name("/Users/x/models/llava-ov-7b-4bit") == mf.model_name("/Users/y/models/llava-onevision-qwen2-7b-ov-4bit")
    assert mf.model_name("/m/llava-onevision-qwen2-0.5b-ov") != mf.model_name("/m/llava-onevision-qwen2-7b-ov-4bit")
