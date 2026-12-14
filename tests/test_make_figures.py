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
    (MP / "exp1_3types/config.json").write_text(json.dumps({"policies": "exp1", "frames": 32, "data": "mixed"}))
    (MP / "exp1_4types_textonly").mkdir()  # synced copy: train_info.json wins over config.json
    (MP / "exp1_4types_textonly/train_info.json").write_text(json.dumps({"policies": "exp1_4types", "frames": 16, "data": "text"}))
    (MP / "exp1_4types_textonly/config.json").write_text(json.dumps({"policies": "duo", "frames": 64}))
    eff = [{"config": "full", "chunk": 0, "prefill": "single pass", "warmup": w, "prefill_s": s_, "decode_ms_per_token": 30.0,
            "peak_gib": 7.0, "kv_mib_after_prefill": 700.0, "kv_mib_analytic_after_prefill": 688.0,
            "kv_mib_after_decode": 700.0, "kv_mib_analytic_after_decode": 690.0} for w, s_ in ((True, 99.0), (False, 1.0), (False, 2.0), (False, 10.0))]  # fmt: skip
    write(MP / "efficiency.jsonl", eff)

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
    assert "| 4-type, text-only (exp1_4types_textonly) | n/a (text only) |" in td and "original DuoAttention text gates" in td
    assert "| 4-type, mixed (exp1_4types) |  |" in td  # no frames in its config: blank, not a guess
    conv = t.split("## Training convergence")[1].split("\n## ")[0]
    assert "| exp1_4types (4-type, mixed) |" in conv
    assert mf.run_label("exp1_3types") == "3-type, mixed, 32f" and mf.train_frames("exp1_4types_textonly") == "n/a (text only)"
    effs = t.split("## Measured efficiency")[1].split("\n## ")[0]
    assert "| full | single pass | 3 | 2.0 | 30.0 | 7.00 | 700.0 / 688.0 | 700.0 / 690.0 |" in effs  # median, warmup skipped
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
    mf.R, mf.MP = tmp_path / "results", tmp_path / "results/multipolicy"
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
    write(vn / "init_meangates_B0.25_ord60_f64.jsonl", rows(range(30), flat))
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
    assert [c.strip() for c in line("7b_full_ord60").strip("|").split("|")][6:11] == ["", "", "", "", ""]
    assert cells[10] == "0/5, p=0.0625"  # exp2 vs 4-type
    assert [c.strip() for c in line("mp_exp1_4types_B0.25_ord60").strip("|").split("|")][10] == ""  # 4-type vs itself
    init = next(l for l in out if l.startswith("| init_meangates_B0.25_ord60 ("))
    assert "starting gates (mean of earlier DuoAttention text+video gates)" in init and "untrained" not in t
    assert [c.strip() for c in init.strip("|").split("|")][10] == "0/20, p=1.91e-06"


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


def test_model_alias_merges_renamed_model_folder():
    import importlib.util

    spec = importlib.util.spec_from_file_location("mf", Path(__file__).resolve().parents[1] / "results/multipolicy/make_figures.py")
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    assert mf.model_name("/Users/x/models/llava-ov-7b-4bit") == mf.model_name("/Users/y/models/llava-onevision-qwen2-7b-ov-4bit")
    assert mf.model_name("/m/llava-onevision-qwen2-0.5b-ov") != mf.model_name("/m/llava-onevision-qwen2-7b-ov-4bit")


def test_d_ablation_matched_32f(tmp_path):
    spec_ = importlib.util.spec_from_file_location("mf5", ROOT / "results/multipolicy/make_figures.py")
    mf = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mf)
    mf.R, mf.MP = tmp_path / "results", tmp_path / "results/multipolicy"
    for run, pol, n in (("exp1_3types", "exp1", 3), ("exp1_4types_f32", "exp1_4types", 4)):
        (mf.MP / run).mkdir(parents=True)
        (mf.MP / run / "train_info.json").write_text(json.dumps({"policies": pol, "frames": 32, "data": "mixed"}))
        (mf.MP / run / "assign_B0.25.json").write_text(json.dumps({"type_counts": {"R": 25, "C": 87 - n}}))
    ids = [f"q{i}" for i in range(10)]
    vn = lambda right, ids=ids: [{"id": i, "gt": "A", "pred": "A" if k in right else "B"} for k, i in enumerate(ids)]
    write(mf.R / "vnbench/mp_exp1_3types_B0.25_f64.jsonl", vn(range(8)))
    write(mf.R / "vnbench/mp_exp1_4types_f32_B0.25_f64.jsonl", vn(range(2, 10)))
    write(mf.R / "niah/mp_exp1_3types_B0.25.jsonl", vn(range(5)))
    write(mf.R / "nextqa/mp_exp1_3types_B0.25_f32.jsonl", vn(range(5)))  # 4-type has none: blank
    merged = [("mp_exp1_3types_B0.25", 100, vn(range(6))), ("mp_exp1_4types_f32_B0.25", 100, vn(range(6))),
              ("mp_exp1_4types_B0.25", 100, vn([]))]  # fmt: skip
    out = []
    mf.d_ablation(out, set(ids), merged)
    t = "\n".join(out)
    assert out[0] == "## D ablation (matched 32-frame training)"
    row = lambda s_: [c.strip() for c in next(l for l in out if l.startswith(f"| {s_} |")).strip("|").split("|")]
    r3, r4, mc = row("exp1_3types"), row("exp1_4types_f32"), row("3-type vs 4-type (b/c, p)")
    assert r3[1] == "3-type, mixed, 32f" and r4[1] == "4-type, mixed, 32f"
    assert r3[2:7] == ["0.800 (10)", "0.600 (10)", "", "0.500 (10)", "0.500 (10)"]
    assert r4[2:7] == ["0.800 (10)", "0.600 (10)", "", "", ""] and "'C': 83" in r4[7]
    assert mc[2] == "n=10: 2/2, p=1" and mc[3] == "n=10: 0/0, p=1" and mc[4:7] == ["", "", ""]
    assert "mp_exp1_4types_B0.25" not in t  # the 16f-trained run is not part of the matched comparison


def test_length_sweep_and_eval_vs_train_frames(tmp_path):
    spec_ = importlib.util.spec_from_file_location("mf6", ROOT / "results/multipolicy/make_figures.py")
    mf = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mf)
    R, MP = tmp_path / "results", tmp_path / "results/multipolicy"
    mf.R, mf.MP, mf.FIG = R, MP, MP / "figures"
    mf.FULL_VN, mf.FULL_NIAH = R / "vnbench/videog_v1_7b_full_f64.jsonl", R / "niah/7b_full.jsonl"
    full_rows = [json.loads(l) for l in FULL.read_text().splitlines()]
    write(mf.FULL_VN, full_rows)
    full = {r["id"]: r for r in full_rows}
    ids60 = sorted(mf.subset_ids(full_rows))
    # the naming pair: trained at 32 / evaluated at 64, and trained at 16 / evaluated at 32
    assert mf.vn_name_frames("mp_exp1_4types_f32_B0.25_f64.jsonl") == ("mp_exp1_4types_f32_B0.25", 64)
    assert mf.vn_name_frames("mp_exp1_4types_B0.25_f32.jsonl") == ("mp_exp1_4types_B0.25", 32)
    assert mf.method_of("mp_exp1_4types_B0.25") == "exp1d" and mf.method_of("mp_exp1_4types_f32_B0.25") == "exp1d_f32"
    for run, fr in (("exp1_4types", 16), ("exp1_4types_f32", 32), ("duo_retrain", 16)):
        (MP / run).mkdir(parents=True)
        (MP / run / "train_info.json").write_text(json.dumps({"policies": run.split("_f32")[0].replace("_retrain", ""), "frames": fr}))
    assert mf.run_of("mp_exp1_4types_B0.25") == "exp1_4types" and mf.run_of("mp_exp1_4types_f32_B0.25") == "exp1_4types_f32"
    vn = R / "vnbench"
    for F, k in ((16, 0.5), (32, 0.6)):  # full 7B references at 16 / 32 frames (fewer tokens, same bytes/token)
        write(vn / f"7b_full_f{F}.jsonl", [{**full[i], "frames": F, "tokens": F * 196 + 76, "kv_bytes": 57344 * (F * 196 + 76 + 100),
                                           "pred": full[i]["gt"] if j < k * 60 else "Z"} for j, i in enumerate(ids60)])  # fmt: skip
    right = lambda n: [{**full[i], "pred": full[i]["gt"] if j < n else "Z", "kv_fraction": 0.25,
                        "run_args": {"assignment_sha": "x", "model": "m"}} for j, i in enumerate(ids60)]  # fmt: skip
    write(vn / "mp_duo_retrain_B0.25_f16.jsonl", right(20))
    write(vn / "mp_exp1_4types_B0.25_f16.jsonl", right(25))
    write(vn / "mp_exp1_4types_B0.25_f32.jsonl", right(40))  # 16f-trained, 32f eval
    write(vn / "mp_exp1_4types_f32_B0.25_f64.jsonl", right(59))  # 32f-trained, 64f eval: not in the sweep
    write(vn / "mp_exp1_4types_B0.25_f64.jsonl", right(45))
    mf.main()
    t = (MP / "tables.md").read_text()
    sw = t.split("## Length sweep (VNBench 60, B=0.25)")[1].split("\n## ")[0]
    row = lambda F: [c.strip() for c in next(l for l in sw.splitlines() if l.startswith(f"| {F} |")).strip("|").split("|")]
    assert row(16)[1:4] == ["0.500 (60)", "0.333 (60)", "0.417 (60)"]
    assert row(16)[4] == "0/10, p=0.00195" and row(16)[5] == "0/5, p=0.0625" and row(16)[6] == "5/0, p=0.0625"
    assert row(32)[1:4] == ["0.600 (60)", "", "0.667 (60)"] and row(32)[4] == "" and row(32)[5] == "4/0, p=0.125"
    assert row(64)[3] == "0.750 (60)"  # exp1_4types at 64, never the 32f-trained run's 0.983
    t60 = t.split("## VNBench, 60-question subset")[1].split("\n## ")[0]
    assert "| mp_exp1_4types_B0.25 (f32) |" in t60 and "| mp_exp1_4types_f32_B0.25 (f64) |" in t60
    assert "mp_exp1_4types_f32_B0.25 (f32)" not in t and "mp_exp1_4types (f" not in t
    head = t.split("## Headline")[1].split("\n## ")[0]
    assert "0.983" in next(l for l in head.splitlines() if l.startswith("| mp_exp1_4types_f32_B0.25 |"))
    assert next(l for l in head.splitlines() if l.startswith("| mp_exp1_4types_B0.25 |")).count("0.750") >= 1
    # a 0.5B file at a 16-frame reference path is refused like the 64-frame one
    write(vn / "7b_full_f16.jsonl", [{"id": "a", "tokens": 1000, "kv_bytes": 12288 * 1010}])
    import pytest

    with pytest.raises(SystemExit):
        mf.main()


def test_no_sweep_without_other_frame_counts(tmp_path):
    spec_ = importlib.util.spec_from_file_location("mf7", ROOT / "results/multipolicy/make_figures.py")
    mf = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mf)
    mf.R, mf.MP = tmp_path / "results", tmp_path / "results/multipolicy"
    mf.FULL_VN = mf.R / "vnbench/videog_v1_7b_full_f64.jsonl"
    out = []
    mf.length_sweep(out, set(), {})
    assert out == []
