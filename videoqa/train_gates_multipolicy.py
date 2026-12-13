"""Train hierarchical multi-policy gates (duoattention/multipolicy.py) on a
50/50 mix of video needle samples (VNBench train split, as videoqa/train_gates.py)
and text passkey samples (duoattention/data.py, as duoattention/train.py).

Loss = hidden-state MSE distillation on the answer tokens
     + reg_weight  * expected KV fraction (sum_i w_i cost_i / cost_R, mean over heads)
     + reg2_weight * sum over non-R branches of w_i cost_i / cost_S256 (optional)
with costs at the eval length (64 frames, ~12.6k tokens). tau anneals
linearly from --tau-start to --tau-end over the run (both gate levels).

Run from the project root, e.g. (results in results/multipolicy/<run-name>/):
  PYTHONPATH=mlx_vlm python -u -m videoqa.train_gates_multipolicy --policies exp1 \
    --run-name exp1_3types --model ~/models/llava-onevision-qwen2-7b-ov-4bit \
    --init-gates mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/7b_vnbench_f32_lam0.5/gates.npy
Add --resume (same arguments) to continue from the last checkpoint.
"""

import argparse
import hashlib
import json
import random
import os
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from videoqa import train_gates as tg
from videoqa.inference import MODEL_ID, ROOT
from videoqa.vnbench.dataset import haystack_id, load_vnbench

from mlx_vlm import load  # noqa: E402
from mlx_vlm.models.qwen2.duoattention import train as T  # noqa: E402
from mlx_vlm.models.qwen2.duoattention.data import (  # noqa: E402
    IGNORE_INDEX,
    MultiplePasskeyRetrievalDataset,
    load_haystack,
)
from mlx_vlm.models.qwen2.duoattention.loss import distill_loss  # noqa: E402
from mlx_vlm.models.qwen2.duoattention.multipolicy import (  # noqa: E402
    DUO_POLICIES,
    EXP1_4TYPES_POLICIES,
    EXP1_POLICIES,
    EXP2_4TYPES_POLICIES,
    EXP2_POLICIES,
    FLAT5_POLICIES,
    GateSpec,
    comp_spec_for_ids,
    hard_assignment,
    expected_memory,
    local_memory,
    multipolicy_forward,
    parse_policies,
    policy_costs,
)

PRESETS = {"exp1": EXP1_POLICIES, "exp1_4types": EXP1_4TYPES_POLICIES, "duo": DUO_POLICIES, "exp2": EXP2_POLICIES,
           "exp2_4types": EXP2_4TYPES_POLICIES, "flat5": FLAT5_POLICIES}  # fmt: skip
OUT_DIR = ROOT / "results" / "multipolicy"


def resolve_policies(spec):
    return parse_policies(PRESETS.get(spec, spec))


def tau_at(step, steps, start, end):
    return start + (end - start) * step / max(steps - 1, 1)


HASHED = ("policies", "steps", "frames", "frames_choices", "lr", "reg_weight", "reg2_weight", "tau_start", "tau_end",
          "seed", "text_context_min", "text_context_max", "model")  # fmt: skip


def config_hash(args):
    """Everything that defines a run's trajectory, incl. the init file's bytes."""
    d = {k: getattr(args, k) for k in HASHED}
    d["policies"] = [p.name for p in resolve_policies(args.policies)]
    d["init"] = hashlib.sha256(Path(args.init_gates).read_bytes()).hexdigest() if args.init_gates else None
    if getattr(args, "data", "mixed") != "mixed":  # only then: mixed runs keep their pre-existing hashes
        d["data"] = args.data
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def sample_plan(step, data="mixed", bench=False):
    """(kind, k) of training step `step`: draw k of the video or text sampler.
    mixed alternates video (even steps) / text (odd), k = step // 2; text- or
    video-only runs draw k = step, i.e. the same sequence of samples as the
    mixed run's samples of that kind, in the same order (the samplers are
    deterministic in k), just twice as many of them per step count."""
    if data == "mixed":
        kind, k = ("video" if step % 2 == 0 else "text"), step // 2
    else:
        kind, k = data, step
    if bench and kind == "text":
        k = 19 + 20 * k  # the longest text sample of each length cycle
    return kind, k


def save_ckpt(path, params, optimizer, step, chash=""):
    arrays = {f"param.{k}": v for k, v in params.items()}
    arrays.update({f"optimizer.{k}": v for k, v in tree_flatten(optimizer.state)})
    tmp = Path(path).with_name("tmp_" + Path(path).name)
    mx.save_safetensors(str(tmp), arrays, metadata={"step": str(step), "config_hash": chash})
    os.replace(tmp, path)


def ckpt_hash(path):
    return mx.load(str(path), return_metadata=True)[1].get("config_hash", "")


def run_state(run_dir, chash, resume):
    """'done' if the run finished with this config hash, 'resume'/'fresh'
    otherwise; raises SystemExit on any config mismatch (finished run or
    checkpoint), so a changed config never silently reuses old state."""
    run_dir = Path(run_dir)
    cfg, ckpt = run_dir / "config.json", run_dir / "checkpoint.safetensors"
    if (run_dir / "probs.json").exists():
        old = json.loads(cfg.read_text()).get("config_hash") if cfg.exists() else None
        if old == chash:
            return "done"
        raise SystemExit(f"{run_dir.name}: finished run has config {old}, this config is {chash}; "
                         "refusing to overwrite (use another --run-name)")
    if resume and ckpt.exists():
        if ckpt_hash(ckpt) != chash:
            raise SystemExit(f"{run_dir.name}: checkpoint config {ckpt_hash(ckpt)!r} != {chash}; refusing to resume")
        return "resume"
    return "fresh"


def load_ckpt(path, optimizer):
    arrays, meta = mx.load(str(path), return_metadata=True)
    params = {k[len("param."):]: v for k, v in arrays.items() if k.startswith("param.")}
    opt = [(k[len("optimizer."):], v) for k, v in arrays.items() if k.startswith("optimizer.")]
    optimizer.state = tree_unflatten(opt)
    return params, int(meta["step"])


def text_samples(processor, context_min, context_max):
    """Passkey samples as duoattention/train.py's text_samples, with a chosen
    haystack length range. Total prompt length = haystack + ~1.5k tokens of
    prompts, needles and the 10 Q/A pairs (distilled: ~770 tokens)."""
    ds = MultiplePasskeyRetrievalDataset(
        load_haystack(T.DATA_DIR / "PaulGrahamEssays.jsonl"), processor.tokenizer,
        context_length_min=context_min, context_length_max=context_max,
        depth_ratio_num_intervals=20, min_depth_ratio=0.0, max_depth_ratio=1.0, seed=0,
    )  # fmt: skip
    drawn = 0

    def sample(step):
        nonlocal drawn
        while drawn < step:  # same passkeys on resume as in a straight run
            ds[drawn % len(ds)]
            drawn += 1
        s = ds[step % len(ds)]
        drawn = step + 1
        return s["input_ids"][None], None, (s["labels"] != IGNORE_INDEX).sum().item()

    return sample


def r_set(spec, params, budget):
    """(layer, head) pairs that get R at `budget` (64-frame costs), ranked by
    the tie-free logit margin (as the final hard assignment)."""
    names, _ = hard_assignment(spec, spec.log_weights(params, 1.0), budget)
    return {(l, h) for l, row in enumerate(names) for h, n in enumerate(row) if n == "R"}


def save_probs(path, spec, params, tau):
    p_type, p_param = spec.probs(params, tau)
    Path(path).write_text(json.dumps({
        "tau": tau, "policies": [p.name for p in spec.policies], "types": spec.types,
        "options": {t: [spec.policies[i].name for i in idx] for t, idx in spec.options.items()},
        "p_type": p_type.tolist(), "p_param": {t: v.tolist() for t, v in p_param.items()},
        # From the logits (tau = 1): tie-free ranking and comparable margins.
        "log_w_tau1": spec.log_weights(params, 1.0).tolist(),
    }))  # fmt: skip


def health_report(trace, spec, params, tau, step, budget=0.25):
    """Early health check (default at step 20). trace: per-step dicts with
    'step', 'distill', 'finite' and, at steps 10/15/20, 'r_set' ([[l, h], ...]).
    Unhealthy if: any NaN/inf; mean distill over steps 16-20 > 1.5x steps 1-5;
    > 50% of KV heads with max type prob > 0.99 at tau = 1; Jaccard of the
    B=0.25 R sets at steps 15 and 20 < 0.6."""
    by = {t["step"]: t for t in trace}

    def mean_d(lo, hi, kind=None):
        v = [by[i]["distill"] for i in range(lo, hi + 1) if i in by and (kind is None or by[i].get("kind") == kind)]
        return float(np.mean(v)) if v else float("nan")

    def ratio(a, b):
        return a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else float("nan")

    def jac(a, b):
        a, b = {tuple(x) for x in a}, {tuple(x) for x in b}
        return len(a & b) / max(1, len(a | b))

    s0, s1 = (1, 5), (step - 4, step)
    early, late = mean_d(*s0), mean_d(*s1)
    nonfinite = [t["step"] for t in trace if not t["finite"]]
    sat = {}
    for name, tt in (("current_tau", tau), ("tau1", 1.0)):
        pt = np.array(spec.probs(params, tt)[0].tolist())
        sat[name] = float((pt.max(-1) > 0.99).mean())
    rsets = {k: by[k]["r_set"] for k in (step - 10, step - 5, step) if k in by and "r_set" in by[k]}
    ks = sorted(rsets)
    jaccard = {f"{a}->{b}": round(jac(rsets[a], rsets[b]), 3) for a, b in zip(ks, ks[1:])}
    p_type = np.array(spec.probs(params, tau)[0].tolist())
    arg = p_type.argmax(-1).reshape(-1)
    counts = {t: int((arg == i).sum()) for i, t in enumerate(spec.types)}
    reasons, notes = [], []
    if nonfinite:
        reasons.append(f"non-finite loss at steps {nonfinite}")
    for kd in ("video", "text"):
        if not any(t.get("kind") == kd for t in trace):
            notes.append(f"no {kd} steps (single-kind run): distill_ratio_{kd} skipped")
    if not (np.isfinite(early) and np.isfinite(late)):
        notes.append("distill criterion skipped (steps 1-5 or the last 5 missing, e.g. a resumed run)")
    elif late > 1.5 * early:
        reasons.append(f"distill mean steps {s1[0]}-{s1[1]} {late:.4f} > 1.5x steps 1-5 {early:.4f}")
    if sat["tau1"] > 0.5:
        reasons.append(f"{sat['tau1']:.0%} of heads have max type prob > 0.99 at tau=1")
    last = f"{step - 5}->{step}"
    if last in jaccard and jaccard[last] < 0.6:
        reasons.append(f"R-set Jaccard {last} = {jaccard[last]} < 0.6")
    # separation of the non-R type logits per head (max - min over S/C/D): ~0 = undecided
    non_r = [i for i, t in enumerate(spec.types) if t != "R"]
    sep = {}
    if len(non_r) > 1:
        z = np.array(params["type"].tolist())[..., non_r]
        d = z.max(-1) - z.min(-1)
        sep = {"types": [spec.types[i] for i in non_r], "mean": float(d.mean()), "max": float(d.max())}
    return {
        "step": step, "tau": round(tau, 4), "healthy": not reasons, "reasons": reasons, "notes": notes,
        "distill_mean_steps_1_5": early, f"distill_mean_steps_{s1[0]}_{s1[1]}": late,
        "distill_ratio": ratio(late, early),
        # the two windows hold different video/text mixes (steps alternate): per-kind ratios for context
        "distill_ratio_video": ratio(mean_d(*s1, "video"), mean_d(*s0, "video")),
        "distill_ratio_text": ratio(mean_d(*s1, "text"), mean_d(*s0, "text")),
        "non_r_type_logit_separation": sep,
        "nonfinite_steps": nonfinite, "frac_heads_maxprob_gt_0.99": sat,
        "r_set_sizes": {k: len(v) for k, v in rsets.items()}, "r_set_jaccard": jaccard,
        "r_sets": {k: v for k, v in rsets.items()}, "argmax_type_counts": counts,
    }  # fmt: skip


def grad_norms(grads):
    """(||grad of the type logits||, ||grad of all parameter-gate logits||)."""
    t = float(mx.sqrt(mx.sum(grads["type"] ** 2)).item())
    p = float(np.sqrt(sum(mx.sum(g**2).item() for k, g in grads.items() if k != "type")))
    return t, p


def type_entropy_tau1(spec, params):
    """Mean over KV heads of the type-gate entropy (nats) at tau = 1."""
    pt = np.array(spec.probs(params, 1.0)[0].tolist(), np.float64)
    return float(-(pt * np.log(np.clip(pt, 1e-30, 1))).sum(-1).mean())


def snapshot(run_dir, spec, params, step, budget=0.25):
    """Raw gate logits after `step` steps and the hard assignment at `budget`
    (tie-free, tau-independent): snapshots/step<N>.safetensors + .json."""
    d = Path(run_dir) / "snapshots"
    d.mkdir(exist_ok=True)
    mx.save_safetensors(str(d / f"step{step}.safetensors"), params)
    names, kv = hard_assignment(spec, spec.log_weights(params, 1.0), budget)
    (d / f"step{step}.json").write_text(json.dumps({
        "step": step, "budget": budget, "kv_fraction": float(kv), "assignment": names,
        "r_set": sorted([l, h] for l, row in enumerate(names) for h, n in enumerate(row) if n == "R"),
    }))  # fmt: skip


def convergence_report(run_dir, trace, last=50):
    """R-set Jaccard and non-R type changes between consecutive snapshots;
    gradient-norm and entropy trends over the last `last` steps."""
    snaps = sorted((json.loads(f.read_text()) for f in (Path(run_dir) / "snapshots").glob("step*.json")),
                   key=lambda s: s["step"])  # fmt: skip
    pairs = []
    for a, b in zip(snaps, snaps[1:]):
        ra, rb = {tuple(x) for x in a["r_set"]}, {tuple(x) for x in b["r_set"]}
        na = [(l, h) for l, row in enumerate(a["assignment"]) for h, n in enumerate(row) if n != "R"]
        changed = sum(1 for l, h in na if a["assignment"][l][h][0] != b["assignment"][l][h][0])
        changed_policy = sum(1 for l, h in na if a["assignment"][l][h] != b["assignment"][l][h])
        pairs.append({"from": a["step"], "to": b["step"], "r_jaccard": len(ra & rb) / max(1, len(ra | rb)),
                      "non_r_heads": len(na), "non_r_type_changed_frac": changed / max(1, len(na)),
                      "non_r_policy_changed_frac": changed_policy / max(1, len(na))})  # fmt: skip
    tail = [t for t in trace if "grad_type" in t][-last:]

    def trend(key):
        v = np.array([t[key] for t in tail], np.float64)
        if len(v) < 4:
            return {}
        h = len(v) // 2
        slope = float(np.polyfit(np.arange(len(v)), v, 1)[0])
        return {"first_half_mean": float(v[:h].mean()), "second_half_mean": float(v[h:].mean()), "slope_per_step": slope}

    return {"snapshots": [s["step"] for s in snaps], "pairs": pairs, "last_steps": len(tail),
            "grad_type": trend("grad_type"), "grad_param": trend("grad_param"), "entropy_tau1": trend("entropy_tau1")}  # fmt: skip


def check_split_disjoint(rows):
    test = {haystack_id(r["id"]) for r in load_vnbench("test", tasks=None, tries=None)}
    train = {haystack_id(r["id"]) for r in rows}
    if train & test:
        raise RuntimeError(f"train/test haystack overlap: {sorted(train & test)[:5]}")
    return len(train), len(test)


def gate_summary(spec, params, tau):
    """Mean distributions and argmax counts, per gate level."""
    p_type, p_param = spec.probs(params, tau)
    arg = np.array(mx.argmax(p_type, axis=-1).tolist()).reshape(-1)
    out = {
        "type_mean": dict(zip(spec.types, [round(x, 3) for x in p_type.mean(axis=(0, 1)).tolist()])),
        "type_argmax": {t: int((arg == i).sum()) for i, t in enumerate(spec.types)},
    }
    for t, pp in p_param.items():
        names = [spec.policies[i].name for i in spec.options[t]]
        a = np.array(mx.argmax(pp, axis=-1).tolist()).reshape(-1)
        out[f"{t}_param_mean"] = dict(zip(names, [round(x, 3) for x in pp.mean(axis=(0, 1)).tolist()]))
        out[f"{t}_param_argmax"] = {n: int((a == i).sum()) for i, n in enumerate(names)}
    return out


def train(args):
    policies = resolve_policies(args.policies)
    spec = GateSpec(policies)
    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "checkpoint.safetensors"
    log_path, hist_path = run_dir / "log.txt", run_dir / "gates_history.jsonl"
    trace_path = run_dir / "health_trace.jsonl"
    chash = config_hash(args)
    if run_state(run_dir, chash, args.resume) == "done":
        print(f"{args.run_name}: already finished with this config ({chash}); nothing to do")
        return
    if not args.resume:
        log_path.write_text("")
        hist_path.write_text("")
        trace_path.write_text("")

    def log(line):
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    config = {k: v for k, v in vars(args).items()}
    config["policy_names"] = [p.name for p in policies]
    config["types"] = spec.types
    config["options"] = {t: [policies[i].name for i in idx] for t, idx in spec.options.items()}
    config["config_hash"] = chash
    (run_dir / "config.json").write_text(json.dumps(config, indent=1))
    log(f"run {args.run_name}: {json.dumps(config)}")

    rows = tg.training_rows("vnbench")
    n_train, n_test = check_split_disjoint(rows)
    if args.bench:  # benchmark: the longest video prompts and the longest text samples
        n_video = args.steps if args.data == "video" else (args.steps + 1) // 2
        rows = sorted(rows, key=lambda r: len(tg.build_question(r)), reverse=True)[: max(1, n_video)]
    log(f"vnbench train: {len(rows)} questions from {n_train} haystacks, disjoint from the {n_test} test haystacks")

    mx.set_cache_limit(1 << 30)
    model, processor = load(args.model)
    lm = model.language_model
    nl, n_kv = len(lm.layers), lm.layers[0].self_attn.n_kv_heads
    if args.frames_choices:  # seeded per-sample frame count; same row order as a fixed-frames run
        choices = [int(x) for x in args.frames_choices.split(",")]
        by_f = {f: tg.video_samples(rows, f, seed=args.seed)(model, processor) for f in choices}
        frames_of = lambda k: random.Random(f"{args.seed}-{k}").choice(choices)
        video = lambda k: by_f[frames_of(k)](k)
        log(f"frames per video sample: seeded choice of {choices}; first 10: {[frames_of(k) for k in range(10)]}")
    else:
        video = tg.video_samples(rows, args.frames, seed=args.seed)(model, processor)
    text = text_samples(processor, args.text_context_min, args.text_context_max)
    vtok = model.config.video_token_index

    costs = policy_costs(policies)
    log(f"policies {[p.name for p in policies]} cost/cost_R {[round(c, 4) for c in costs.tolist()]}")
    init = mx.load(args.init_gates) if args.init_gates else None
    params = spec.init(nl, n_kv, init)
    params0 = {k: mx.array(v) for k, v in params.items()}
    r_idx = spec.types.index("R") if "R" in spec.types else None
    r0 = r_set(spec, params0, 0.25) if r_idx is not None else set()
    optimizer = optim.AdamW(learning_rate=args.lr, weight_decay=0.0, bias_correction=True)
    start = 0
    if args.resume and ckpt.exists():
        params, start = load_ckpt(ckpt, optimizer)
        log(f"resumed from step {start}")
        for hp in (hist_path, trace_path):  # drop history written after the checkpoint
            if hp.exists():
                keep = [l for l in hp.read_text().splitlines() if l.strip() and json.loads(l)["step"] < start]
                hp.write_text("".join(k + "\n" for k in keep))

    for step in range(start, args.steps):
        t0 = time.time()
        tau = tau_at(step, args.steps, args.tau_start, args.tau_end)
        kind, k = sample_plan(step, args.data, args.bench)
        ids, embeds, n = video(k) if kind == "video" else text(k)
        if embeds is not None:
            embeds = mx.stop_gradient(embeds)
        comp = comp_spec_for_ids(ids, policies, vtok)
        teacher = mx.stop_gradient(lm.model(ids, input_embeddings=embeds)[:, -n:])
        mx.eval(teacher)

        def loss_fn(params):
            w = spec.weights(params, tau)
            student = multipolicy_forward(lm, ids, w, policies, comp, input_embeddings=embeds)[:, -n:]
            distill = distill_loss(teacher, student, mx.ones((1, n)))
            mem = expected_memory(w, costs)
            mem2 = local_memory(w, policies)
            return distill + args.reg_weight * mem + args.reg2_weight * mem2, (distill, mem, mem2)

        (loss, (distill, mem, mem2)), grads = mx.value_and_grad(loss_fn)(params)
        params = optimizer.apply_gradients(grads, params)
        mx.eval(params, optimizer.state, loss, distill, mem, mem2)

        summ = gate_summary(spec, params, tau)
        hs = args.health_step
        g_type, g_param = grad_norms(grads)
        ent = type_entropy_tau1(spec, params)
        rec = {"step": step, "kind": kind, "distill": distill.item(), "mem": mem.item(), "loss": loss.item(),
               "finite": bool(np.isfinite(loss.item()) and np.isfinite(distill.item())),
               "grad_type": g_type, "grad_param": g_param, "entropy_tau1": ent}  # fmt: skip
        if r_idx is not None and hs and step in (hs - 10, hs - 5, hs):
            rec["r_set"] = sorted([list(x) for x in r_set(spec, params, 0.25)])
        with open(trace_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if r_idx is not None and hs and step == hs:
            trace = [json.loads(l) for l in trace_path.read_text().splitlines() if l.strip()]
            rep_ = health_report(trace, spec, params, tau, step)
            (run_dir / f"health_step{hs}.json").write_text(json.dumps(rep_, indent=1))
            log(f"HEALTH {'OK' if rep_['healthy'] else 'UNHEALTHY'} at step {hs}: "
                f"{json.dumps({k: v for k, v in rep_.items() if k != 'r_sets'})}")
        log(
            f"step {step}: {kind} tokens {ids.shape[1]} n {n} tau {tau:.3f} loss {loss.item():.4f} "
            f"distill {distill.item():.4f} mem {mem.item():.4f} mem2 {mem2.item():.3f} "
            f"|grad| type {g_type:.3g} param {g_param:.3g} H_type(tau=1) {ent:.4f} "
            f"| {json.dumps(summ)} | {time.time() - t0:.1f}s peak {mx.get_peak_memory() / 2**30:.2f}GiB"
        )
        if step % 10 == 0 or step == args.steps - 1:
            extra = ""
            if r_idx is not None:
                dp = mx.abs(spec.probs(params, 1.0)[0][..., r_idx] - spec.probs(params0, 1.0)[0][..., r_idx]).mean().item()
                rn = r_set(spec, params, 0.25)
                extra = (f"; mean |dp_R| from init (tau=1) {dp:.4f}; R heads at B=0.25: {len(rn)}, "
                         f"{len(rn - r0)} new / {len(r0 - rn)} dropped vs init")
            log(f"step {step}: argmax type counts {summ['type_argmax']} (of {nl * n_kv} KV heads){extra}")
        if step + 1 in args.save_probs_at:
            save_probs(run_dir / f"probs_step{step + 1}.json", spec, params, tau)
        if step + 1 in args.snapshot_at and r_idx is not None:
            snapshot(run_dir, spec, params, step + 1)
        if step % 5 == 0 or step == args.steps - 1:
            p_type, p_param = spec.probs(params, tau)
            with open(hist_path, "a") as f:
                f.write(json.dumps({"step": step, "tau": tau, "p_type": p_type.tolist(),
                                    "p_param": {t: v.tolist() for t, v in p_param.items()}}) + "\n")
        if (step + 1) % args.save_every == 0:
            save_ckpt(ckpt, params, optimizer, step + 1, chash)

    save_ckpt(ckpt, params, optimizer, args.steps, chash)
    mx.save_safetensors(str(run_dir / "gates_final.safetensors"), params)
    np.save(run_dir / "weights.npy", np.array(spec.weights(params, args.tau_end).tolist(), np.float32))
    save_probs(run_dir / "probs.json", spec, params, args.tau_end)
    log(f"done: {json.dumps(gate_summary(spec, params, args.tau_end))}")
    if r_idx is not None:
        if args.steps not in args.snapshot_at:
            snapshot(run_dir, spec, params, args.steps)
        trace = [json.loads(l) for l in trace_path.read_text().splitlines() if l.strip()]
        conv = convergence_report(run_dir, trace)
        (run_dir / "convergence.json").write_text(json.dumps(conv, indent=1))
        log(f"convergence: {json.dumps(conv)}")


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policies", default="exp1", help=f"preset {sorted(PRESETS)} or a list like R,S256,C256:frame")
    p.add_argument("--run-name", required=True)
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--health-step", type=int, default=20, help="write health_step<N>.json after this step (0 = off)")
    p.add_argument("--snapshot-at", type=int, nargs="*", default=[20, 50, 100, 150],
                   help="save raw gate logits + the B=0.25 hard assignment after these steps (snapshots/)")
    p.add_argument("--data", choices=["mixed", "text", "video"], default="mixed",
                   help="mixed: alternate video / text steps (default); text / video: every step that kind")
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--frames-choices", default=None, help="e.g. 16,32: each video sample draws its frame count (seeded); overrides --frames")
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--reg-weight", type=float, default=0.5, help="lambda on the expected KV fraction")
    p.add_argument("--reg2-weight", type=float, default=0.0, help="lambda2 on non-R cost / cost_S256")
    p.add_argument("--tau-start", type=float, default=1.0)
    p.add_argument("--tau-end", type=float, default=0.1)
    p.add_argument("--init-gates", default=None, help="warm start from binary DuoAttention gates.npy")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--text-context-min", type=int, default=1024, help="passkey haystack tokens (total prompt ~ +1.5k)")
    p.add_argument("--text-context-max", type=int, default=6144)
    p.add_argument("--save-probs-at", type=int, nargs="*", default=[50], help="also save probs_step<N>.json after step N")
    p.add_argument("--bench", action="store_true", help="benchmark mode: longest prompts (see scripts/jobs/bench_multipolicy.sh)")
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
