"""Run the NIAH text benchmark (textqa/niah.py) with LLaVA-OneVision's language
model, with or without DuoAttention. Answers are generated greedily and scored
by whether the first value generated is the needle's value (RULER's looser
"anywhere in the output" score is saved too, as ruler_score).

Run from the project root, e.g. trained VNBench gates at sparsity 0.5:
  mlx_vlm/.venv/bin/python -m textqa.inference --name vnbench_gates_s0.5 --sparsity 0.5 \
    --gates mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/vnbench_f32_lam0.5/gates.npy

Leave out --sparsity/--gates/--duo-heads for the full attention baseline.
Results go to results/niah/<name>.jsonl; rerunning skips prompts already done.
Score them with: mlx_vlm/.venv/bin/python -m textqa.evaluate results/niah/*.jsonl
"""

import argparse
import json
import time

from pathlib import Path

from videoqa.inference import (  # also puts mlx_vlm on the path
    MODEL_ID,
    RESULTS_DIR,
    check_resume,
    kv_accounting,
    parse_heads,
    run_signature,
)

import mlx.core as mx  # noqa: E402

from mlx_vlm import load  # noqa: E402
from mlx_vlm.models.cache import cache_nbytes  # noqa: E402
from mlx_vlm.models.qwen2.duoattention.head_selection import set_duo_attention  # noqa: E402
from mlx_vlm.models.qwen2.duoattention.multipolicy import (  # noqa: E402
    kv_dims,
    SINK,
    TOKENS_PER_FRAME,
    assignment_weights,
    comp_spec_for_ids,
    multipolicy_forward,
    parse_policies,
)
from mlx_vlm.prompt_utils import apply_chat_template  # noqa: E402

from textqa.niah import TASKS, make_samples, ruler_score, score  # noqa: E402

DEFAULT_LENGTHS = (4096, 8192, 16384)


def generate(model, processor, prompt, max_new_tokens):
    """Greedy answer text, KV cache bytes while decoding, and prompt tokens."""
    tok = processor.tokenizer
    ids = mx.array([tok.encode(prompt, add_special_tokens=False)])
    lm = model.language_model
    cache = lm.make_cache()

    def logits(hidden):
        if lm.config.tie_word_embeddings:
            return lm.model.embed_tokens.as_linear(hidden)
        return lm.lm_head(hidden)

    hidden = lm.model(ids, cache=cache)[:, -1]
    out, kv_bytes = [], None
    for _ in range(max_new_tokens):
        token = int(mx.argmax(logits(hidden), axis=-1).item())
        if token == tok.eos_token_id:
            break
        out.append(token)
        hidden = lm.model(mx.array([[token]]), cache=cache)[:, -1]
        if kv_bytes is None:
            # Streaming caches keep the whole prompt until the first decode
            # step trims them to sink + recent, so measure after that step.
            mx.eval(hidden)
            kv_bytes = cache_nbytes(cache)
    if kv_bytes is None:  # answered with end-of-turn straight away
        mx.eval(lm.model(mx.array([[token]]), cache=cache))
        kv_bytes = cache_nbytes(cache)
    return tok.decode(out), kv_bytes, ids.shape[1]


def generate_assignment(model, processor, prompt, max_new_tokens, mp):
    """Like `generate`, with per-head policies simulated by masks (C segments
    are 196-token blocks of the prompt). KV is accounted analytically."""
    tok = processor.tokenizer
    ids = mx.array([tok.encode(prompt, add_special_tokens=False)])
    lm = model.language_model
    pols, w = mp["policies"], mp["weights"]
    comp = comp_spec_for_ids(ids, pols, None)
    cache = [{} for _ in lm.layers]

    def logits(hidden):
        if lm.config.tie_word_embeddings:
            return lm.model.embed_tokens.as_linear(hidden)
        return lm.lm_head(hidden)

    def step(x):
        return multipolicy_forward(lm, x, w, pols, comp, checkpoint=False, hard=True, cache=cache)[:, -1]

    hidden = step(ids)
    out = []
    for _ in range(max_new_tokens):
        token = int(mx.argmax(logits(hidden), axis=-1).item())
        if token == tok.eos_token_id:
            break
        out.append(token)
        hidden = step(mx.array([[token]]))
    L = ids.shape[1]
    acct = kv_accounting(mp["assignment"], pols, max(0, (L - SINK) // TOKENS_PER_FRAME), L, kv_dims(lm)[0], video=False)
    return tok.decode(out), acct, L


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="output: results/niah/<name>.jsonl")
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--lengths", type=int, nargs="+", default=list(DEFAULT_LENGTHS), help="prompt lengths in tokens")
    p.add_argument("--samples", type=int, default=30, help="prompts per (task, length), depths evenly spaced 0-1")
    p.add_argument("--sparsity", type=float, default=None)
    p.add_argument("--gates", default=None)
    p.add_argument("--duo-heads", default=None)
    p.add_argument("--sink-size", type=int, default=64)
    p.add_argument("--recent-size", type=int, default=256)
    p.add_argument("--assignment", default=None, help="per-head multi-policy assignment JSON (videoqa.assign_multipolicy)")
    args = p.parse_args()
    sig = run_signature(args)
    out = RESULTS_DIR / "niah" / f"{args.name}.jsonl"
    prior = check_resume(out, sig)  # refuses rows from another configuration

    # MLX otherwise keeps freed buffers cached; on the 4-bit 7B at 16K that
    # grew the process from ~8 GB to 12+ GB and into swap. Results unchanged.
    mx.set_cache_limit(1 << 30)

    model, processor = load(args.model)
    lm = model.language_model
    duo = args.sparsity is not None or args.duo_heads is not None
    mp = None
    if args.assignment:
        if duo:
            p.error("--assignment replaces --sparsity/--gates/--duo-heads")
        spec = json.loads(Path(args.assignment).read_text())
        pols = parse_policies(spec["policies"])
        mp = {"policies": pols, "assignment": spec["assignment"], "weights": assignment_weights(spec["assignment"], pols)}
    set_duo_attention(
        lm,
        duo,
        retrieval_heads=parse_heads(args.duo_heads, len(lm.layers)) if args.duo_heads else None,
        sink_size=args.sink_size,
        recent_size=args.recent_size,
        sparsity=args.sparsity,
        gates_path=args.gates,
    )
    if mp is not None:
        print(f"Multi-policy assignment {args.assignment}: {spec['counts']}")
    elif duo:
        kept = sum(layer.self_attn.num_ret_heads for layer in lm.layers)
        print(f"DuoAttention: {kept}/{len(lm.layers) * lm.layers[0].self_attn.n_kv_heads} retrieval heads")
    else:
        print("Full attention")

    tok = processor.tokenizer
    samples = make_samples(
        args.tasks,
        args.lengths,
        args.samples,
        count_tokens=lambda text: len(tok.encode(text, add_special_tokens=False)),
        wrap=lambda question: apply_chat_template(processor, model.config, question, num_images=0),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in prior}  # resume: skip prompts already answered

    total = correct = 0
    with open(out, "a") as f:
        for n, s in enumerate(samples, 1):
            if s["id"] in done:
                continue
            start = time.time()
            extra = {}
            if mp is not None:
                pred, extra, tokens = generate_assignment(model, processor, s["prompt"], s["max_new_tokens"], mp)
                kv_bytes = extra.pop("kv_bytes")
            else:
                pred, kv_bytes, tokens = generate(model, processor, s["prompt"], s["max_new_tokens"])
            result = {
                "id": s["id"], "task": s["task"], "length": s["length"], "depth": s["depth"],
                "tokens": tokens, "gt": s["answer"], "pred": pred, "score": score(pred, s["answer"], s["kind"]),
                "ruler_score": ruler_score(pred, s["answer"]),
                "kv_bytes": kv_bytes, "seconds": round(time.time() - start, 2),
            }  # fmt: skip
            result.update(extra)
            result["run_sig"] = sig
            f.write(json.dumps(result) + "\n")
            f.flush()
            correct += result["score"]
            total += 1
            print(f"[{n}/{len(samples)}] {s['task']} {s['length']} depth {s['depth']:.2f} "
                  f"{'ok' if result['score'] else 'MISS'} acc {correct / total:.3f} "
                  f"{result['seconds']}s", flush=True)  # fmt: skip
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
