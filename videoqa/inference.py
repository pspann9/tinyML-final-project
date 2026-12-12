"""Answer multiple-choice video questions with LLaVA-OneVision, with or without
DuoAttention. Works for VNBench and NExT-QA.

The answer is the option letter with the highest logit for the first answer
token, so there is no text to parse.

Run from the project root, e.g. trained heads at sparsity 0.5 on VNBench:
  mlx_vlm/.venv/bin/python -m videoqa.inference --dataset vnbench --name vnbench_gates_s0.5 \
    --sparsity 0.5 --gates mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/vnbench_lam0.5/gates.npy

Leave out --sparsity/--gates/--duo-heads for the full attention baseline.
--duo-heads takes a heads JSON (e.g. from head_selection --random) or inline
JSON; '[]' makes every head streaming.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mlx_vlm"))

import mlx.core as mx  # noqa: E402

from mlx_vlm import load  # noqa: E402
from mlx_vlm.models.cache import cache_nbytes  # noqa: E402
from mlx_vlm.models.qwen2.duoattention.head_selection import (  # noqa: E402
    set_duo_attention,
)
from mlx_vlm.models.qwen2.duoattention.pooled import (  # noqa: E402
    FrameLayout,
    set_pooled_branch,
    set_pooled_frames,
)
from mlx_vlm.models.qwen2.duoattention.multipolicy import (  # noqa: E402
    kv_dims,
    assignment_weights,
    comp_spec_for_ids,
    multipolicy_forward,
    parse_policies,
)
from mlx_vlm.models.qwen2.duoattention.prefill import chunked_prefill  # noqa: E402
from mlx_vlm.prompt_utils import apply_chat_template  # noqa: E402
from videoqa.subsets import nested_subset_ids  # noqa: E402
from mlx_vlm.utils import prepare_inputs  # noqa: E402

from videoqa.frames import sample_frames  # noqa: E402
from videoqa.nextqa.dataset import load_nextqa  # noqa: E402
from videoqa.vnbench.dataset import ORDERING, RETRIEVAL, load_vnbench  # noqa: E402

MODEL_ID = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
RESULTS_DIR = ROOT / "results"
LETTERS = "ABCDE"
DEFAULT_FRAMES = {"vnbench": 64, "nextqa": 32}


def build_question(row):
    options = "\n".join(f"{l}. {o}" for l, o in zip(LETTERS, row["options"]))
    return (
        f"{row['question']}\n{options}\n"
        "Answer with the option's letter from the given choices directly."
    )  # same wording as the official VNBench script


def chat_prompt(model, processor, question):
    """The chat-formatted prompt, ending where the assistant's answer starts."""
    return apply_chat_template(processor, model.config, question, video="video")


def encode(model, processor, frames, prompt):
    """Token ids and input embeddings (video features spliced in) for one prompt."""
    inputs = prepare_inputs(processor, videos=[frames], prompts=prompt)
    ids = inputs["input_ids"]
    embeds = model.get_input_embeddings(
        ids, pixel_values_videos=inputs["pixel_values_videos"]
    ).inputs_embeds
    return ids, embeds


def kv_accounting(assignment, policies, n_frames, tokens, head_dim, bytes_per=2, video=True):
    """Analytic KV per head and in total for a per-head policy assignment:
    {policy: heads}, total KV tokens over all heads, the fraction of full KV
    and the bytes (K and V, fp16). video=False: n_frames are text blocks
    (head type D then keeps nothing extra)."""
    by_name = {p.name: p for p in policies}
    per = {n: by_name[n].kv_tokens(n_frames, tokens, video=video) for n in by_name}
    heads = [n for layer in assignment for n in layer]
    total = sum(per[n] for n in heads)
    return {
        "kv_tokens": total,
        "kv_fraction": total / (len(heads) * tokens),
        "kv_bytes": total * 2 * head_dim * bytes_per,
        "kv_per_policy": {n: per[n] for n in sorted(set(heads))},
    }


def answer_assignment(model, processor, frames, row, mp):
    """Like `answer`, but with per-head policies simulated by masks during a
    single-pass prefill (no cache; the answer is read from the last
    position). KV is accounted analytically."""
    ids, embeds = encode(model, processor, frames, chat_prompt(model, processor, build_question(row)))
    lm = model.language_model
    comp = comp_spec_for_ids(ids, mp["policies"], model.config.video_token_index)
    hidden = multipolicy_forward(
        lm, ids, mp["weights"], mp["policies"], comp, input_embeddings=embeds,
        checkpoint=False, hard=True,
    )[:, -1]
    if lm.config.tie_word_embeddings:
        logits = lm.model.embed_tokens.as_linear(hidden)[0]
    else:
        logits = lm.lm_head(hidden)[0]
    letters = LETTERS[: len(row["options"])]
    letter_ids = [processor.tokenizer.encode(l, add_special_tokens=False)[0] for l in letters]
    option_logits = logits[mx.array(letter_ids)].astype(mx.float32)
    best = int(mx.argmax(option_logits))
    acct = kv_accounting(mp["assignment"], mp["policies"], len(frames), ids.shape[1], kv_dims(lm)[0])
    return letters[best], option_logits.tolist(), acct, ids.shape[1]


SIG_KEYS = ("model", "assignment", "sparsity", "gates", "duo_heads", "sink_size", "recent_size", "pooled_p",
            "pool_razor", "pool_rope", "pool_bias", "chunk_size", "frames", "subset", "subset_ord", "limit",
            "tasks", "tries", "split", "force_needles", "lengths", "samples", "exclude_subset")  # fmt: skip


def file_sha(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16] if path and Path(path).is_file() else None


def run_signature(args):
    """Hash of everything that defines an eval's answers, including the
    assignment / gates files' bytes, stored in every result row."""
    import hashlib

    d = {k: getattr(args, k) for k in SIG_KEYS if hasattr(args, k)}
    for k in ("assignment", "gates", "duo_heads"):
        v = d.get(k)
        if v and Path(v).is_file():
            d[k + "_sha"] = hashlib.sha256(Path(v).read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def check_resume(out, sig):
    """Rows already in `out`, keyed by id; refuses (SystemExit) if any row was
    written by a different configuration (or has no signature)."""
    rows = [json.loads(l) for l in Path(out).read_text().splitlines() if l.strip()] if Path(out).exists() else []
    bad = [r for r in rows if r.get("run_sig") != sig]
    if bad:
        raise SystemExit(f"{out}: {len(bad)}/{len(rows)} rows come from another configuration "
                         f"(run_sig {bad[0].get('run_sig')!r} != {sig!r}); refusing to resume. "
                         "Move the file away or use another --name.")
    return rows


def fixed_subset(rows, per_task, seed=0):
    """The same `per_task` questions of each task every run (seeded, by id)."""
    out = []
    for task in sorted({r["type"] for r in rows}):
        ids = sorted({r["id"] for r in rows if r["type"] == task})
        keep = set(random.Random(seed).sample(ids, min(per_task, len(ids))))
        out += [r for r in rows if r["type"] == task and r["id"] in keep]
    return out


def answer(model, processor, frames, row, chunk_size=None):
    """Returns (letter, logits per option, KV cache bytes while decoding, prompt tokens).

    chunk_size: pre-fill the prompt this many tokens at a time (None: one pass).
    The answer is the same either way; chunking bounds memory and, with
    DuoAttention, keeps the streaming heads' cost constant per chunk.
    """
    ids, embeds = encode(model, processor, frames, chat_prompt(model, processor, build_question(row)))

    lm = model.language_model
    if getattr(lm.layers[0].self_attn, "pooled", None) is not None and lm.layers[0].self_attn.pooled.p:
        set_pooled_frames(lm, frame_layout(model, ids))
    cache = lm.make_cache()
    hidden = chunked_prefill(lm, ids, cache, input_embeddings=embeds, chunk_size=chunk_size)
    # Only project the last position: full logits at 10k tokens would be ~3 GB.
    if lm.config.tie_word_embeddings:
        logits = lm.model.embed_tokens.as_linear(hidden)[0]
    else:
        logits = lm.lm_head(hidden)[0]

    letters = LETTERS[: len(row["options"])]
    letter_ids = [processor.tokenizer.encode(l, add_special_tokens=False)[0] for l in letters]
    option_logits = logits[mx.array(letter_ids)].astype(mx.float32)
    best = int(mx.argmax(option_logits))

    # Measure after one decode step, as in earlier runs, so KV sizes stay
    # comparable. (Pre-fill already pruned the streaming caches to sink + recent.)
    mx.eval(lm.model(mx.array([[letter_ids[best]]]), cache=cache))
    return letters[best], option_logits.tolist(), cache_nbytes(cache), ids.shape[1]


def frame_layout(model, ids, side=14):
    """Where the video frames sit in the prompt: OneVision puts each frame's
    side x side pooled grid back to back, then one image_newline token."""
    vid = [i for i, t in enumerate(ids[0].tolist()) if t == model.config.video_token_index]
    n_frames, extra = divmod(len(vid) - 1, side * side)
    if extra or vid != list(range(vid[0], vid[0] + len(vid))):
        raise ValueError(f"unexpected video token layout ({len(vid)} tokens)")
    return FrameLayout(start=vid[0], n_frames=n_frames, side=side)


def load_rows(dataset, split, tasks=None, tries=(0,)):
    if dataset == "vnbench":
        return load_vnbench(split, tasks=tasks or RETRIEVAL, tries=tries)
    return load_nextqa(split)


def parse_heads(value, num_layers):
    path = Path(value)
    heads = json.loads(path.read_text() if path.is_file() else value)
    if all(isinstance(h, int) for h in heads):  # one list for every layer
        heads = [heads] * num_layers
    return heads


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["vnbench", "nextqa"], required=True)
    p.add_argument("--name", required=True, help="output: results/<dataset>/<name>_f<frames>.jsonl")
    p.add_argument("--split", default="test")
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--frames", type=int, default=None, help="default: 64 for vnbench, 32 for nextqa")
    p.add_argument("--tasks", nargs="+", default=None, help="vnbench only (default: the 3 retrieval tasks)")
    p.add_argument("--tries", type=int, nargs="+", default=[0], help="vnbench only: 0 1 2 3 for the official 4-try score")
    p.add_argument("--limit", type=int, default=None, help="a fixed random subset of N questions")
    p.add_argument("--force-needles", action="store_true", help="move sampled frames onto needles (default: plain even sampling, the official protocol)")
    p.add_argument("--sparsity", type=float, default=None)
    p.add_argument("--gates", default=None)
    p.add_argument("--duo-heads", default=None)
    p.add_argument("--sink-size", type=int, default=64)
    p.add_argument("--recent-size", type=int, default=256)
    p.add_argument("--pooled-p", type=int, choices=[0, 1, 2, 4], default=0, help="streaming heads also see each frame pooled to p tokens (0: off)")
    p.add_argument("--pool-razor", action="store_true", help="instead: one RazorAttention-style compensation token per streaming head (mean of all dropped tokens)")
    p.add_argument("--pool-rope", choices=["post", "pre"], default="post", help="pool keys after RoPE, or before (re-rotated at the frame middle)")
    p.add_argument("--pool-bias", action="store_true", help="add ln(196/p) to each pooled token's logit")
    p.add_argument("--chunk-size", type=int, default=None, help="chunked pre-fill: tokens per chunk (default: whole prompt at once)")
    p.add_argument("--assignment", default=None, help="per-head multi-policy assignment JSON (videoqa.assign_multipolicy); simulated by masks, KV accounted analytically")
    p.add_argument("--subset-ord", type=int, default=None, help="fixed seeded subset of the 3 ordering tasks: N/3 per task (e.g. 30 = 10 each)")
    p.add_argument("--subset", type=int, default=None, help="nested seeded subset of N questions split evenly over the tasks "
                   "(60 = 20 each; 100 = 34/33/33 incl. those 60; 150 = all retrieval); see videoqa/subsets.py")
    p.add_argument("--exclude-subset", type=int, default=None, help="drop the ids of nested subset M (extension runs: --subset 100 --exclude-subset 60)")
    args = p.parse_args()
    frames_per_video = args.frames or DEFAULT_FRAMES[args.dataset]

    if args.subset_ord:
        args.tasks = list(ORDERING)
    rows = load_rows(args.dataset, args.split, args.tasks, args.tries)
    if args.subset_ord:
        rows = fixed_subset(rows, args.subset_ord // len(ORDERING))
    if args.subset:
        keep = nested_subset_ids(rows, args.subset)
        rows = [r for r in rows if r["id"] in keep]
    if args.exclude_subset:
        if not args.subset or args.exclude_subset >= args.subset:
            p.error("--exclude-subset M needs --subset N with N > M")
        drop = nested_subset_ids(load_rows(args.dataset, args.split, args.tasks, args.tries), args.exclude_subset)
        rows = [r for r in rows if r["id"] not in drop]
    if args.limit:  # same subset every run, so configs answer the same questions
        rows = random.Random(0).sample(rows, min(args.limit, len(rows)))
    args.frames = frames_per_video
    sig = run_signature(args)
    asg_sha = file_sha(args.assignment)
    out = RESULTS_DIR / args.dataset / f"{args.name}_f{frames_per_video}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["id"], r["try"]) for r in check_resume(out, sig)}  # resume: skip rows already answered
    if all((r["id"], r["try"]) in done for r in rows):
        print(f"{out}: all {len(rows)} questions already answered with this configuration")
        return

    # MLX otherwise keeps freed buffers cached; on the 4-bit 7B that pushes a
    # 16 GB Mac into swap. Results unchanged.
    mx.set_cache_limit(1 << 30)

    model, processor = load(args.model)
    lm = model.language_model
    duo = args.sparsity is not None or args.duo_heads is not None
    mp = None
    if args.assignment:
        if duo or args.pooled_p or args.pool_razor or args.chunk_size:
            p.error("--assignment replaces --sparsity/--gates/--duo-heads/--pooled-p/--chunk-size")
        spec = json.loads(Path(args.assignment).read_text())
        policies = parse_policies(spec["policies"])
        mp = {"policies": policies, "assignment": spec["assignment"],
              "weights": assignment_weights(spec["assignment"], policies)}
        if len(spec["assignment"]) != len(lm.layers):
            p.error("assignment has the wrong number of layers")
    set_duo_attention(
        lm,
        duo,
        retrieval_heads=parse_heads(args.duo_heads, len(lm.layers)) if args.duo_heads else None,
        sink_size=args.sink_size,
        recent_size=args.recent_size,
        sparsity=args.sparsity,
        gates_path=args.gates,
    )
    if args.pool_razor:
        args.pooled_p = 1
    if args.pooled_p:
        if not duo:
            p.error("--pooled-p needs DuoAttention (--sparsity/--gates or --duo-heads)")
        if args.chunk_size:
            p.error("--pooled-p needs single-pass prefill (no --chunk-size)")
        mode = "razor" if args.pool_razor else "frames"
        set_pooled_branch(lm, args.pooled_p, args.pool_rope, args.pool_bias, mode)
        print(f"Pooled branch: mode={mode} p={args.pooled_p} rope={args.pool_rope} bias={args.pool_bias}")
    if mp is not None:
        print(f"Multi-policy assignment {args.assignment}: {spec['counts']} (kv fraction at eval length {spec['kv_fraction']:.4f})")
    elif duo:
        kept = sum(layer.self_attn.num_ret_heads for layer in lm.layers)
        print(f"DuoAttention: {kept}/{len(lm.layers) * lm.layers[0].self_attn.n_kv_heads} retrieval heads")
    else:
        print("Full attention")

    correct = total = 0
    with open(out, "a") as f:
        for n, row in enumerate(rows, 1):
            if (row["id"], row["try"]) in done:
                continue
            start = time.time()
            needles = row["needle_time"] if args.force_needles else ()
            frames = sample_frames(row["video_path"], frames_per_video, needles)
            extra = {}
            if mp is not None:
                pred, logits, extra, tokens = answer_assignment(model, processor, frames, row, mp)
                kv_bytes = extra.pop("kv_bytes")
            else:
                pred, logits, kv_bytes, tokens = answer(model, processor, frames, row, args.chunk_size)
            result = {
                "id": row["id"], "type": row["type"], "try": row["try"],
                "depth": row["depth"], "frames": frames_per_video, "tokens": tokens,
                "gt": row["answer"], "pred": pred, "logits": logits,
                "kv_bytes": kv_bytes, "seconds": round(time.time() - start, 2),
            }  # fmt: skip
            result.update(extra)
            result["run_sig"] = sig
            result["run_args"] = {"frames": frames_per_video, "subset": args.subset, "exclude_subset": args.exclude_subset,
                                  "subset_ord": args.subset_ord, "limit": args.limit, "assignment": args.assignment,
                                  "assignment_sha": asg_sha, "model": args.model}  # fmt: skip
            f.write(json.dumps(result) + "\n")
            f.flush()
            correct += pred == row["answer"]
            total += 1
            print(f"[{n}/{len(rows)}] {row['type']} {pred}/{row['answer']} "
                  f"acc {correct / total:.3f} {result['seconds']}s", flush=True)  # fmt: skip
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
