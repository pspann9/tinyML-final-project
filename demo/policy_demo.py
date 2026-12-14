"""Answer one VNBench question with full attention, DuoAttention and the
4-type (R/S/C/D) model, each with its real KV cache, and print the answer,
cache size, prefill time, decode speed and peak memory side by side.

Run from the project root (loads the 7B once, a few minutes in all):
  mlx_vlm/.venv/bin/python demo/policy_demo.py

Caches are the ones from the efficiency runs: the standard KV cache (full),
DuoKVCache (DuoAttention: R heads keep everything, S heads 64 sink + 256
recent tokens) and the bounded per-policy cache (4-type). All use single-pass
prefill. The answer is the option letter with the highest first-token logit,
as in the evals; decode speed is then timed over 32 greedy steps.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mlx_vlm"))

DEFAULT_ID = "10734790773_ord_edit1"
MP = ROOT / "results" / "multipolicy"
DUO = MP / "duo_retrain" / "assign_B0.25.json"
FOUR = MP / "exp1_4types" / "assign_B0.25.json"
LETTERS = "ABCD"


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    return [v / sum(e) for v in e]


def find_row(qid):
    from videoqa.vnbench.dataset import ORDERING, RETRIEVAL, load_vnbench

    rows = load_vnbench("test", tasks=RETRIEVAL + ORDERING, tries=(0,))
    match = [r for r in rows if r["id"] == qid]
    if not match:
        raise SystemExit(f"{qid}: not a VNBench test question")
    return match[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--id", default=DEFAULT_ID, help="VNBench test question id (try 0)")
    p.add_argument("--model", default=str(Path.home() / "models/llava-onevision-qwen2-7b-ov-4bit"))
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--decode-tokens", type=int, default=32, help="decode steps timed per method")
    args = p.parse_args()

    import mlx.core as mx

    from mlx_vlm import load
    from mlx_vlm.models.cache import cache_nbytes
    from mlx_vlm.models.qwen2.duoattention.head_selection import set_duo_attention
    from mlx_vlm.models.qwen2.duoattention.multipolicy import (
        assignment_weights,
        bounded_cache_nbytes,
        comp_spec_for_ids,
        multipolicy_forward,
        parse_policies,
    )
    from mlx_vlm.models.qwen2.duoattention.prefill import chunked_prefill
    from videoqa.frames import sample_frames
    from videoqa.inference import build_question, chat_prompt, encode

    row = find_row(args.id)
    mx.set_cache_limit(1 << 30)  # keeps the 7B out of swap on a 16 GB Mac
    print("Loading model ...", flush=True)
    model, processor = load(args.model)
    lm = model.language_model
    tok = processor.tokenizer
    letter_ids = [tok.encode(l, add_special_tokens=False)[0] for l in LETTERS[: len(row["options"])]]
    n_kv = lm.layers[0].self_attn.n_kv_heads

    t0 = time.time()
    frames = sample_frames(row["video_path"], args.frames)
    ids, embeds = encode(model, processor, frames, chat_prompt(model, processor, build_question(row)))
    mx.eval(embeds)
    t_video = time.time() - t0
    print(f"Video encoded: {args.frames} frames, {ids.shape[1]:,} prompt tokens ({t_video:.1f} s)", flush=True)

    # Warm-up: the first language-model pass also reads the weights in from
    # disk, which would otherwise be counted in the first method's prefill.
    print("Warming up ...", flush=True)
    warm = lm.make_cache()
    mx.eval(chunked_prefill(lm, ids[:, :2048], warm, input_embeddings=embeds[:, :2048], chunk_size=None))
    del warm

    def to_logits(h):
        h = h.reshape(-1, h.shape[-1])[-1:]
        out = lm.model.embed_tokens.as_linear(h) if lm.config.tie_word_embeddings else lm.lm_head(h)
        return out[0].astype(mx.float32)

    def run(name, spec):
        """spec: None (full), ("duo", assignment) or ("mp", assignment)."""
        set_duo_attention(lm, False)  # original head order
        mp = None
        if spec and spec[0] == "duo":
            heads = [[h for h, n in enumerate(layer) if n == "R"] for layer in spec[1]["assignment"]]
            set_duo_attention(lm, True, retrieval_heads=heads, sink_size=64, recent_size=256)
        if spec and spec[0] == "mp":
            pols = parse_policies(spec[1]["policies"])
            mp = (pols, assignment_weights(spec[1]["assignment"], pols))
        print(f"Running {name} ...", end=" ", flush=True)
        mx.synchronize()
        mx.clear_cache()
        mx.reset_peak_memory()
        if mp is not None:
            cache = [{"bounded": True} for _ in lm.layers]
            comp = comp_spec_for_ids(ids, mp[0], model.config.video_token_index)
            step = lambda x, e=None: multipolicy_forward(lm, x, mp[1], mp[0], comp, input_embeddings=e,
                                                         checkpoint=False, hard=True, cache=cache)  # fmt: skip
            nbytes = lambda: bounded_cache_nbytes(cache)
        else:
            cache = lm.make_cache()
            step = lambda x, e=None: lm.model(x, cache=cache)
            nbytes = lambda: cache_nbytes(cache)

        t0 = time.time()
        if mp is not None:
            hidden = step(ids, embeds)
        else:
            hidden = chunked_prefill(lm, ids, cache, input_embeddings=embeds, chunk_size=None)
        logits = to_logits(hidden)
        mx.eval(logits)
        t_prefill = time.time() - t0
        kv = nbytes()

        option_logits = logits[mx.array(letter_ids)].tolist()
        pred = LETTERS[max(range(len(option_logits)), key=option_logits.__getitem__)]

        # Decode speed: feed the model its own greedy tokens (the first step,
        # which also sets up the decode path, is not timed), as in the
        # efficiency runs.
        nxt = mx.argmax(logits).reshape(1, 1)
        mx.eval(to_logits(step(nxt)))
        t0 = time.time()
        for _ in range(args.decode_tokens):
            nxt = mx.argmax(to_logits(step(nxt))).reshape(1, 1)
            mx.eval(nxt)
        t_decode = (time.time() - t0) / args.decode_tokens
        p_right = softmax(option_logits)[LETTERS.index(row["answer"])]
        print(f"answer {pred} ({'right' if pred == row['answer'] else 'wrong'}), KV {kv / 2**20:.0f} MB, "
              f"prefill {t_prefill:.1f} s, decode {t_decode * 1000:.1f} ms/token", flush=True)
        return {"name": name, "pred": pred, "p": p_right, "kv": kv, "prefill": t_prefill,
                "decode_ms": t_decode * 1000, "peak": mx.get_peak_memory()}  # fmt: skip

    duo, four = json.loads(DUO.read_text()), json.loads(FOUR.read_text())
    # 4-type before DuoAttention: the bounded cache needs the original head order.
    results = [run("Full attention", None), run("4-type (R/S/C/D)", ("mp", four)), run("DuoAttention (R/S)", ("duo", duo))]
    results = [results[0], results[2], results[1]]
    heads = {"Full attention": f"{len(lm.layers) * n_kv}/0/0/0",
             "DuoAttention (R/S)": "/".join(str(duo["type_counts"].get(k, 0)) for k in "RSCD"),
             "4-type (R/S/C/D)": "/".join(str(four["type_counts"].get(k, 0)) for k in "RSCD")}  # fmt: skip

    print(f"\nVNBench {row['type']} question {row['id']}")
    print(f"video: data/vnbench/VNBench_new/{row['id']}.mp4  ({args.frames} frames, {ids.shape[1]:,} prompt tokens)")
    print(f"\nQ: {row['question']}")
    for l, o in zip(LETTERS, row["options"]):
        print(f"   {l}. {o}")
    print(f"Correct answer: {row['answer']}   (secret words shown at {row['needle_time']} s)\n")
    full = results[0]["kv"]
    print(f"{'Method':<20} {'Heads R/S/C/D':>13} {'KV cache':>10} {'of full':>8} {'Prefill':>8} {'Decode':>11} "
          f"{'Peak mem':>9}   {'Answer':<8} {'P(correct)':>10}")
    print("-" * 110)
    for r in results:
        mark = "right" if r["pred"] == row["answer"] else "WRONG"
        print(f"{r['name']:<20} {heads[r['name']]:>13} {r['kv'] / 2**20:>7.0f} MB {r['kv'] / full:>8.1%} "
              f"{r['prefill']:>6.1f} s {r['decode_ms']:>6.1f} ms/t {r['peak'] / 2**30:>5.2f} GiB   "
              f"{r['pred']} {mark:<6} {r['p']:>10.2f}")
    print("\nKV cache: measured after prefill (fp16 K and V, all 28 layers). Decode: mean of "
          f"{args.decode_tokens} steps. Peak mem: language model weights + prefill + cache.\n")


if __name__ == "__main__":
    main()
