"""Measured prefill / decode latency and peak memory on a few VNBench
prompts at 64 frames, for full attention, DuoAttention (the real DuoKVCache,
--duo-assignment) and multi-policy assignments with C heads (--assignment:
the bounded per-policy cache in multipolicy.py, single-pass prefill).

  PYTHONPATH=mlx_vlm python -m videoqa.inference_efficiency --model ~/models/llava-onevision-qwen2-7b-ov-4bit \
    --duo-assignment results/multipolicy/duo_retrain/assign_B0.25.json --name duo_B0.25

Writes one json line per (config, prompt, chunk size) to
results/multipolicy/efficiency.jsonl. Peak memory is MLX's peak after the
video is encoded (vision tower excluded), i.e. LM weights + prefill + cache.
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx

from videoqa.inference import MODEL_ID, ROOT, build_question, chat_prompt, encode, fixed_subset, load_rows
from videoqa.frames import sample_frames

from mlx_vlm import load  # noqa: E402
from mlx_vlm.models.cache import cache_nbytes  # noqa: E402
from mlx_vlm.models.qwen2.duoattention.head_selection import set_duo_attention  # noqa: E402
from mlx_vlm.models.qwen2.duoattention.multipolicy import (  # noqa: E402
    assignment_weights,
    bounded_cache_nbytes,
    kv_dims,
    comp_spec_for_ids,
    multipolicy_forward,
    parse_policies,
)
from mlx_vlm.models.qwen2.duoattention.prefill import chunked_prefill  # noqa: E402


def measure(model, processor, row, frames, chunk, decode_tokens, mp=None, analytic=None):
    lm = model.language_model
    f = sample_frames(row["video_path"], frames)
    ids, embeds = encode(model, processor, f, chat_prompt(model, processor, build_question(row)))
    mx.eval(embeds)
    mx.synchronize()
    mx.reset_peak_memory()
    if mp is not None:  # bounded multi-policy cache
        cache = [{"bounded": True} for _ in lm.layers]
        comp = comp_spec_for_ids(ids, mp["policies"], model.config.video_token_index)
        step = lambda x, e=None: multipolicy_forward(lm, x, mp["weights"], mp["policies"], comp, input_embeddings=e,
                                                     checkpoint=False, hard=True, cache=cache)  # fmt: skip
        nbytes = lambda: bounded_cache_nbytes(cache)
    else:
        cache = lm.make_cache()
        nbytes = lambda: cache_nbytes(cache)
    t0 = time.time()
    if mp is not None:
        hidden = step(ids, embeds)[:, -1]
    else:
        hidden = chunked_prefill(lm, ids, cache, input_embeddings=embeds, chunk_size=chunk)
    mx.eval(hidden)
    t_prefill = time.time() - t0
    kv_prefill = nbytes()
    token = mx.array([[0]])
    t0 = time.time()
    for _ in range(decode_tokens):
        out = step(token) if mp is not None else lm.model(token, cache=cache)
        mx.eval(out)
    t_decode = (time.time() - t0) / decode_tokens
    L = ids.shape[1]
    out = {
        "tokens": L, "prefill_s": round(t_prefill, 2), "decode_ms_per_token": round(t_decode * 1000, 1),
        "peak_gib": round(mx.get_peak_memory() / 2**30, 3),
        "kv_mib_after_prefill": round(kv_prefill / 2**20, 2),
        "kv_mib_after_decode": round(nbytes() / 2**20, 2),
    }  # fmt: skip
    if analytic is not None:  # convention: S/C heads count sink + W (the window a decode step attends)
        for tag, n in (("after_prefill", L), ("after_decode", L + decode_tokens)):
            out[f"kv_mib_analytic_{tag}"] = round(analytic(n) / 2**20, 2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--name", required=True, help="config label, e.g. full or duo_B0.25")
    p.add_argument("--duo-assignment", default=None, help="assignment json: its R heads become retrieval heads (needs only R/S)")
    p.add_argument("--assignment", default=None, help="multi-policy assignment json (any policies): bounded cache, single-pass prefill")
    p.add_argument("--prompts", type=int, default=3)
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--chunks", type=int, nargs="+", default=[0, 4096], help="0 = single-pass prefill")
    p.add_argument("--decode-tokens", type=int, default=32)
    p.add_argument("--out", default=str(ROOT / "results/multipolicy/efficiency.jsonl"))
    a = p.parse_args()
    mx.set_cache_limit(1 << 30)
    model, processor = load(a.model)
    lm = model.language_model
    if a.duo_assignment:
        asg = json.loads(Path(a.duo_assignment).read_text())["assignment"]
        bad = {n for row in asg for n in row} - {"R", "S256"}
        if bad:
            p.error(f"only R and S256 heads have a real cache here (DuoKVCache, recent 256); got {sorted(bad)}")
        heads = [[h for h, n in enumerate(row) if n == "R"] for row in asg]
        set_duo_attention(lm, True, retrieval_heads=heads, sink_size=64, recent_size=256)
    mp = None
    head_dim, nkv = kv_dims(lm)
    per_tok = 2 * head_dim * 2  # K + V, fp16, per head per token
    nl = len(lm.layers)
    names = [["R"] * nkv for _ in range(nl)]  # full attention
    pols = parse_policies("R")
    if a.duo_assignment:
        names = json.loads(Path(a.duo_assignment).read_text())["assignment"]
        pols = parse_policies("R,S256")
    if a.assignment:
        spec = json.loads(Path(a.assignment).read_text())
        pols = parse_policies(spec["policies"])
        names = spec["assignment"]
        mp = {"policies": pols, "weights": assignment_weights(spec["assignment"], pols)}
        a.chunks = [0]  # summaries need whole segments: single-pass prefill only
    by = {p.name: p for p in pols}
    analytic = lambda n: per_tok * sum(by[x].kv_tokens(a.frames, n) for row in names for x in row)
    rows = fixed_subset(load_rows("vnbench", "test"), 20)[:: max(1, 60 // a.prompts)][: a.prompts]
    with open(a.out, "a") as f:
        for chunk in a.chunks:
            for i, row in enumerate(rows):
                r = measure(model, processor, row, a.frames, chunk or None, a.decode_tokens, mp, analytic)
                r = {"config": a.name, "id": row["id"], "frames": a.frames, "chunk": chunk,
                     "prefill": f"chunked {chunk}" if chunk else "single pass", "warmup": i == 0, **r}  # fmt: skip
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
