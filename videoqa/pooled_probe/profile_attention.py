"""Experiment 1: where do the heads of the FULL-attention model put the
attention of the question tokens, and how much of it would a streaming head
(64 sink + 256 recent) throw away?

For every layer and query head, softmax(QK^T) is computed by hand for the
query positions after the video (question + answer position) against all keys,
and the mass is split into:
  sink    first 64 positions
  recent  each query's last 256 positions
  text    other text tokens outside sink and recent
  visual  video tokens outside sink and recent (what streaming loses)
  needle  the needle frame(s)' 196 tokens (any position)
The visual mass is further characterised: entropy over frames, entropy over
the 196 patches inside a frame, and whether the same patch indices win in
every frame.

  PYTHONPATH=mlx_vlm mlx_vlm/.venv/bin/python -m videoqa.pooled_probe.profile_attention \
    --gates mlx_vlm/mlx_vlm/models/qwen2/duoattention/runs/vnbench_f32_lam0.5/gates.npy
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_vlm import load
from mlx_vlm.models.qwen2.duoattention.head_selection import gates_to_retrieval_heads

from videoqa.frames import frame_indices, sample_frames, video_info
from videoqa.inference import MODEL_ID, build_question, chat_prompt, encode
from videoqa.vnbench.dataset import RETRIEVAL, load_vnbench

ROOT = Path(__file__).resolve().parents[2]
TOKENS_PER_FRAME = 196
SIDE = 14


def needle_frames(row, num_frames):
    """Indices (0..num_frames-1) of sampled frames that show a needle, with
    the plain even sampling the eval uses (needles are not forced in)."""
    total, fps = video_info(row["video_path"])
    idx = frame_indices(total, fps, num_frames)
    out = set()
    for t in row["needle_time"]:
        first = min(int(t * fps), total - 1)
        last = max(first, min(int((t + 1) * fps), total) - 1)
        out |= {j for j, i in enumerate(idx) if first <= i <= last}
    return sorted(out)


def entropy(p, axis=-1):
    p = np.clip(p, 1e-30, None)
    return -(p * np.log(p)).sum(axis)


def head_stats(A, q_pos, vs, n_frames, needles, sink, recent):
    """A: (H, Lq, K) float32 attention probs (numpy). Returns a list of dicts, one per head."""
    H, Lq, K = A.shape
    k = np.arange(K)[None]
    qp = q_pos[:, None]
    is_sink = k < sink
    is_recent = (k <= qp) & (qp - k < recent) & ~is_sink
    outside = ~is_sink & ~is_recent
    ve = vs + n_frames * TOKENS_PER_FRAME
    is_video = (k >= vs) & (k < ve)
    vis_out = outside & is_video  # (Lq, K)
    txt_out = outside & ~is_video

    sink_m = A[:, :, :sink].sum(-1)  # (H, Lq)
    recent_m = (A * is_recent[None]).sum(-1)
    text_m = (A * txt_out[None]).sum(-1)
    vis_m = (A * vis_out[None]).sum(-1)
    frames = A[:, :, vs:ve].reshape(H, Lq, n_frames, TOKENS_PER_FRAME)
    needle_m = frames[:, :, needles].sum((-1, -2)) if needles else None

    # Visual mass outside the window, averaged over queries: (H, F, 196)
    V = (A[:, :, vs:ve] * vis_out[None, :, vs:ve]).reshape(H, Lq, n_frames, TOKENS_PER_FRAME).mean(1)
    rows = []
    for h in range(H):
        v = V[h]
        tot = v.sum()
        r = {
            "sink": float(sink_m[h].mean()), "recent": float(recent_m[h].mean()),
            "text": float(text_m[h].mean()), "visual": float(vis_m[h].mean()),
            "visual_last": float(vis_m[h, -1]),  # answer position only
            "needle": float(needle_m[h].mean()) if needles else None,
            "needle_last": float(needle_m[h, -1]) if needles else None,
        }  # fmt: skip
        if tot > 0:
            fm = v.sum(1) / tot  # mass per frame
            hf = entropy(fm)
            order = np.sort(fm)[::-1]
            n80 = int(np.searchsorted(np.cumsum(order), 0.8) + 1)
            fr = v.sum(1)
            pd = v / np.clip(fr[:, None], 1e-30, None)  # per-frame patch dists
            hw = entropy(pd)  # (F,)
            hw_mean = float((fm * hw).sum())  # mass-weighted
            agg = v.sum(0) / tot  # patch index, summed over frames
            top10 = np.sort(agg)[::-1][:10].sum()
            # quadrant split of the (d) mass (what p=4 pooling keeps apart)
            quad = v.sum(0).reshape(2, 7, 2, 7).sum((1, 3)).reshape(-1) / tot
            # per-frame quadrant dists vs. patch dists: how much of the
            # within-frame structure the 4 quadrant means preserve
            hq = entropy(v.reshape(n_frames, 2, 7, 2, 7).sum((2, 4)).reshape(n_frames, 4) / np.clip(fr[:, None], 1e-30, None))
            r.update({
                "frame_entropy": float(hf), "eff_frames": float(math.exp(hf)), "frames_80": n80,
                "patch_entropy": hw_mean, "eff_patches": float(math.exp(hw_mean)),
                "agg_patch_entropy": float(entropy(agg)), "eff_patches_agg": float(math.exp(entropy(agg))),
                "top10_patch_share": float(top10), "quadrant_share": [round(float(x), 4) for x in quad],
                "quadrant_entropy": float((fm * hq).sum()),
            })  # fmt: skip
        rows.append(r)
    return rows


def profile(model, processor, row, num_frames, sink, recent, max_queries):
    frames = sample_frames(row["video_path"], num_frames)
    ids, embeds = encode(model, processor, frames, chat_prompt(model, processor, build_question(row)))
    vid = np.where(np.array(ids[0]) == model.config.video_token_index)[0]
    vs = int(vid[0])
    n_frames = (len(vid) - 1) // TOKENS_PER_FRAME  # one image_newline token after the frames
    assert n_frames == num_frames, (len(vid), num_frames)
    L = ids.shape[1]
    q0 = max(int(vid[-1]) + 1, L - max_queries)  # the tokens after the video
    q_pos = np.arange(q0, L)
    needles = needle_frames(row, num_frames)

    lm = model.language_model.model
    h = embeds
    per_layer = []
    for layer in lm.layers:
        attn = layer.self_attn
        x = layer.input_layernorm(h)
        B, _, _ = x.shape
        q = attn.q_proj(x).reshape(B, L, attn.n_heads, -1).transpose(0, 2, 1, 3)
        k = attn.k_proj(x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = attn.v_proj(x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q, k = attn.rope(q), attn.rope(k)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask="causal")
        h = h + attn.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))
        h = h + layer.mlp(layer.post_attention_layernorm(h))

        group = attn.n_heads // attn.n_kv_heads
        ql = q[0, :, q0:].astype(mx.float32) * attn.scale  # (H, Lq, D)
        kk = mx.repeat(k[0].astype(mx.float32), group, axis=0)  # (H, K, D)
        s = ql @ kk.transpose(0, 2, 1)
        causal = mx.arange(L)[None] <= mx.array(q_pos)[:, None]
        s = mx.where(causal[None], s, -mx.inf)
        A = mx.softmax(s, axis=-1)
        mx.eval(h, A)
        stats = head_stats(np.array(A), q_pos, vs, n_frames, needles, sink, recent)
        per_layer.append([dict(r, kv_head=i // group) for i, r in enumerate(stats)])
        del A, s
    return per_layer, {"tokens": L, "queries": len(q_pos), "video_start": vs, "needle_frames": needles}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--gates", required=True)
    p.add_argument("--sparsity", type=float, default=0.5)
    p.add_argument("--per-task", type=int, nargs=3, default=[7, 7, 6], help="questions for ret_edit1 ret_insert1 ret_insert2")
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--max-queries", type=int, default=64)
    p.add_argument("--out", default=str(ROOT / "results/pooled_probe/profile_05b.jsonl"))
    args = p.parse_args()
    mx.set_cache_limit(1 << 30)

    model, processor = load(args.model)
    n_layers = len(model.language_model.model.layers)
    ret = gates_to_retrieval_heads(mx.load(args.gates), args.sparsity)
    assert len(ret) == n_layers

    rows = load_vnbench("test", tasks=RETRIEVAL, tries=(0,))
    picked = []
    for task, n in zip(RETRIEVAL, args.per_task):
        t = [r for r in rows if r["type"] == task]
        picked += random.Random(0).sample(t, n)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in out.read_text().splitlines()}
    with open(out, "a") as f:
        for n, row in enumerate(picked, 1):
            if row["id"] in done:
                continue
            t0 = time.time()
            per_layer, meta = profile(model, processor, row, args.frames, 64, 256, args.max_queries)
            for li, heads in enumerate(per_layer):
                for qh, r in enumerate(heads):
                    kind = "retrieval" if r["kv_head"] in ret[li] else "streaming"
                    f.write(json.dumps({"id": row["id"], "type": row["type"], "depth": row["depth"],
                                        "layer": li, "q_head": qh, "kind": kind, **meta, **r}) + "\n")  # fmt: skip
            f.flush()
            print(f"[{n}/{len(picked)}] {row['id']} needles {meta['needle_frames']} "
                  f"q={meta['queries']} {time.time() - t0:.1f}s", flush=True)  # fmt: skip
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
