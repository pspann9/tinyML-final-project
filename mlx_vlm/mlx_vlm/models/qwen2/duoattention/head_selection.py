import json
import random
from pathlib import Path

import mlx.core as mx

from ..language import Attention, DuoAttention, head_layout, permuted_projections

# train.py saves gates to runs/<run_name>/gates.npy, e.g. runs/lam0.5/gates.npy
RUNS_DIR = Path(__file__).resolve().parent / "runs"

def set_duo_attention(
    language_model,
    enabled,
    retrieval_heads=None,
    sink_size=64,
    recent_size=256,
    sparsity=None,
    gates_path=None,
):
    if retrieval_heads is not None and sparsity is not None:
        raise ValueError("pass retrieval_heads or sparsity, not both")
    if enabled and sparsity is not None:
        if gates_path is None:
            raise ValueError("sparsity needs gates_path, e.g. RUNS_DIR / 'lam0.5' / 'gates.npy'")
        retrieval_heads = gates_to_retrieval_heads(mx.load(str(gates_path)), sparsity)

    layers = language_model.layers
    if retrieval_heads is not None and len(retrieval_heads) != len(layers):
        raise ValueError(
            f"expected {len(layers)} retrieval_heads entries (one per layer), "
            f"got {len(retrieval_heads)}"
        )

    if enabled and retrieval_heads is not None:
        # Check every layer first, so bad heads leave the model untouched.
        n_kv = layers[0].self_attn.n_kv_heads
        for heads in retrieval_heads:
            heads = [int(h) for h in heads]
            if len(set(heads)) != len(heads) or any(h < 0 or h >= n_kv for h in heads):
                raise ValueError(f"retrieval heads must be unique KV head indices, got {heads}")
        # Dry run of any weight reordering (lazy, nothing is computed), so a
        # layer that can't be reordered fails before any layer has changed.
        for layer, heads in zip(layers, retrieval_heads):
            attn = layer.self_attn
            current = attn._kv_order if isinstance(attn, DuoAttention) else tuple(range(n_kv))
            new_order, _ = head_layout(current, [int(h) for h in heads])
            if new_order is not None:
                permuted_projections(attn, current, new_order)

    for i, layer in enumerate(layers):
        old = layer.self_attn
        # Can switch back and forth between the original and the
        # DuoAttention version without reloading the model.
        if not enabled and isinstance(old, DuoAttention):
            old.restore_head_order()  # the projections are shared below
        if enabled:
            attn = old if isinstance(old, DuoAttention) else DuoAttention(layer.args)
        else:
            attn = old if type(old) is Attention else Attention(layer.args)

        if attn is not old:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "rope"):
                setattr(attn, name, getattr(old, name))
            layer.self_attn = attn

        # Only after the model's projections are in place: setting the heads
        # may reorder the weights.
        if enabled:
            attn.sink_size = sink_size
            attn.recent_size = recent_size
            if retrieval_heads is not None:
                attn.set_retrieval_heads(retrieval_heads[i])
        layer.use_duo = enabled


def gates_to_retrieval_heads(gates, sparsity):
    if not 0.0 <= sparsity <= 1.0:
        raise ValueError(f"sparsity must be in [0, 1], got {sparsity}")
    gates = mx.array(gates)
    num_layers, n_kv = gates.shape
    num_retrieval = round((1.0 - sparsity) * num_layers * n_kv)

    flat = gates.reshape(-1).tolist()
    ranked = sorted(range(len(flat)), key=lambda i: -flat[i])
    heads = [[] for _ in range(num_layers)]
    for i in sorted(ranked[:num_retrieval]):
        heads[i // n_kv].append(i % n_kv)
    return heads


def random_retrieval_heads(num_layers, n_kv_heads, num_retrieval, seed=0):
    picks = random.Random(seed).sample(range(num_layers * n_kv_heads), num_retrieval)
    heads = [[] for _ in range(num_layers)]
    for i in sorted(picks):
        heads[i // n_kv_heads].append(i % n_kv_heads)
    return heads


def save_retrieval_heads(heads, path):
    Path(path).write_text(json.dumps(heads))

def load_retrieval_heads(path):
    return json.loads(Path(path).read_text())

if __name__ == "__main__":
    # Write a --duo-heads JSON from trained gates:
    #   python -m mlx_vlm.models.qwen2.duoattention.head_selection --sparsity 0.5
    import argparse

    parser = argparse.ArgumentParser(description="Trained gates -> retrieval heads JSON")
    parser.add_argument("--gates", required=True, help="e.g. .../duoattention/runs/lam0.5/gates.npy")
    parser.add_argument("--sparsity", type=float, required=True, help="fraction of heads made streaming")
    parser.add_argument("--random", action="store_true", help="random heads at the same count (baseline)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    gates = mx.load(args.gates)
    heads = gates_to_retrieval_heads(gates, args.sparsity)
    if args.random:
        count = sum(len(h) for h in heads)
        heads = random_retrieval_heads(*gates.shape, count, seed=args.seed)

    name = f"heads_{'random_' if args.random else ''}sparsity{args.sparsity:g}.json"
    out = Path(args.out) if args.out else Path(args.gates).parent / name  # next to the gates
    save_retrieval_heads(heads, out)
    total = gates.shape[0] * gates.shape[1]
    print(f"{sum(len(h) for h in heads)}/{total} retrieval heads -> {out}")
    print(heads)
