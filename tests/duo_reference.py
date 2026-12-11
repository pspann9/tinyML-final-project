"""Shared helpers for the DuoAttention reorder / chunked-prefill tests.

`reference_attention` is an independent oracle: dense per-head masks and a
float32 softmax, computed from the ORIGINAL (unpermuted) projections, sharing no
code with DuoAttention's head slicing, its caches or MLX's fused attention.
"""

import sys
from pathlib import Path

# Import the mlx_vlm package from this repo (as tests/conftest.py does).
_PKG = str(Path(__file__).resolve().parents[1] / "mlx_vlm")
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

import mlx.core as mx  # noqa: E402

from mlx_vlm.models.llava_onevision.config import TextConfig  # noqa: E402


def config(heads=8, kv_heads=4, head_dim=8, layers=2, vocab=100):
    return TextConfig(
        hidden_size=heads * head_dim,
        num_hidden_layers=layers,
        intermediate_size=64,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        vocab_size=vocab,
    )


def streaming_allowed(n, sink, recent):
    q = mx.arange(n)[:, None]
    k = mx.arange(n)[None]
    return (q >= k) & ((k < sink) | (q - k < recent))


def causal_allowed(n):
    return mx.arange(n)[:, None] >= mx.arange(n)[None]


def reference_attention(attn, x, retrieval_heads, sink, recent):
    """What DuoAttention should output, from scratch.

    `attn` must hold the projections in their original head order (a plain
    Attention, or a DuoAttention after restore_head_order).
    """
    B, L, _ = x.shape
    H, KV = attn.n_heads, attn.n_kv_heads
    group = H // KV
    q = attn.q_proj(x).reshape(B, L, H, -1).transpose(0, 2, 1, 3)
    k = attn.k_proj(x).reshape(B, L, KV, -1).transpose(0, 2, 1, 3)
    v = attn.v_proj(x).reshape(B, L, KV, -1).transpose(0, 2, 1, 3)
    q, k = attn.rope(q), attn.rope(k)
    q, k, v = (t.astype(mx.float32) for t in (q, k, v))

    full, stream = causal_allowed(L), streaming_allowed(L, sink, recent)
    outs = []
    for h in range(H):
        kv = h // group
        allowed = full if kv in retrieval_heads else stream
        scores = (q[:, h] @ k[:, kv].transpose(0, 2, 1)) * attn.scale
        scores = mx.where(allowed, scores, -mx.inf)
        outs.append(mx.softmax(scores, axis=-1) @ v[:, kv])
    out = mx.stack(outs, axis=1).astype(x.dtype)
    out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
    return attn.o_proj(out)


def run_chunks(attn, x, cache, chunks):
    """Feed x through `attn` with a cache, `chunks` tokens at a time."""
    outputs, start = [], 0
    for n in chunks:
        mask = "causal" if n > 1 else None
        outputs.append(attn(x[:, start : start + n], mask=mask, cache=cache))
        start += n
    assert start == x.shape[1]
    return mx.concatenate(outputs, axis=1)


def close(a, b, tol=1e-4):
    return mx.allclose(a.astype(mx.float32), b.astype(mx.float32), atol=tol, rtol=tol).item()
