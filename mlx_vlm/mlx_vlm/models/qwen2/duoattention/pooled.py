"""Frame-pooled keys for streaming heads (training-free probe).

Streaming heads see only sink + recent tokens, so on a 64-frame video they are
nearly blind to the frames. This adds, per streaming head, p extra keys and
values per video frame: the mean of the frame's keys/values (p=1) or of each
2x2 spatial quadrant of its grid (p=4). A query sees a frame's pooled tokens
only once the frame is complete (query position > the frame's last token).

  pool_rope="post": average the keys after RoPE (each key keeps its own
      rotation, so fast-rotating dimensions mostly cancel).
  pool_rope="pre":  average the keys before RoPE, then rotate the mean as if it
      sat at the frame's middle position.
  p=2: means of the top and bottom halves of the grid.
  mode="razor": instead of per-frame tokens, ONE compensation token per
      streaming head (RazorAttention-style): the mean of every key/value the
      final query cannot see (positions sink .. L - recent - 1), visible to
      queries after the last frame. Simplification: earlier question tokens
      see it too, though a few of its tokens are still inside their window.
  log_bias: add ln(n) to a pooled token's logit, n = tokens averaged (196/p),
      so it gets the softmax weight of the n tokens it stands in for (with
      post-RoPE pooling q.k_mean is exactly the mean of their logits).

Opt-in: nothing changes unless `set_pooled_branch(lm, p>0, ...)` is called and
the frame layout is given with `set_pooled_frames` for each prompt.
"""

import math
from dataclasses import dataclass
from typing import Optional

import mlx.core as mx


@dataclass
class PooledConfig:
    p: int = 0  # pooled tokens per frame: 0 (off), 1, 2 or 4 (razor: 1)
    rope: str = "post"  # "post" or "pre"
    log_bias: bool = False
    mode: str = "frames"  # "frames" or "razor"


@dataclass
class FrameLayout:
    start: int  # position of the first video token
    n_frames: int
    side: int = 14  # each frame is a side x side grid of tokens, row-major

    @property
    def tokens_per_frame(self) -> int:
        return self.side * self.side


def set_pooled_branch(lm, p=0, rope="post", log_bias=False, mode="frames"):
    if p not in (0, 1, 2, 4):
        raise ValueError(f"pooled p must be 0, 1, 2 or 4, got {p}")
    if rope not in ("post", "pre"):
        raise ValueError(f"pool rope must be 'post' or 'pre', got {rope}")
    if mode not in ("frames", "razor"):
        raise ValueError(f"pool mode must be 'frames' or 'razor', got {mode}")
    if mode == "razor":
        p, rope = 1, "post"
    for layer in lm.layers:
        layer.self_attn.pooled = PooledConfig(p, rope, log_bias, mode)


def set_pooled_frames(lm, layout: Optional[FrameLayout]):
    for layer in lm.layers:
        layer.self_attn.pooled_frames = layout


def pool_frames(x: mx.array, layout: FrameLayout, p: int, first: int) -> mx.array:
    """x: (B, H, L, D) with the video's first token at index `first`.
    Returns (B, H, n_frames * p, D): per frame, its mean (p=1) or the means of
    its 4 quadrants (p=4, order: top-left, top-right, bottom-left, bottom-right).
    Means are taken in float32."""
    B, H, _, D = x.shape
    s, F = layout.side, layout.n_frames
    v = x[:, :, first : first + F * s * s].astype(mx.float32)
    if p == 1:
        out = v.reshape(B, H, F, s * s, D).mean(axis=3)
    elif p == 2:
        out = v.reshape(B, H, F, 2, s * s // 2, D).mean(axis=4).reshape(B, H, F * 2, D)
    elif p == 4:
        if s % 2:
            raise ValueError(f"p=4 needs an even grid side, got {s}")
        h = s // 2
        out = v.reshape(B, H, F, 2, h, 2, h, D).mean(axis=(4, 6))
        out = out.reshape(B, H, F * 4, D)
    else:
        raise ValueError(f"p must be 1, 2 or 4, got {p}")
    return out.astype(x.dtype)


def apply_rope_at(x: mx.array, positions: mx.array, rope) -> mx.array:
    """Rotate each token of x (..., N, D) to its own position (N,), the way
    `rope` (an nn.RoPE) would; used for pre-RoPE pooling."""
    dims = rope.dims
    if dims != x.shape[-1]:
        raise NotImplementedError("partial RoPE is not supported")
    half = dims // 2
    freqs = rope.base ** (-mx.arange(0, dims, 2, dtype=mx.float32) / dims)
    theta = (positions.astype(mx.float32) * rope.scale)[:, None] * freqs[None]  # (N, half)
    cos, sin = mx.cos(theta), mx.sin(theta)
    xf = x.astype(mx.float32)
    if rope.traditional:
        x1, x2 = xf[..., 0::2], xf[..., 1::2]
        out = mx.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
        out = out.reshape(x.shape)
    else:
        x1, x2 = xf[..., :half], xf[..., half:]
        out = mx.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return out.astype(x.dtype)


def pooled_kv(keys_post, keys_pre, values, layout, cfg, offset, rope, sink=0, recent=0):
    """Pooled keys/values for the new tokens of one forward call.

    keys_post / keys_pre / values: (B, H, L, D) for positions offset..offset+L-1.
    Returns (keys, values, visible_from, bias): visible_from[e] is the first
    position allowed to see pooled token e (one past its frame's last token).
    """
    tpf = layout.tokens_per_frame
    first = layout.start - offset
    if first < 0 or first + layout.n_frames * tpf > values.shape[2]:
        raise NotImplementedError(
            "the pooled branch needs the whole video in one forward call "
            "(single-pass prefill; no --chunk-size)"
        )
    if cfg.mode == "razor":
        L = values.shape[2]
        lo, hi = max(sink, offset), offset + L - recent  # what the last query can't see
        if hi - lo < 1:
            raise ValueError("razor mode: nothing is dropped")
        mean = lambda t: t[:, :, lo - offset : hi - offset].astype(mx.float32).mean(axis=2, keepdims=True).astype(t.dtype)
        visible_from = mx.array([max(hi, layout.start + layout.n_frames * tpf)])
        return mean(keys_post), mean(values), visible_from, (math.log(hi - lo) if cfg.log_bias else 0.0)
    pv = pool_frames(values, layout, cfg.p, first)
    if cfg.rope == "post":
        pk = pool_frames(keys_post, layout, cfg.p, first)
    else:
        pk = pool_frames(keys_pre, layout, cfg.p, first)
        mid = layout.start + mx.arange(layout.n_frames) * tpf + tpf // 2
        pk = apply_rope_at(pk, mx.repeat(mid, cfg.p), rope)
    ends = layout.start + (mx.arange(layout.n_frames) + 1) * tpf  # one past each frame
    visible_from = mx.repeat(ends, cfg.p)
    bias = math.log(tpf / cfg.p) if cfg.log_bias else 0.0
    return pk, pv, visible_from, bias
