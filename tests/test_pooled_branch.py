"""Pooled-frame branch for streaming heads (duoattention/pooled.py): checked
against an independent dense oracle, for prefill (with and without a cache)
and the decode step after it. Off by default: p=0 must change nothing."""

import math

import mlx.core as mx
import mlx.nn as nn
import pytest

from .duo_reference import causal_allowed, close, config, streaming_allowed
from mlx_vlm.models.cache import DuoKVCache
from mlx_vlm.models.qwen2.duoattention.pooled import (
    FrameLayout,
    PooledConfig,
    apply_rope_at,
    pool_frames,
)
from mlx_vlm.models.qwen2.duoattention.streaming import streaming_attention
from mlx_vlm.models.qwen2.language import Attention, DuoAttention

SINK, RECENT = 3, 5
LAYOUT = FrameLayout(start=2, n_frames=3, side=4)  # 16 tokens per frame
L = LAYOUT.start + LAYOUT.n_frames * 16 + 6  # 6 text tokens after the video


def make_pair(heads=8, kv_heads=4, head_dim=8, seed=0):
    mx.random.seed(seed)
    cfg = config(heads, kv_heads, head_dim)
    base = Attention(cfg)
    for proj in (base.q_proj, base.k_proj, base.v_proj):
        proj.bias = mx.random.normal(proj.bias.shape)
    duo = DuoAttention(cfg)
    duo.update(base.parameters())  # a copy: reordering duo's heads must not touch base
    duo.sink_size, duo.recent_size = SINK, RECENT
    mx.eval(base.parameters(), duo.parameters())
    return base, duo, cfg


def oracle_pool(t, layout, p):
    """(B, H, n_frames * p, D), written out frame by frame and quadrant by quadrant."""
    s, out = layout.side, []
    for f in range(layout.n_frames):
        a = layout.start + f * s * s
        grid = t[:, :, a : a + s * s].reshape(t.shape[0], t.shape[1], s, s, -1)
        if p == 1:
            out.append(grid.mean(axis=(2, 3))[:, :, None])
        elif p == 2:
            for r in range(2):
                out.append(grid[:, :, r * s // 2 : (r + 1) * s // 2].mean(axis=(2, 3))[:, :, None])
        else:
            h = s // 2
            for r in range(2):
                for c in range(2):
                    out.append(grid[:, :, r * h : (r + 1) * h, c * h : (c + 1) * h].mean(axis=(2, 3))[:, :, None])
    return mx.concatenate(out, axis=2)


def reference(attn, x, ret, layout, cfg):
    """Dense float32 oracle from the original-order projections."""
    B, n, _ = x.shape
    H, KV = attn.n_heads, attn.n_kv_heads
    group = H // KV
    q = attn.q_proj(x).reshape(B, n, H, -1).transpose(0, 2, 1, 3)
    k_pre = attn.k_proj(x).reshape(B, n, KV, -1).transpose(0, 2, 1, 3)
    v = attn.v_proj(x).reshape(B, n, KV, -1).transpose(0, 2, 1, 3)
    q, k = attn.rope(q), attn.rope(k_pre)
    q, k, k_pre, v = (t.astype(mx.float32) for t in (q, k, k_pre, v))
    tpf = layout.tokens_per_frame
    if cfg.mode == "razor":  # one token: mean of what the prefill's last query can't see
        lo, hi = SINK, L - RECENT
        pk, pv = k[:, :, lo:hi].mean(axis=2, keepdims=True), v[:, :, lo:hi].mean(axis=2, keepdims=True)
        ends = [max(hi, layout.start + layout.n_frames * tpf)]
        bias = math.log(hi - lo) if cfg.log_bias else 0.0
    else:
        pv = oracle_pool(v, layout, cfg.p)
    if cfg.mode == "razor":
        pass
    elif cfg.rope == "post":
        pk = oracle_pool(k, layout, cfg.p)
    else:  # rotate each pooled key on its own, with the model's RoPE
        raw = oracle_pool(k_pre, layout, cfg.p)
        pk = mx.concatenate(
            [attn.rope(raw[:, :, e : e + 1], offset=layout.start + (e // cfg.p) * tpf + tpf // 2) for e in range(raw.shape[2])],
            axis=2,
        )
    if cfg.mode != "razor":
        ends = [layout.start + (e // cfg.p + 1) * tpf for e in range(pk.shape[2])]
        bias = math.log(tpf / cfg.p) if cfg.log_bias else 0.0
    pooled_ok = mx.arange(n)[:, None] >= mx.array(ends)[None]  # (n, E)

    full, stream = causal_allowed(n), streaming_allowed(n, SINK, RECENT)
    outs = []
    for h in range(H):
        kv = h // group
        s = (q[:, h] @ k[:, kv].transpose(0, 2, 1)) * attn.scale
        if kv in ret:
            w = mx.softmax(mx.where(full, s, -mx.inf), axis=-1)
            outs.append(w @ v[:, kv])
        else:
            sp = (q[:, h] @ pk[:, kv].transpose(0, 2, 1)) * attn.scale + bias
            s = mx.concatenate([mx.where(stream, s, -mx.inf), mx.where(pooled_ok, sp, -mx.inf)], axis=-1)
            w = mx.softmax(s, axis=-1)
            outs.append(w @ mx.concatenate([v[:, kv], pv[:, kv]], axis=1))
    out = mx.stack(outs, axis=1).astype(x.dtype).transpose(0, 2, 1, 3).reshape(B, n, -1)
    return attn.o_proj(out)


CONFIGS = [PooledConfig(p, r, b) for p in (1, 2, 4) for r in ("post", "pre") for b in (False, True)]
CONFIGS += [PooledConfig(1, "post", b, "razor") for b in (False, True)]
RETS = [(), (1,), (0, 2), (1, 2, 3)]


def test_pool_frames_matches_loops():
    x = mx.random.normal((1, 2, L, 8))
    for p in (1, 2, 4):
        assert close(pool_frames(x, LAYOUT, p, LAYOUT.start), oracle_pool(x, LAYOUT, p), 1e-5)


@pytest.mark.parametrize("traditional", [False, True])
def test_apply_rope_at_matches_nn_rope(traditional):
    rope = nn.RoPE(16, traditional=traditional, base=10000)
    x = mx.random.normal((1, 2, 9, 16))
    assert close(apply_rope_at(x, mx.arange(9) + 37, rope), rope(x, offset=37), 1e-4)


@pytest.mark.parametrize("block", [512, 7, 3])
def test_streaming_attention_extra_keys_match_dense(block):
    q, k, v = (mx.random.normal((1, n, 30, 8)) for n in (4, 2, 2))
    ek, ev = mx.random.normal((1, 2, 5, 8)), mx.random.normal((1, 2, 5, 8))
    vis = mx.array([3, 10, 10, 20, 31])
    got = streaming_attention(q, k, v, 8**-0.5, 4, 6, block, ek, ev, vis, 0.7)
    base = mx.where(streaming_allowed(30, 4, 6), 0.0, -mx.inf)
    extra = mx.where(mx.arange(30)[:, None] >= vis[None], 0.7, -mx.inf)
    mask = mx.concatenate([base, extra], axis=1)
    want = mx.fast.scaled_dot_product_attention(
        q, mx.concatenate([k, ek], 2), mx.concatenate([v, ev], 2), scale=8**-0.5, mask=mask
    )
    assert close(got, want, 1e-5)


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"{c.mode}-p{c.p}-{c.rope}-{'bias' if c.log_bias else 'nobias'}")
@pytest.mark.parametrize("ret", RETS, ids=str)
def test_prefill_and_decode_match_oracle(cfg, ret):
    base, duo, mcfg = make_pair()
    duo.set_retrieval_heads(ret)
    duo.pooled, duo.pooled_frames = cfg, LAYOUT
    x = mx.random.normal((1, L + 1, mcfg.hidden_size))
    want = reference(base, x, ret, LAYOUT, cfg)

    assert close(duo(x[:, :L], mask="causal"), want[:, :L])  # no cache
    cache = DuoKVCache(SINK, RECENT)
    assert close(duo(x[:, :L], mask="causal", cache=cache), want[:, :L])
    cache.compact()
    if len(ret) < 4:
        E = 1 if cfg.mode == "razor" else LAYOUT.n_frames * cfg.p
        assert cache.pooled[0].shape == (1, 4 - len(ret), E, 8)
        hd, n_str = 8, 4 - len(ret)
        assert cache.nbytes == cache.retrieval.nbytes + cache.streaming.nbytes + 2 * n_str * E * hd * 4
    assert close(duo(x[:, L:], cache=cache), want[:, L:])  # decode step


def test_p0_changes_nothing():
    base, duo, mcfg = make_pair()
    duo.set_retrieval_heads((1,))
    x = mx.random.normal((1, L, mcfg.hidden_size))
    plain = duo(x, mask="causal")
    duo.pooled_frames = LAYOUT  # layout given but p=0
    assert mx.array_equal(duo(x, mask="causal"), plain).item()
    cache = DuoKVCache(SINK, RECENT)
    duo(x, mask="causal", cache=cache)
    assert cache.pooled is None


def test_needs_whole_video_in_one_call():
    _, duo, mcfg = make_pair()
    duo.set_retrieval_heads((1,))
    duo.pooled, duo.pooled_frames = PooledConfig(1), LAYOUT
    with pytest.raises(NotImplementedError):
        duo(mx.random.normal((1, 20, mcfg.hidden_size)), cache=DuoKVCache(SINK, RECENT))
