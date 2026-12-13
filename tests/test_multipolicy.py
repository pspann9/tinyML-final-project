"""Multi-policy gates (duoattention/multipolicy.py), on small random tensors,
on the CPU. Each branch is checked against an independent dense float32
oracle; C(global) / C(frame) against the probe's razor / p=1 code."""

import json
from pathlib import Path
import math

import mlx.core as mx
import numpy as np
import pytest

from .duo_reference import config
from mlx_vlm.models.qwen2.duoattention.multipolicy import (
    GateSpec,
    Policy,
    assignment_weights,
    build_comp_spec,
    compensation_kv,
    expected_memory,
    group_frames,
    hard_assignment,
    mixed_local_attention,
    multipolicy_attention,
    parse_policies,
    policy_costs,
    text_frame_spans,
    video_frame_spans,
)
from mlx_vlm.models.qwen2.duoattention.pooled import FrameLayout, PooledConfig, pooled_kv
from mlx_vlm.models.qwen2.duoattention.streaming import streaming_attention
from mlx_vlm.models.qwen2.language import Attention

mx.set_default_device(mx.cpu)

SINK, W, TPF, START, F = 3, 10, 16, 5, 5
L = START + F * TPF + 7  # 7 text tokens after the video
SPANS = video_frame_spans(START, F, TPF)
POLICIES = parse_policies("R,S10,C10:global,C10:4frames,C10:frame,C10:strided16,S6,C6:frame")
LOCAL = [p for p in POLICIES if p.kind != "R"]


def rand_qkv(H=4, Hkv=2, D=8, length=L, seed=0):
    mx.random.seed(seed)
    q = mx.random.normal((1, H, length, D))
    k = mx.random.normal((1, Hkv, length, D))
    v = mx.random.normal((1, Hkv, length, D))
    return q, k, v


def oracle_segments(policy, spans, length, sink):
    """[(positions, visible_from)] written out directly from the definition."""
    if policy.kind != "C":
        return []
    n = len(spans)
    if policy.grouping == "global":
        groups = [list(range(n))]
    elif policy.grouping == "frame":
        groups = [[f] for f in range(n)]
    elif policy.grouping == "4frames":
        groups = [list(range(f, min(n, f + 4))) for f in range(0, n, 4)]
    else:
        groups = [[f for f in range(n) if f % 16 == j] for j in range(min(16, n))]
    out = []
    for g in groups:
        pos = [p for f in g for p in range(*spans[f]) if sink <= p < length]
        if pos:
            out.append((pos, max(pos) + 1))
    return out


def dense_policy(q, k, v, scale, sink, policy, spans):
    """(B, H, L, D) float32: one policy for every head, dense masks."""
    B, H, Lq, D = q.shape
    G = H // k.shape[1]
    qi = np.arange(Lq)[:, None]
    ki = np.arange(Lq)[None]
    if policy.kind == "R":
        allowed = qi >= ki
    else:
        allowed = (qi >= ki) & ((ki < sink) | (qi - ki < policy.window))
    segs = oracle_segments(policy, spans, Lq, sink)
    outs = []
    for h in range(H):
        kh, vh = k[:, h // G].astype(mx.float32), v[:, h // G].astype(mx.float32)
        s = (q[:, h].astype(mx.float32) @ kh.swapaxes(-1, -2)) * scale
        s = mx.where(mx.array(allowed), s, -mx.inf)
        vals = vh
        for pos, vis in segs:
            idx = mx.array(pos)
            km, vm = kh[:, idx].mean(axis=1), vh[:, idx].mean(axis=1)  # (B, D)
            col = (q[:, h].astype(mx.float32) @ km[..., None]) * scale + math.log(len(pos))
            col = mx.where(mx.array(np.arange(Lq) >= vis)[:, None], col, -mx.inf)
            s = mx.concatenate([s, col], axis=-1)
            vals = mx.concatenate([vals, vm[:, None]], axis=1)
        outs.append(mx.softmax(s, axis=-1) @ vals)
    return mx.stack(outs, axis=1)


def run_local(q, k, v, weights, policies=LOCAL, spans=SPANS, block=8, sink=SINK):
    comp = build_comp_spec(spans, q.shape[2], policies, sink)
    ck = cv = None
    if comp is not None:
        ck, cv = compensation_kv(k, v, comp)
    return mixed_local_attention(
        q, k, v, 0.35, sink, [p.window for p in policies], weights, ck, cv, comp, block
    )


@pytest.mark.parametrize("block", [8, 23, 512])
@pytest.mark.parametrize("pi", range(len(LOCAL)))
def test_one_hot_branch_matches_dense(pi, block):
    q, k, v = rand_qkv()
    w = mx.zeros((2, len(LOCAL)))
    w[:, pi] = 1.0
    out = run_local(q, k, v, w, block=block)
    ref = dense_policy(q, k, v, 0.35, SINK, LOCAL[pi], SPANS)
    assert mx.allclose(out, ref, atol=1e-5).item()


def test_soft_mix_and_gqa_match_dense():
    """Different weights per KV head; heads of a group share them."""
    H, Hkv = 6, 3
    q, k, v = rand_qkv(H, Hkv)
    w = mx.softmax(mx.random.normal((Hkv, len(LOCAL)), key=mx.random.key(1)) * 2, axis=-1)
    out = run_local(q, k, v, w)
    refs = [dense_policy(q, k, v, 0.35, SINK, p, SPANS) for p in LOCAL]
    G = H // Hkv
    wq = mx.repeat(w, G, axis=0)  # (H, P): head h uses KV head h // G
    ref = sum(wq[:, i].reshape(1, H, 1, 1) * r for i, r in enumerate(refs))
    assert mx.allclose(out, ref, atol=1e-5).item()


def test_compensation_is_causal():
    """Changing tokens at positions >= t never changes outputs before t."""
    q, k, v = rand_qkv()
    w = mx.ones((2, len(LOCAL))) / len(LOCAL)
    base = run_local(q, k, v, w)
    for t in [START + TPF - 1, START + TPF, START + 3 * TPF + 2, L - 3]:
        k2, v2 = mx.array(k), mx.array(v)
        k2[:, :, t:] = 7.0
        v2[:, :, t:] = -9.0
        out = run_local(q, k2, v2, w)
        assert mx.allclose(out[:, :, :t], base[:, :, :t], atol=1e-6).item(), t


def test_visibility_boundaries():
    comp = build_comp_spec(SPANS, L, parse_policies("C10:frame"), SINK)
    assert comp.visible_from.tolist() == [e for _, e in SPANS]
    assert comp.sizes == [TPF] * F
    # Sinks are excluded from segments and n counts what is averaged.
    spans = video_frame_spans(1, 2, TPF)
    comp = build_comp_spec(spans, 40, parse_policies("C10:frame"), SINK)
    assert comp.sizes == [TPF - (SINK - 1), TPF]
    assert np.allclose(np.array(comp.bias), np.log(comp.sizes))


def test_log_bias_equals_attending_all_tokens():
    """n tokens sharing one key with different values == one token with that
    key, ln(n) on its logit and their mean value."""
    q, k, v = rand_qkv(H=2, Hkv=1)
    frame = SPANS[1]
    k[:, :, frame[0] : frame[1]] = k[:, :, frame[0] : frame[0] + 1]  # same key
    pol = Policy("C", W, "frame")
    out = run_local(q, k, v, mx.ones((1, 1)), policies=[pol], spans=[frame])
    # Oracle: streaming mask plus every raw token of the frame (once complete).
    qi, ki = np.arange(L)[:, None], np.arange(L)[None]
    allowed = (qi >= ki) & ((ki < SINK) | (qi - ki < W))
    in_frame = (ki >= frame[0]) & (ki < frame[1]) & (qi >= frame[1])
    allowed = allowed | in_frame
    # Raw frame tokens inside the window are counted twice by the C policy
    # (raw + summary); the oracle counts them twice too.
    double = in_frame & (qi - ki < W)
    outs = []
    for h in range(2):
        s = (q[:, h] @ k[:, 0].swapaxes(-1, -2)) * 0.35
        s = s + mx.array(np.where(double, math.log(2), 0.0))
        s = mx.where(mx.array(allowed), s, -mx.inf)
        outs.append(mx.softmax(s, axis=-1) @ v[:, 0])
    ref = mx.stack(outs, axis=1)
    assert mx.allclose(out, ref, atol=1e-5).item()


def test_c_global_matches_probe_razor():
    """Video from the sink to L - recent: the razor token is exactly the global segment."""
    tpf, nf = 16, 4
    length = SINK + nf * tpf + W
    q, k, v = rand_qkv(length=length)
    layout = FrameLayout(start=SINK, n_frames=nf, side=4)
    pk, pv, vis, bias = pooled_kv(k, k, v, layout, PooledConfig(1, "post", True, "razor"), 0, None, SINK, W)
    ref = streaming_attention(q, k, v, 0.35, SINK, W, 8, pk, pv, vis, bias)
    out = run_local(q, k, v, mx.ones((2, 1)), [Policy("C", W, "global")], video_frame_spans(SINK, nf, tpf))
    assert mx.allclose(out, ref, atol=1e-5).item()


def test_c_frame_matches_probe_p1():
    q, k, v = rand_qkv()
    layout = FrameLayout(start=START, n_frames=F, side=4)
    pk, pv, vis, bias = pooled_kv(k, k, v, layout, PooledConfig(1, "post", True, "frames"), 0, None, SINK, W)
    ref = streaming_attention(q, k, v, 0.35, SINK, W, 8, pk, pv, vis, bias)
    out = run_local(q, k, v, mx.ones((2, 1)), [Policy("C", W, "frame")])
    assert mx.allclose(out, ref, atol=1e-5).item()


def test_s_matches_streaming_attention():
    q, k, v = rand_qkv()
    ref = streaming_attention(q, k, v, 0.35, SINK, W, 8)
    out = run_local(q, k, v, mx.ones((2, 1)), [Policy("S", W)], spans=[])
    assert mx.allclose(out, ref, atol=1e-5).item()


def make_attn(heads=6, kv_heads=3, head_dim=8, seed=0):
    mx.random.seed(seed)
    attn = Attention(config(heads, kv_heads, head_dim))
    for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
        proj.bias = mx.random.normal(proj.bias.shape)
    mx.eval(attn.parameters())
    return attn


def attn_reference(attn, x, weights, policies, spans):
    B, Lx, _ = x.shape
    q = attn.rope(attn.q_proj(x).reshape(B, Lx, attn.n_heads, -1).transpose(0, 2, 1, 3))
    k = attn.rope(attn.k_proj(x).reshape(B, Lx, attn.n_kv_heads, -1).transpose(0, 2, 1, 3))
    v = attn.v_proj(x).reshape(B, Lx, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    G = attn.n_heads // attn.n_kv_heads
    wq = mx.repeat(weights, G, axis=0)
    out = sum(
        wq[:, i].reshape(1, -1, 1, 1) * dense_policy(q, k, v, attn.scale, SINK, p, spans)
        for i, p in enumerate(policies)
    )
    return attn.o_proj(out.transpose(0, 2, 1, 3).reshape(B, Lx, -1))


def test_module_soft_and_hard_match_dense():
    attn = make_attn()
    x = mx.random.normal((1, L, attn.n_heads * 8), key=mx.random.key(3))
    pols = parse_policies("R,S10,C10:global,C10:frame")
    comp = build_comp_spec(SPANS, L, pols, SINK)
    spec = GateSpec(pols)
    params = spec.init(1, 3, mx.array([[0.9, 0.2, 0.5]]))
    params = {k: v + mx.random.normal(v.shape, key=mx.random.key(4)) for k, v in params.items()}
    w = spec.weights(params, 0.7)[0]
    out = multipolicy_attention(attn, x, w, pols, comp, SINK, block_size=16)
    assert mx.allclose(out, attn_reference(attn, x, w, pols, SPANS), atol=1e-4).item()
    # hard: head 0 R, head 1 C(frame), head 2 S
    hw = assignment_weights([["R", "C10:frame", "S10"]], pols)[0]
    out = multipolicy_attention(attn, x, hw, pols, comp, SINK, hard=True, block_size=16)
    soft = multipolicy_attention(attn, x, hw, pols, comp, SINK, hard=False, block_size=16)
    ref = attn_reference(attn, x, hw, pols, SPANS)
    assert mx.allclose(out, ref, atol=1e-4).item()
    assert mx.allclose(soft, ref, atol=1e-4).item()


def test_gradients_reach_every_gate_logit():
    attn = make_attn()
    x = mx.random.normal((1, L, attn.n_heads * 8), key=mx.random.key(5))
    pols = parse_policies("R,S10,C10:global,C10:4frames,C10:frame")
    comp = build_comp_spec(SPANS, L, pols, SINK)
    spec = GateSpec(pols)
    params = spec.init(1, 3, mx.array([[0.9, 0.2, 0.5]]))
    target = mx.random.normal((1, L, attn.n_heads * 8), key=mx.random.key(6))
    costs = policy_costs(pols)

    def loss(params):
        w = spec.weights(params, 0.5)
        out = multipolicy_attention(attn, x, w[0], pols, comp, SINK, block_size=16)
        return ((out - target) ** 2).mean() + 0.1 * expected_memory(w, costs)

    grads = mx.grad(loss)(params)
    assert set(grads) == {"type", "C"}
    for name, g in grads.items():
        assert mx.all(mx.isfinite(g)).item(), name
        assert (mx.abs(g) > 0).all().item(), name


def test_gate_spec_init_and_weights():
    pols = parse_policies("R,S256,C256:global,C256:4frames,C256:frame")
    spec = GateSpec(pols)
    assert spec.types == ["R", "S", "C"] and spec.param_types == ["C"]
    g = mx.array([[0.01, 0.5, 0.99]])
    params = spec.init(1, 3, g)
    p_type, p_param = spec.probs(params, 1.0)
    assert np.allclose(np.array(p_type[0]), [[0.05, 0.475, 0.475], [0.5, 0.25, 0.25], [0.95, 0.025, 0.025]], atol=1e-6)
    assert np.allclose(np.array(p_param["C"]), 1 / 3)
    w = spec.weights(params, 1.0)
    assert np.allclose(np.array(w.sum(-1)), 1.0, atol=1e-6)
    assert np.allclose(np.array(w[0, 1]), [0.5, 0.25, 0.25 / 3, 0.25 / 3, 0.25 / 3], atol=1e-6)
    duo = GateSpec(parse_policies("R,S256"))
    assert duo.param_types == [] and set(duo.init(1, 3, g)) == {"type"}


def test_hard_assignment_budget_and_ranking():
    pols = parse_policies("R,S256,C256:global,C256:4frames,C256:frame")
    spec = GateSpec(pols)
    rng = np.random.default_rng(0)
    params = {"type": mx.array(rng.normal(size=(4, 5, 3)) * 2), "C": mx.array(rng.normal(size=(4, 5, 3)))}
    lw = spec.log_weights(params, 1.0)
    p_type = np.array(spec.probs(params, 1.0)[0].tolist())
    p_c = np.array(spec.probs(params, 1.0)[1]["C"].tolist())
    # log weights match log(p_type * p_param)
    assert np.allclose(np.exp(lw), np.array(spec.weights(params, 1.0).tolist()), atol=1e-6)
    for budget in (0.25, 0.5):
        names, frac = hard_assignment(spec, lw, budget)
        assert frac <= budget
        is_r = np.array([[n == "R" for n in row] for row in names])
        n_r = is_r.sum()
        top = np.argsort(-p_type[..., 0].reshape(-1), kind="stable")[:n_r]
        assert set(np.flatnonzero(is_r.reshape(-1))) == set(top)
        # one more R head would not fit
        assert frac + (12620 - 336) / (20 * 12620) > budget
        for l in range(4):
            for h in range(5):
                if not is_r[l, h]:
                    if p_type[l, h, 1] >= p_type[l, h, 2]:
                        assert names[l][h] == "S256"
                    else:
                        assert names[l][h] == ["C256:global", "C256:4frames", "C256:frame"][p_c[l, h].argmax()]
    names, _ = hard_assignment(spec, lw, 0.25, allowed=["R", "S256"])
    assert {n for row in names for n in row} <= {"R", "S256"}
    names, _ = hard_assignment(spec, lw, 0.25, allowed=["R", "S256", "C256:frame"])
    assert {n for row in names for n in row} <= {"R", "S256", "C256:frame"}
    with pytest.raises(ValueError):
        hard_assignment(spec, lw, 0.01)  # below the all-local floor


def test_flat_renormalisation_for_subsets():
    """Restricting to {S, C:frame}: the choice compares p_S with
    p_C * p(frame | C) (flat product weights), not p_C alone."""
    pols = parse_policies("R,S256,C256:global,C256:frame")
    spec = GateSpec(pols)
    # p_type = (0.1, 0.4, 0.5); p(global|C) = 0.7, p(frame|C) = 0.3
    params = {"type": mx.log(mx.array([[[0.1, 0.4, 0.5]]])), "C": mx.log(mx.array([[[0.7, 0.3]]]))}
    lw = spec.log_weights(params, 1.0)
    names, _ = hard_assignment(spec, lw, 0.03, allowed=["R", "S256", "C256:frame"])
    assert names == [["S256"]]  # 0.4 > 0.5 * 0.3
    names, _ = hard_assignment(spec, lw, 0.03)
    assert names == [["C256:global"]]  # unrestricted: C type wins, then global


def test_r_ranking_is_tie_free_when_probabilities_saturate():
    """At tau = 0.1 float32 p_R saturates to exactly 1.0 for many heads; the
    ranking must follow the logit margin, not the flat head index."""
    pols = parse_policies("R,S256,C256:frame")
    spec = GateSpec(pols)
    n = 28 * 4
    margin = np.linspace(4.0, 12.0, n)[::-1].copy()  # every head saturates at tau 0.1
    np.random.default_rng(0).shuffle(margin)
    z = np.zeros((28, 4, 3), np.float32)
    z[..., 0] = margin.reshape(28, 4)
    params = {"type": mx.array(z)}
    p_r = np.array(spec.probs(params, 0.1)[0].tolist())[..., 0]
    assert (p_r == 1.0).sum() > 50  # the failure mode: massive ties
    names, _ = hard_assignment(spec, spec.log_weights(params, 1.0), 0.25)
    is_r = np.array([[x == "R" for x in row] for row in names]).reshape(-1)
    top = set(np.argsort(-margin)[: is_r.sum()])
    assert set(np.flatnonzero(is_r)) == top
    # ranking by the saturated p_R (the old behaviour) would pick by index order
    naive = set(np.argsort(-p_r.reshape(-1), kind="stable")[: is_r.sum()])
    assert naive != top


def test_fixed_r_heads_at_other_lengths():
    pols = parse_policies("R,S256,C256:frame")
    spec = GateSpec(pols)
    params = {"type": mx.array(np.random.default_rng(1).normal(size=(28, 4, 3)).astype(np.float32))}
    lw = spec.log_weights(params, 1.0)
    names, _ = hard_assignment(spec, lw, 0.25)
    r = [(l, h) for l, row in enumerate(names) for h, x in enumerate(row) if x == "R"]
    n16, frac16 = hard_assignment(spec, lw, 0.25, n_frames=16, total_tokens=16 * 196 + 76, r_heads=r)
    assert [(l, h) for l, row in enumerate(n16) for h, x in enumerate(row) if x == "R"] == r
    assert frac16 > 0.25  # same head count costs a larger fraction at 16 frames


def test_groupings_and_costs():
    assert group_frames("4frames", 6) == [[0, 1, 2, 3], [4, 5]]
    assert group_frames("strided16", 34)[1] == [1, 17, 33]
    assert len(group_frames("strided16", 64)) == 16
    assert all(len(g) == 4 for g in group_frames("strided16", 64))
    assert text_frame_spans(64 + 196 * 2 + 100) == [(64, 260), (260, 456)]
    pols = parse_policies("R,S256,C256:global,C256:4frames,C256:frame,C256:strided16")
    toks = [p.kv_tokens(64, 12620) for p in pols]
    assert toks == [12620, 320, 321, 336, 384, 336]


def test_forward_all_r_equals_model_and_hard_equals_soft():
    from mlx_vlm.models.qwen2.language import LanguageModel

    mx.random.seed(0)
    lm = LanguageModel(config(6, 3, 8, layers=2))
    mx.eval(lm.parameters())
    ids = mx.random.randint(0, 100, (1, L))
    pols = parse_policies("R,S10,C10:frame")
    comp = build_comp_spec(SPANS, L, pols, SINK)
    all_r = assignment_weights([["R"] * 3] * 2, pols)
    out = multipolicy_forward_(lm, ids, all_r, pols, comp)
    assert mx.allclose(out, lm.model(ids), atol=1e-4).item()
    mixed = assignment_weights([["R", "S10", "C10:frame"], ["C10:frame", "C10:frame", "S10"]], pols)
    a = multipolicy_forward_(lm, ids, mixed, pols, comp, hard=True, checkpoint=False)
    b = multipolicy_forward_(lm, ids, mixed, pols, comp, hard=False, checkpoint=True)
    assert mx.allclose(a, b, atol=1e-4).item()

    spec = GateSpec(pols)
    params = spec.init(2, 3, mx.full((2, 3), 0.5))
    g = mx.grad(lambda p: multipolicy_forward_(lm, ids, spec.weights(p, 0.5), pols, comp).sum())(params)
    assert (mx.abs(g["type"]) > 0).all().item()


def multipolicy_forward_(lm, ids, w, pols, comp, **kw):
    from mlx_vlm.models.qwen2.duoattention.multipolicy import multipolicy_forward

    return multipolicy_forward(lm, ids, w, pols, comp, sink=SINK, **kw)


ORDERINGS = ["R,S10,C10:frame,C10:global", "R,C10:frame,S10", "R,C10:frame", "S10,C10:frame,R"]


@pytest.mark.parametrize("order", ORDERINGS)
@pytest.mark.parametrize("hard", [True, False])
def test_decode_with_cache_matches_prefill(hard, order):
    """Prefill L-3 tokens with a cache, decode 3 one at a time: same hidden
    states as a prefill of all L tokens (segments all inside the prompt)."""
    from mlx_vlm.models.qwen2.language import LanguageModel

    mx.random.seed(1)
    lm = LanguageModel(config(6, 3, 8, layers=2))
    mx.eval(lm.parameters())
    ids = mx.random.randint(0, 100, (1, L))
    pols = parse_policies(order)
    if hard:
        names = [p.name for p in pols]
        pick = lambda i: names[i % len(names)]
        w = assignment_weights([[pick(0), pick(1), pick(2)], [pick(1), pick(2), pick(0)]], pols)
    else:
        spec = GateSpec(pols)
        p = spec.init(2, 3, mx.full((2, 3), 0.5))
        w = spec.weights({k: v + mx.random.normal(v.shape) for k, v in p.items()}, 0.5)
    P = L - 3
    full = multipolicy_forward_(lm, ids, w, pols, build_comp_spec(SPANS, L, pols, SINK), hard=hard, checkpoint=False)
    cache = [{} for _ in lm.layers]
    comp = build_comp_spec(SPANS, P, pols, SINK)
    outs = [multipolicy_forward_(lm, ids[:, :P], w, pols, comp, hard=hard, checkpoint=False, cache=cache)]
    for t in range(P, L):
        outs.append(multipolicy_forward_(lm, ids[:, t : t + 1], w, pols, comp, hard=hard, checkpoint=False, cache=cache))
    got = mx.concatenate(outs, axis=1)
    assert mx.allclose(got, full, atol=1e-4).item()


def test_config_hash_and_resume_guard(tmp_path):
    from videoqa import train_gates_multipolicy as M

    init = tmp_path / "g.npy"
    np.save(init, np.full((28, 4), 0.5, np.float32))
    a = M.build_parser().parse_args(["--run-name", "x", "--init-gates", str(init)])
    h = M.config_hash(a)
    assert h == M.config_hash(M.build_parser().parse_args(["--run-name", "y", "--init-gates", str(init)]))
    for flag, val in [("--lr", "0.05"), ("--steps", "60"), ("--policies", "duo"), ("--text-context-max", "4096")]:
        b = M.build_parser().parse_args(["--run-name", "x", "--init-gates", str(init), flag, val])
        assert M.config_hash(b) != h, flag
    np.save(init, np.full((28, 4), 0.6, np.float32))  # init file content counts
    assert M.config_hash(a) != h
    h = M.config_hash(a)

    run = tmp_path / "run"
    run.mkdir()
    assert M.run_state(run, h, resume=True) == "fresh"
    M.save_ckpt(run / "checkpoint.safetensors", {"type": mx.zeros((2, 2))}, M.optim.AdamW(learning_rate=0.1), 5, h)
    assert M.run_state(run, h, resume=True) == "resume"
    with pytest.raises(SystemExit):
        M.run_state(run, "other", resume=True)
    (run / "probs.json").write_text("{}")
    (run / "config.json").write_text(json.dumps({"config_hash": h}))
    assert M.run_state(run, h, resume=False) == "done"
    with pytest.raises(SystemExit):
        M.run_state(run, "other", resume=False)


def test_no_nan_when_a_summary_dominates_the_row_max():
    """A compensation logit far above every local logit makes the S branch's
    normaliser underflow; the clamp keeps the mix finite."""
    q, k, v = rand_qkv()
    pols = [Policy("S", W), Policy("C", W, "frame")]
    comp = build_comp_spec(SPANS, L, pols, SINK)
    comp.bias = comp.bias + 200.0
    ck, cv = compensation_kv(k, v, comp)
    out = mixed_local_attention(q, k, v, 0.35, SINK, [W, W], mx.full((2, 2), 0.5), ck, cv, comp, 8)
    assert mx.all(mx.isfinite(out)).item()


BOUNDED_CASES = [
    ("R,S10,C10:frame,C10:global", None),
    ("R,C10:frame,S10", None),
    ("R,C10:frame", None),
    ("S10,C10:frame,R", None),
    # layers without any R head (crashed before the fix), and all-C layers
    ("R,S10,C10:frame,C10:global", [["S10", "C10:frame", "C10:global"], ["C10:global", "S10", "C10:frame"]]),
    ("R,S10,C10:frame,C10:global", [["C10:frame", "C10:frame", "C10:global"], ["C10:frame", "C10:frame", "C10:frame"]]),
]


@pytest.mark.parametrize("order,layout", BOUNDED_CASES)
def test_bounded_cache_matches_mask_simulation(order, layout):
    """Real bounded cache (sinks + last W, summaries appended once) gives the
    same hidden states as the mask-simulation path, for prefill + decode."""
    from mlx_vlm.models.qwen2.duoattention.multipolicy import bounded_cache_nbytes
    from mlx_vlm.models.qwen2.language import LanguageModel

    mx.random.seed(2)
    lm = LanguageModel(config(6, 3, 8, layers=2))
    mx.eval(lm.parameters())
    ids = mx.random.randint(0, 100, (1, L))
    pols = parse_policies(order)
    names = [p.name for p in pols]
    pick = lambda i: names[i % len(names)]
    layout = layout or [[pick(0), pick(1), pick(2)], [pick(1), pick(2), pick(0)]]
    w = assignment_weights(layout, pols)
    P = L - 4
    comp = build_comp_spec(SPANS, P, pols, SINK)
    runs = {}
    for bounded in (False, True):
        cache = [{"bounded": True} if bounded else {} for _ in lm.layers]
        outs = [multipolicy_forward_(lm, ids[:, :P], w, pols, comp, hard=True, checkpoint=False, cache=cache)]
        for t in range(P, L):
            outs.append(multipolicy_forward_(lm, ids[:, t : t + 1], w, pols, comp, hard=True, checkpoint=False, cache=cache))
        runs[bounded] = (mx.concatenate(outs, axis=1), cache)
    assert mx.allclose(runs[True][0], runs[False][0], atol=1e-4).item()
    # memory: per KV head, R keeps everything, S/C keep sink + W - 1 (+ summaries)
    by = {p.name: p for p in pols}
    expect = 0
    for row in layout:
        for n in row:
            p = by[n]
            if p.kind == "R":
                expect += L
            else:
                segs = F if p.grouping == "frame" else 1 if p.grouping == "global" else 0
                expect += SINK + p.window - 1 + segs
    assert bounded_cache_nbytes(runs[True][1]) == expect * 2 * 8 * 4  # K+V, head_dim 8, float32


def test_exact_s_c_ties_go_to_the_cheaper_s():
    pols = parse_policies("R,C256:frame,S256")  # C listed before S on purpose
    spec = GateSpec(pols)
    params = spec.init(28, 4, mx.full((28, 4), 0.5))  # S and C split the rest exactly
    names, _ = hard_assignment(spec, spec.log_weights(params, 1.0), 0.25)
    assert {n for row in names for n in row} <= {"R", "S256"}


def test_eval_signature_refuses_stale_rows(tmp_path):
    import argparse

    from videoqa.inference import check_resume, run_signature

    asg = tmp_path / "a.json"
    asg.write_text('{"x": 1}')
    a = argparse.Namespace(model="m", assignment=str(asg), frames=64, subset=60, limit=None)
    sig = run_signature(a)
    assert sig == run_signature(argparse.Namespace(**vars(a)))
    assert run_signature(argparse.Namespace(**{**vars(a), "frames": 32})) != sig
    out = tmp_path / "r.jsonl"
    out.write_text(json.dumps({"id": 1, "run_sig": sig}) + "\n")
    assert len(check_resume(out, sig)) == 1
    asg.write_text('{"x": 2}')  # same path, different assignment
    with pytest.raises(SystemExit):
        check_resume(out, run_signature(a))
    out.write_text(json.dumps({"id": 1}) + "\n")  # legacy row without a signature
    with pytest.raises(SystemExit):
        check_resume(out, sig)


def test_kv_dims_on_llava_onevision_language_model():
    """The eval code runs on llava_onevision's LanguageModel, which has no
    head_dim / n_kv_heads attributes (AttributeError before the fix)."""
    from mlx_vlm.models.llava_onevision.language import LanguageModel as OVLM
    from mlx_vlm.models.qwen2.duoattention.multipolicy import kv_dims

    lm = OVLM(config(6, 3, 8, layers=2))
    assert kv_dims(lm) == (8, 3)


def test_nested_subsets():
    from videoqa.subsets import nested_subset_ids, per_task_counts

    rows = [{"id": f"{t}-{i}", "type": t} for t in ("ret_edit1", "ret_insert1", "ret_insert2") for i in range(50)]
    s60, s100, s150 = (nested_subset_ids(rows, n) for n in (60, 100, 150))
    assert s60 < s100 < s150 and len(s100) == 100 and s150 == {r["id"] for r in rows}
    assert per_task_counts(100, ["ret_insert2", "ret_edit1", "ret_insert1"]) == {"ret_edit1": 34, "ret_insert1": 33, "ret_insert2": 33}
    # the 60 is the original fixed_subset draw (Random(0).sample(ids, 20) per task)
    import random

    old = set()
    for t in ("ret_edit1", "ret_insert1", "ret_insert2"):
        ids = sorted(r["id"] for r in rows if r["type"] == t)
        old |= set(random.Random(0).sample(ids, 20))
    assert s60 == old
    assert nested_subset_ids(rows, 100) == s100  # deterministic


def test_health_report_flags():
    from videoqa.train_gates_multipolicy import health_report

    pols = parse_policies("R,S256,C256:frame")
    spec = GateSpec(pols)
    params = spec.init(4, 2, mx.full((4, 2), 0.5))
    rs = [[0, 0], [1, 1]]
    trace = [{"step": i, "kind": "video" if i % 2 == 0 else "text", "distill": 1.0, "finite": True} for i in range(21)]
    for k in (10, 15, 20):
        trace[k]["r_set"] = rs
    r = health_report(trace, spec, params, 0.5, 20)
    assert r["healthy"] and r["r_set_jaccard"] == {"10->15": 1.0, "15->20": 1.0}
    bad = [dict(t) for t in trace]
    for t in bad[16:21]:
        t["distill"] = 2.0
    bad[3]["finite"] = False
    bad[20]["r_set"] = [[2, 0], [3, 1]]
    r = health_report(bad, spec, params, 0.5, 20)
    assert not r["healthy"] and len(r["reasons"]) == 3
    sat = {k: v * 1.0 for k, v in params.items()}
    sat["type"] = mx.array(np.tile([20.0, 0.0, 0.0], (4, 2, 1)))
    r = health_report(trace, spec, sat, 0.5, 20)
    assert not r["healthy"] and r["frac_heads_maxprob_gt_0.99"]["tau1"] == 1.0


def test_runner_fallback_block(tmp_path, monkeypatch):
    import datetime as dt
    import importlib.util

    monkeypatch.setenv("RUN_ROOT", str(tmp_path))
    (tmp_path / "results/multipolicy").mkdir(parents=True)
    spec_ = importlib.util.spec_from_file_location("mp_runner", Path(__file__).parents[1] / "scripts/jobs/multipolicy_runner.py")
    R = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(R)
    q = Path(__file__).parents[1] / "results/multipolicy/queue.txt"
    text = q.read_text()
    new, n = R.apply_fallback(text)
    assert n == 10
    act = [l for l in new.splitlines() if l.strip() and not l.startswith("#")]
    old_act = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
    assert act[0].startswith("train exp1_3types") and act[n:] == old_act
    assert R.apply_fallback(new)[1] == 0  # once only
    # time / marker gating
    R.QUEUE.write_text(text)
    assert not R.maybe_fallback(R.FALLBACK_AT - dt.timedelta(minutes=1))
    (R.OUT / "D_READY").write_text("")
    assert not R.maybe_fallback(R.FALLBACK_AT)
    (R.OUT / "D_READY").unlink()
    assert R.maybe_fallback(R.FALLBACK_AT) and R.jobs()[0].startswith("train exp1_3types")
    assert not R.maybe_fallback(R.FALLBACK_AT)


def test_health_resumed_run_and_separation():
    from videoqa.train_gates_multipolicy import health_report

    spec = GateSpec(parse_policies("R,S256,C256:frame"))
    params = spec.init(4, 2, mx.full((4, 2), 0.5))
    trace = [{"step": i, "kind": "video", "distill": 1.0, "finite": True} for i in range(10, 21)]  # resumed at 10
    r = health_report(trace, spec, params, 0.5, 20)
    assert r["healthy"] and any("distill criterion skipped" in n for n in r["notes"])
    assert r["non_r_type_logit_separation"]["types"] == ["S", "C"]
    assert r["non_r_type_logit_separation"]["max"] < 1e-6  # S and C start equal
    duo = GateSpec(parse_policies("R,S256"))
    assert health_report(trace, duo, duo.init(4, 2, mx.full((4, 2), 0.5)), 0.5, 20)["non_r_type_logit_separation"] == {}


def test_snapshots_and_convergence(tmp_path):
    from videoqa.train_gates_multipolicy import convergence_report, grad_norms, snapshot, type_entropy_tau1

    spec = GateSpec(parse_policies("R,S256,C256:frame"))
    p0 = spec.init(28, 4, mx.full((28, 4), 0.5))
    snapshot(tmp_path, spec, p0, 20)
    p1 = {k: v for k, v in p0.items()}
    z = np.array(p0["type"].tolist())
    z[..., 2] += 1.0  # every non-R head now prefers C
    p1["type"] = mx.array(z)
    snapshot(tmp_path, spec, p1, 50)
    assert (tmp_path / "snapshots/step20.safetensors").exists()
    trace = [{"step": i, "grad_type": 1.0 / (i + 1), "grad_param": 0.0, "entropy_tau1": 1.0 - i / 100} for i in range(60)]
    c = convergence_report(tmp_path, trace)
    assert c["snapshots"] == [20, 50] and c["last_steps"] == 50
    pr = c["pairs"][0]
    assert pr["r_jaccard"] == 1.0 and pr["non_r_type_changed_frac"] == 1.0
    assert c["entropy_tau1"]["slope_per_step"] < 0
    assert 0 < type_entropy_tau1(spec, p0) <= np.log(3) + 1e-9
    g = {"type": mx.ones((2, 2)), "C": mx.ones((2, 1)) * 2}
    assert np.allclose(grad_norms(g), (2.0, np.sqrt(8)))


def test_runner_latches_d_ready(tmp_path, monkeypatch):
    import datetime as dt
    import importlib.util

    monkeypatch.setenv("RUN_ROOT", str(tmp_path))
    (tmp_path / "results/multipolicy").mkdir(parents=True)
    spec_ = importlib.util.spec_from_file_location("mp_runner2", Path(__file__).parents[1] / "scripts/jobs/multipolicy_runner.py")
    R = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(R)
    text = (Path(__file__).parents[1] / "results/multipolicy/queue.txt").read_text()
    R.QUEUE.write_text("train exp1_4types exp1_4types --steps 150\n" + text)
    assert not R.maybe_fallback(R.FALLBACK_AT - dt.timedelta(hours=1))
    assert R.D_READY.exists()  # latched before the deadline
    R.QUEUE.write_text(text)  # the 4-type line has run and left the queue
    assert not R.maybe_fallback(R.FALLBACK_AT + dt.timedelta(hours=1))
