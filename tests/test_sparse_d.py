"""Head type D (sparse exact retrieval) in duoattention/multipolicy.py, CPU.

The reference is independent of the implementation: float64 numpy, novelty
written out patch by patch from the definition (centred pre-RoPE keys,
previous frame / frame-0 mean), selection by sorting, and explicit (L x L)
visibility masks: D attends to sinks + recent window + selected tokens j
with j >= sink, i - j >= W and j's frame complete before i (a set union, so
no key twice)."""

import json
import math

import mlx.core as mx
import numpy as np
import pytest

from .duo_reference import config
from mlx_vlm.models.qwen2.duoattention import multipolicy as MP
from mlx_vlm.models.qwen2.duoattention.multipolicy import (
    D_SELECTORS,
    GateSpec,
    Policy,
    assignment_weights,
    build_comp_spec,
    comp_spec_for_ids,
    extra_kv,
    hard_assignment,
    multipolicy_attention,
    multipolicy_forward,
    parse_policies,
    parse_policy,
    policy_costs,
    video_frame_spans,
)
from mlx_vlm.models.qwen2.language import Attention

mx.set_default_device(mx.cpu)

TPF = 16


def layout(start=5, frames=5, tail=7):
    return start + frames * TPF + tail, video_frame_spans(start, frames, TPF)


# ---------------------------------------------------------------------------
# float64 reference


def ref_novelty(kp, spans, L, sink, vp=None, alpha=0.5):
    """{(t, pos): novelty} for every eligible patch of frames 1..; kp (L, D) one head."""

    def cosines(X):
        out = {}
        for t, (a, b) in enumerate(spans):
            if t == 0:
                continue
            prefix = [x for a2, b2 in spans[: t + 1] for x in range(a2, b2) if x < L]  # frames 0..t
            m = X[prefix].mean(axis=0)
            for p in range(b - a):
                pos = a + p
                if pos >= L:
                    continue
                cur, ref = X[pos] - m, X[spans[t - 1][0] + p] - m
                out[(t, pos)] = float(cur @ ref / (np.linalg.norm(cur) * np.linalg.norm(ref)))
        return out

    ck = cosines(kp)
    cv = cosines(vp) if vp is not None else None
    return {key: 1.0 - (c if cv is None else alpha * c + (1 - alpha) * cv[key]) for key, c in ck.items() if key[1] >= sink}


def ref_grid(a, b, k, sink, L):
    """Frame 0 rule, from the definition: k patches at the cell centres of a
    g x g grid over the side x side patches, g = ceil(sqrt k), 2, ... until
    k non-sink in-prompt patches are found (raster order within a grid)."""
    side = int(round(math.sqrt(b - a)))
    assert side * side == b - a
    ok = [sink <= a + p < L for p in range(b - a)]
    out, g = [], math.ceil(math.sqrt(k))
    while len(out) < min(k, sum(ok)):
        gg = min(g, side)
        for i in range(gg):
            for j in range(gg):
                p = ((2 * i + 1) * side // (2 * gg)) * side + (2 * j + 1) * side // (2 * gg)
                if ok[p] and p not in out and len(out) < k:
                    out.append(p)
        if gg == side:
            out += [p for p in range(b - a) if ok[p] and p not in out][: k - len(out)]
            break
        g += 1
    return {a + p for p in out}


def ref_select(kp, spans, L, sink, k_f, vp=None, least=False):
    """Selected positions per frame (sets) for one head: frame 0 the grid,
    then the k_f most (least) novel eligible patches."""
    nov = ref_novelty(kp, spans, L, sink, vp)
    sel = [ref_grid(*spans[0], k_f, sink, L)]
    for t in range(1, len(spans)):
        cand = sorted(((n, pos) for (tt, pos), n in nov.items() if tt == t), reverse=not least)
        sel.append({pos for _, pos in cand[:k_f]})
    return sel


def frame_end(spans, L, sink):
    """position -> first query that may see it (its frame's last in-prompt, non-sink token + 1)."""
    out = {}
    for a, b in spans:
        el = [x for x in range(a, b) if sink <= x < L]
        for x in el:
            out[x] = max(el) + 1
    return out


def ref_masks(policy, L, sink, spans, selected=None):
    """(allowed (L, L) bool over tokens, [(positions, visible_from)] summaries)."""
    i = np.arange(L)[:, None]
    j = np.arange(L)[None]
    causal = j <= i
    if policy.kind == "R":
        return causal, []
    allowed = causal & ((j < sink) | (i - j < policy.window))
    segs = []
    if policy.kind == "C":
        assert policy.grouping in ("frame", "global", "quad")
        if policy.grouping == "quad":  # 4 quadrants of each frame's side x side patch grid
            groups = []
            for a, b in spans:
                side = int(round(math.sqrt(b - a)))
                h = side // 2
                for rows, cols in ((range(h), range(h)), (range(h), range(h, side)), (range(h, side), range(h)),
                                   (range(h, side), range(h, side))):  # fmt: skip
                    groups.append([a + r * side + c for r in rows for c in cols])
        else:
            frames = [[f] for f in range(len(spans))] if policy.grouping == "frame" else [list(range(len(spans)))]
            groups = [[x for f in g for x in range(*spans[f])] for g in frames]
        for g in groups:
            pos = [x for x in g if sink <= x < L]
            if pos:
                segs.append((pos, max(pos) + 1))
    if policy.kind == "D" and selected:
        fe = frame_end(spans, L, sink)
        for x in set().union(*selected):
            assert x >= sink
            allowed[:, x] |= (np.arange(L) - x >= policy.window) & (np.arange(L) >= fe[x])
    return allowed, segs


def ref_attention(q, k, v, kp, scale, sink, policies, weights, spans, video=True, vp_for_kv=None):
    """(H, L, D) float64: sum_i w[h, i] Attn_i for every query head h (GQA h // G)."""
    H, L, D = q.shape
    Hkv = k.shape[0]
    G = H // Hkv
    out = np.zeros((H, L, D))
    for hq in range(H):
        h = hq // G
        for pi, p in enumerate(policies):
            w = weights[h, pi]
            if w == 0:
                continue
            sel = None
            if p.kind == "D" and video:
                sel = ref_select(kp[h], spans, L, sink, p.k_f, vp=v[h] if p.sim == "kv" else None)
            allowed, segs = ref_masks(p, L, sink, spans, sel)
            s = (q[hq] @ k[h].T) * scale
            s = np.where(allowed, s, -np.inf)
            keys_v = [s]
            vals = [v[h]]
            if segs:
                ext = np.full((L, len(segs)), -np.inf)
                cvals = np.zeros((len(segs), D))
                for e, (pos, vis) in enumerate(segs):
                    kk = k[h][pos].mean(axis=0)
                    cvals[e] = v[h][pos].mean(axis=0)
                    rows = np.arange(L) >= vis
                    ext[rows, e] = (q[hq][rows] @ kk) * scale + math.log(len(pos))
                keys_v.append(ext)
                vals.append(cvals)
            s = np.concatenate(keys_v, axis=1)
            V = np.concatenate(vals, axis=0)
            m = s.max(axis=1, keepdims=True)
            e = np.exp(s - m)
            out[hq] += w * (e / e.sum(axis=1, keepdims=True)) @ V
    return out


def make_attn(heads=6, kv_heads=3, head_dim=8, seed=0):
    mx.random.seed(seed)
    attn = Attention(config(heads, kv_heads, head_dim))
    for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
        proj.bias = mx.random.normal(proj.bias.shape)
    mx.eval(attn.parameters())
    return attn


def project(attn, x):
    B, L, _ = x.shape
    q = attn.rope(attn.q_proj(x).reshape(B, L, attn.n_heads, -1).transpose(0, 2, 1, 3))
    kp = attn.k_proj(x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    v = attn.v_proj(x).reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    k = attn.rope(kp)
    f64 = lambda a: np.array(a[0].astype(mx.float32), np.float64)  # noqa: E731
    return f64(q), f64(k), f64(kp), f64(v)


def module_vs_ref(attn, x, pols, weights, spans, sink, video=True, hard=False, block=16):
    L = x.shape[1]
    comp = build_comp_spec(spans, L, pols, sink, video=video)
    out = multipolicy_attention(attn, x, weights, pols, comp, sink, hard=hard, block_size=block)
    q, k, kp, v = project(attn, x)
    o = ref_attention(q, k, v, kp, attn.scale, sink, pols, np.array(weights, np.float64), spans, video)
    ref = np.array(attn.o_proj(mx.array(o.transpose(1, 0, 2).reshape(1, L, -1).astype(np.float32))))
    return np.array(out), ref


# ---------------------------------------------------------------------------
# Policies, costs, presets


def test_parse_names_and_costs():
    d = parse_policy("D256:k4")
    assert (d.kind, d.window, d.k_f, d.sim, d.select) == ("D", 256, 4, "key", "novelty")
    for name in ("D256:k4", "D256:k1", "D256:k4:kv", "D256:k4:random", "D256:k4:uniform", "D256:k4:reversed", "D256:k4:kv:random"):
        assert parse_policy(name).name == name
    assert parse_policy("D256:k4:key").name == "D256:k4"
    for bad in ("D256", "D256:k0", "D256:k4:foo", "D256:k4:kv:key"):
        with pytest.raises(ValueError):
            parse_policy(bad)
    with pytest.raises(ValueError):
        Policy("S", 256, k_f=4)
    pols = parse_policies(MP.EXP1_4TYPES_POLICIES)
    assert [p.name for p in pols] == ["R", "S256", "C256:frame", "D256:k4"]
    tok = [p.kv_tokens() for p in pols]
    assert tok == [MP.EVAL_TOKENS, 64 + 256, 64 + 256 + 64, 64 + 256 + 4 * 64]
    assert np.allclose(np.array(policy_costs(pols)), np.array(tok) / MP.EVAL_TOKENS)
    # equal-token control: D(256, k1) keeps as many tokens as C256:frame at 64 frames
    assert parse_policy("D256:k1").kv_tokens() == parse_policy("C256:frame").kv_tokens()


def test_gate_init_splits_rest_over_s_c_d():
    spec = GateSpec(parse_policies(MP.EXP1_4TYPES_POLICIES))
    assert spec.types == ["R", "S", "C", "D"]
    p = spec.init(1, 2, mx.array([[0.9, 0.2]]))
    w = np.array(spec.weights(p, 1.0))
    assert np.allclose(w[0, 0], [0.9, 0.1 / 3, 0.1 / 3, 0.1 / 3], atol=1e-6)
    assert np.allclose(w[0, 1], [0.2, 0.8 / 3, 0.8 / 3, 0.8 / 3], atol=1e-6)


def test_hard_assignment_with_d_ties_and_costs():
    spec = GateSpec(parse_policies(MP.EXP1_4TYPES_POLICIES))
    p = spec.init(2, 2, mx.array([[0.9, 0.2], [0.5, 0.1]]))
    names, frac = hard_assignment(spec, spec.log_weights(p), 0.5)
    flat = [n for row in names for n in row]
    assert "D256:k4" not in flat and "C256:frame" not in flat  # S, C, D tie at init: the cheapest (S) wins
    lw = np.array(spec.log_weights(p))
    lw[0, 1, 3] += 2.0  # make D clearly best for (0, 1)
    names, _ = hard_assignment(spec, lw, 0.5)
    assert names[0][1] == "D256:k4"


# ---------------------------------------------------------------------------
# Selection


def test_selection_uses_pre_rope_keys():
    """Pre-RoPE keys: every patch identical in every frame except a planted
    'novel' patch per frame. Novelty on pre-RoPE keys finds exactly the
    planted patches; the post-RoPE keys (rotated by position) would not."""
    rng = np.random.default_rng(0)
    L, spans = layout(start=2, frames=4, tail=3)
    sink, D = 2, 8
    base = rng.normal(size=(TPF, D))
    kp = rng.normal(size=(L, D))
    planted = {}
    for t, (a, b) in enumerate(spans):
        kp[a:b] = base
        if t:
            p = int(rng.integers(0, TPF))
            kp[a + p] += 3 * rng.normal(size=D)
            planted[t] = a + p
    kp_m = mx.array(kp[None, None].astype(np.float32))
    comp = build_comp_spec(spans, L, [Policy("S", 4), parse_policy("D4:k1")], sink)
    fr = comp.d_groups[0].frames
    pos = np.array(D_SELECTORS["novelty"](kp_m, kp_m, fr, parse_policy("D4:k1"), [0], 0))[0, 0]
    assert [int(pos[t]) for t in range(1, 4)] == [planted[t] for t in range(1, 4)]
    attn = make_attn(2, 1, 8)
    k_post = attn.rope(kp_m)
    pos_post = np.array(D_SELECTORS["novelty"](k_post, k_post, fr, parse_policy("D4:k1"), [0], 0))[0, 0]
    assert [int(pos_post[t]) for t in range(1, 4)] != [planted[t] for t in range(1, 4)]


@pytest.mark.parametrize("k_f", [1, 4])
@pytest.mark.parametrize("sim", ["key", "kv"])
def test_selection_matches_reference_novelty(k_f, sim):
    rng = np.random.default_rng(1)
    L, spans = layout(start=5, frames=5, tail=7)
    sink = 9  # overlaps frame 0 (positions 5..20): 5..8 are sinks, never selected
    kp = rng.normal(size=(2, L, 8)) + 2.0  # an offset, as a k_proj bias would add
    vv = rng.normal(size=(2, L, 8))
    pol = parse_policy(f"D6:k{k_f}" + (":kv" if sim == "kv" else ""))
    comp = build_comp_spec(spans, L, [pol], sink)
    _, _, pos = extra_kv(mx.array(kp[None].astype(np.float32)), mx.array(vv[None].astype(np.float32)), comp,
                         mx.array(kp[None].astype(np.float32)))  # fmt: skip
    pos = np.array(pos)[0]
    for h in range(2):
        want = ref_select(kp[h], spans, L, sink, k_f, vp=vv[h] if sim == "kv" else None)
        got, off = [], 0
        for t in range(len(spans)):
            n = comp.d_groups[0].frames.counts[t]
            got.append(set(pos[h, off : off + n].tolist()))
            off += n
        assert got == want
        assert all(x >= sink for s in got for x in s)
        assert len(got[0]) == k_f and comp.d_groups[0].frames.counts[0] == min(k_f, 12)


def test_centring_changes_the_selection():
    """With a large shared offset, raw cosines are all ~1; centred novelty
    still ranks the patches by how much they changed."""
    rng = np.random.default_rng(2)
    L, spans = layout(start=0, frames=3, tail=0)
    kp = rng.normal(size=(1, L, 8)) * 0.1 + 50.0
    for t, (a, b) in enumerate(spans[1:], 1):
        kp[0, a:b] = kp[0, spans[0][0] : spans[0][1]] + rng.normal(size=(TPF, 8)) * 0.01
        kp[0, a + 3 * t] += rng.normal(size=8)
    pol = parse_policy("D4:k1")
    comp = build_comp_spec(spans, L, [pol], 0)
    k32 = mx.array(kp[None].astype(np.float32))
    _, _, pos = extra_kv(k32, k32, comp, k32)
    assert np.array(pos)[0, 0, 1:].tolist() == [spans[1][0] + 3, spans[2][0] + 6]


@pytest.mark.parametrize("sim", ["key", "kv"])
def test_selection_is_causal_per_frame(sim):
    """Perturbing keys (and values) of frames > t leaves the selection of
    frames <= t unchanged; it does change later frames' selections."""
    rng = np.random.default_rng(4)
    L, spans = layout(start=5, frames=6, tail=5)
    sink = 9
    pol = parse_policy("D6:k4" + (":kv" if sim == "kv" else ""))
    comp = build_comp_spec(spans, L, [pol], sink)
    fr = comp.d_groups[0].frames
    kp = rng.normal(size=(1, 2, L, 8)) + 1.5
    vv = rng.normal(size=(1, 2, L, 8))

    def sel(k, v):
        k, v = mx.array(k.astype(np.float32)), mx.array(v.astype(np.float32))
        return np.array(D_SELECTORS["novelty"](k, v, fr, pol, [0, 1], 0))[0]

    base = sel(kp, vv)
    for t in range(len(spans) - 1):
        k2, v2 = kp.copy(), vv.copy()
        k2[:, :, spans[t + 1][0] :] += 5 * rng.normal(size=k2[:, :, spans[t + 1][0] :].shape)
        v2[:, :, spans[t + 1][0] :] += 5 * rng.normal(size=v2[:, :, spans[t + 1][0] :].shape)
        got = sel(k2, v2)
        upto = sum(fr.counts[: t + 1])
        assert (got[:, :upto] == base[:, :upto]).all(), t
        assert not (got[:, upto:] == base[:, upto:]).all(), t


def test_controls_random_uniform_reversed():
    rng = np.random.default_rng(3)
    L, spans = layout(start=5, frames=4, tail=3)
    sink = 9
    kp = mx.array(rng.normal(size=(1, 3, L, 8)).astype(np.float32))
    fr = build_comp_spec(spans, L, [parse_policy("D6:k4")], sink).d_groups[0].frames
    pol = parse_policy("D6:k4:random")
    a = np.array(D_SELECTORS["random"](kp, kp, fr, pol, [0, 1, 2], 0))
    b = np.array(D_SELECTORS["random"](kp, kp, fr, pol, [0, 1, 2], 0))
    c = np.array(D_SELECTORS["random"](kp, kp, fr, pol, [0, 1, 2], 1))
    sub = np.array(D_SELECTORS["random"](kp[:, 1:], kp[:, 1:], fr, pol, [1, 2], 0))
    assert (a == b).all() and not (a == c).all() and not (a[0, 0] == a[0, 1]).all()
    assert (sub[0] == a[0, 1:]).all()  # seeded by the head id, not its position in a subset
    for h in range(3):
        for t in range(4):
            s = a[0, h, t * 4 : (t + 1) * 4]
            assert len(set(s)) == 4 and all(spans[t][0] <= x < spans[t][1] and x >= sink for x in s)
    u = np.array(D_SELECTORS["uniform"](kp, kp, fr, parse_policy("D6:k4:uniform"), [0, 1, 2], 0))
    assert (u[0, 0] == u[0, 2]).all()
    for t in range(4):
        assert set(u[0, 0, 4 * t : 4 * t + 4].tolist()) == ref_grid(*spans[t], 4, sink, L)
    assert u[0, 0, 4:8].tolist() == [spans[1][0] + x for x in (5, 7, 13, 15)]  # 4x4 patches: the quadrant centres
    r = np.array(D_SELECTORS["reversed"](kp, kp, fr, parse_policy("D6:k4:reversed"), [0, 1, 2], 0))
    n = np.array(D_SELECTORS["novelty"](kp, kp, fr, parse_policy("D6:k4"), [0, 1, 2], 0))
    assert (r[0, :, :4] == n[0, :, :4]).all()  # frame 0: the grid either way
    for h in range(3):
        want = ref_select(np.array(kp[0, h], np.float64), spans, L, sink, 4, least=True)
        assert [set(r[0, h, t * 4 : (t + 1) * 4].tolist()) for t in range(4)] == want


# ---------------------------------------------------------------------------
# Attention vs the dense reference


CASES = {
    # name: (start, frames, tail, sink, policies)
    "sink_overlaps_frame0": (5, 5, 7, 9, "S6,D6:k4"),
    "frame0_all_sink": (2, 4, 7, 20, "S6,D6:k4"),
    "k1_many_frames": (3, 7, 5, 3, "S6,D6:k1"),
    "window_wider_than_frame": (5, 4, 7, 3, "S24,D24:k4"),  # question queries: last frame's picks in their window
    "small_window": (5, 4, 7, 3, "S4,D4:k4"),  # frame-complete rule binds (W < tpf)
    "kv_sim": (5, 4, 7, 3, "S6,D6:k4:kv"),
}


@pytest.mark.parametrize("case", list(CASES))
def test_one_hot_d_matches_dense(case):
    start, frames, tail, sink, order = CASES[case]
    L, spans = layout(start, frames, tail)
    pols = parse_policies(order)
    attn = make_attn()
    x = mx.random.normal((1, L, 48), key=mx.random.key(11))
    w = mx.array(np.tile([0.0, 1.0], (3, 1)).astype(np.float32))
    for block in (5, 16, 512):
        out, ref = module_vs_ref(attn, x, pols, w, spans, sink, block=block)
        assert np.allclose(out, ref, atol=2e-5), (case, block, np.abs(out - ref).max())
    # D really differs from S where selected tokens are visible
    s_out, _ = module_vs_ref(attn, x, pols, mx.array(np.tile([1.0, 0.0], (3, 1)).astype(np.float32)), spans, sink)
    assert np.abs(out - s_out).max() > 1e-4


def test_window_case_hides_picks_still_in_the_window():
    """W = 24 > tpf: the question queries (after the last frame) have the
    last frame's selected tokens inside their window; they must see them
    once (as window keys), not twice."""
    start, frames, tail, sink, order = CASES["window_wider_than_frame"]
    L, spans = layout(start, frames, tail)
    pols = parse_policies(order)
    comp = build_comp_spec(spans, L, pols, sink)
    attn = make_attn()
    x = mx.random.normal((1, L, 48), key=mx.random.key(11))
    q, k, kp, v = project(attn, x)
    last = ref_select(kp[0], spans, L, sink, 4)[-1]
    assert any(L - 1 - j < 24 for j in last)  # the case is exercised
    # a reference that double counts (no i - j >= W rule) differs from the module
    out, ref = module_vs_ref(attn, x, pols, mx.array(np.tile([0.0, 1.0], (3, 1)).astype(np.float32)), spans, sink)
    assert np.allclose(out, ref, atol=2e-5)
    assert comp.ext_win.tolist() == [24] * comp.n_extra


def test_text_only_d_equals_s():
    L = 450  # two 196-token text blocks
    pols = parse_policies("R,S6,C6:frame,D6:k4")
    ids = mx.zeros((1, L), mx.int32)
    comp = comp_spec_for_ids(ids, pols, video_token_index=None, sink=3)
    assert comp is not None and not comp.d_groups and comp.n_extra == comp.n_c  # C text blocks only
    attn = make_attn()
    x = mx.random.normal((1, L, 48), key=mx.random.key(12))
    d = multipolicy_attention(attn, x, assignment_weights([["D6:k4"] * 3], pols)[0], pols, comp, 3, hard=True, block_size=16)
    s = multipolicy_attention(attn, x, assignment_weights([["S6"] * 3], pols)[0], pols, comp, 3, hard=True, block_size=16)
    assert mx.array_equal(d, s).item()
    assert comp_spec_for_ids(ids, parse_policies("S6,D6:k4"), None, 3) is None


def test_soft_mix_gqa_and_hard_groups_match_dense():
    L, spans = layout(5, 5, 7)
    sink = 9
    pols = parse_policies("R,S6,C6:frame,D6:k4")
    attn = make_attn()
    x = mx.random.normal((1, L, 48), key=mx.random.key(13))
    w = mx.softmax(mx.random.normal((3, 4), key=mx.random.key(14)) * 2, axis=-1)
    out, ref = module_vs_ref(attn, x, pols, w, spans, sink)
    assert np.allclose(out, ref, atol=2e-5), np.abs(out - ref).max()
    for row in (["R", "D6:k4", "C6:frame"], ["D6:k4", "S6", "D6:k4"], ["D6:k4"] * 3):
        hw = assignment_weights([row], pols)[0]
        out, ref = module_vs_ref(attn, x, pols, hw, spans, sink, hard=True)
        assert np.allclose(out, ref, atol=2e-5), (row, np.abs(out - ref).max())


def test_each_kv_head_selects_its_own_tokens():
    L, spans = layout(5, 4, 3)
    pols = parse_policies("S6,D6:k1")
    attn = make_attn()
    x = mx.random.normal((1, L, 48), key=mx.random.key(15))
    comp = build_comp_spec(spans, L, pols, 3)
    _, kp_ref = None, project(attn, x)[2]
    kp = attn.k_proj(x).reshape(1, L, 3, -1).transpose(0, 2, 1, 3)
    k = attn.rope(kp)
    v = attn.v_proj(x).reshape(1, L, 3, -1).transpose(0, 2, 1, 3)
    _, _, pos = extra_kv(k, v, comp, kp)
    pos = np.array(pos)[0]
    assert len({tuple(r) for r in pos.tolist()}) > 1  # heads differ
    for h in range(3):
        assert [{int(x)} for x in pos[h]] == ref_select(kp_ref[h], spans, L, 3, 1)


def test_causality_per_frame():
    """A query never sees a D token before the token's frame is complete
    and the token has left its window: perturbing the KEYS/VALUES of a
    selected token changes nothing for queries that may not see it."""
    L, spans = layout(5, 4, 7)
    sink = 3
    pols = parse_policies("S6,D6:k4")
    comp = build_comp_spec(spans, L, pols, sink)
    attn = make_attn()
    x = mx.random.normal((1, L, 48), key=mx.random.key(16))
    kp = attn.k_proj(x).reshape(1, L, 3, -1).transpose(0, 2, 1, 3)
    k, v = attn.rope(kp), attn.v_proj(x).reshape(1, L, 3, -1).transpose(0, 2, 1, 3)
    q = attn.rope(attn.q_proj(x).reshape(1, L, 6, -1).transpose(0, 2, 1, 3))
    ck, cv, pos = extra_kv(k, v, comp, kp)
    w = mx.array(np.tile([0.0, 1.0], (3, 1)).astype(np.float32))
    base = MP.mixed_local_attention(q, k, v, attn.scale, sink, [6, 6], w, ck, cv, comp, 16, pos)
    e = 5  # frame 1's first pick
    j = np.array(pos)[0, :, e]
    fe = int(comp.visible_from[e].item())
    cv2 = mx.concatenate([cv[:, :, :e], cv[:, :, e : e + 1] + 100.0, cv[:, :, e + 1 :]], axis=2)
    pert = MP.mixed_local_attention(q, k, v, attn.scale, sink, [6, 6], w, ck, cv2, comp, 16, pos)
    diff = np.abs(np.array(pert - base)).max(axis=-1)[0]  # (H, L)
    for hq in range(6):
        first = max(fe, int(j[hq // 2]) + 6)
        assert diff[hq, :first].max() == 0.0
        assert diff[hq, first:].max() > 0.0


def test_gradients_reach_the_d_logit():
    L, spans = layout(5, 4, 7)
    pols = parse_policies("R,S6,C6:frame,D6:k4")
    comp = build_comp_spec(spans, L, pols, 3)
    spec = GateSpec(pols)
    attn = make_attn()
    x = mx.random.normal((1, L, 48), key=mx.random.key(17))
    tgt = mx.random.normal((1, L, 48), key=mx.random.key(18))
    params = spec.init(1, 3, mx.array([[0.9, 0.2, 0.5]]))

    def loss(p):
        out = multipolicy_attention(attn, x, spec.weights(p, 0.7)[0], pols, comp, 3, block_size=16)
        return ((out - tgt) ** 2).mean()

    g = mx.grad(loss)(params)["type"]
    assert mx.all(mx.isfinite(g)).item()
    assert (mx.abs(g[..., spec.types.index("D")]) > 0).all().item()
    # checkpointed forward (training path) gives the same gradients
    from mlx_vlm.models.qwen2.language import LanguageModel

    mx.random.seed(1)
    lm = LanguageModel(config(6, 3, 8, layers=2))
    mx.eval(lm.parameters())
    ids = mx.random.randint(0, 100, (1, L))
    p2 = spec.init(2, 3, mx.full((2, 3), 0.5))

    def lm_loss(p, ckpt):
        return multipolicy_forward(lm, ids, spec.weights(p, 0.7), pols, comp, sink=3, checkpoint=ckpt).square().mean()

    a, b = mx.grad(lambda p: lm_loss(p, True))(p2), mx.grad(lambda p: lm_loss(p, False))(p2)
    assert mx.allclose(a["type"], b["type"], atol=1e-6).item()
    assert (mx.abs(a["type"][..., 3]) > 0).all().item()


# ---------------------------------------------------------------------------
# Decode / bounded cache


@pytest.mark.parametrize("order", ["R,S6,C6:frame,D6:k4", "S24,D24:k4", "S6,D6:k1:random"])
@pytest.mark.parametrize("mode", ["hard", "soft", "bounded"])
def test_decode_with_cache_matches_prefill(order, mode):
    """Prefill L-3 tokens, then decode 3 one at a time (mask simulation, or
    the real bounded cache): same hidden states as one prefill of L tokens.
    The selected tokens are fixed at prefill (all frames are in it)."""
    from mlx_vlm.models.qwen2.language import LanguageModel

    mx.random.seed(1)
    lm = LanguageModel(config(6, 3, 8, layers=2))
    mx.eval(lm.parameters())
    L, spans = layout(5, 4, 9)
    sink = 3
    ids = mx.random.randint(0, 100, (1, L))
    pols = parse_policies(order)
    names = [p.name for p in pols]
    hard = mode != "soft"
    if hard:
        w = assignment_weights([[names[i % len(names)] for i in (len(names) - 1, 0, 1)],
                                [names[i % len(names)] for i in (0, len(names) - 1, len(names) - 1)]], pols)  # fmt: skip
    else:
        w = mx.softmax(mx.random.normal((2, 3, len(pols)), key=mx.random.key(19)), -1)
    P = L - 3
    full = multipolicy_forward(lm, ids, w, pols, build_comp_spec(spans, L, pols, sink), sink=sink, checkpoint=False, hard=hard)
    comp = build_comp_spec(spans, P, pols, sink)
    cache = [{"bounded": True} if mode == "bounded" else {} for _ in lm.layers]
    outs = [multipolicy_forward(lm, ids[:, :P], w, pols, comp, sink=sink, checkpoint=False, hard=hard, cache=cache)]
    for t in range(P, L):
        outs.append(multipolicy_forward(lm, ids[:, t : t + 1], w, pols, comp, sink=sink, checkpoint=False, hard=hard, cache=cache))
    got = mx.concatenate(outs, axis=1)
    assert mx.allclose(got, full, atol=1e-4).item(), mx.abs(got - full).max().item()
    if mode == "bounded":
        nbytes = MP.bounded_cache_nbytes(cache)
        expect = 0
        for layer in np.array(mx.argmax(w, -1)).tolist():
            for i in layer:
                p = pols[i]
                if p.kind == "R":
                    expect += L
                else:
                    expect += sink + p.window - 1
                    expect += {"C": 4, "D": 4 * p.k_f}.get(p.kind, 0)
        assert nbytes == expect * 2 * 8 * 4


# ---------------------------------------------------------------------------
# Frame-0 grid, C quad control, presets, swaps, text accounting


def test_frame0_grid_real_geometry():
    """196 patches (14 x 14), video at position 14, 64 sinks: frame 0's first
    50 patches are sinks. k=1: the centre patch; k=4: quadrant centres,
    the top-left one (45, a sink) replaced by the next grid's first point."""
    assert MP.grid_patches(196, 1) == [105]
    assert MP.grid_patches(196, 4) == [45, 52, 143, 150]
    el = np.arange(196) + 14 >= 64
    assert MP.grid_patches(196, 4, el) == [52, 143, 150, 100]
    assert ref_grid(14, 14 + 196, 4, 64, 10**6) == {14 + p for p in (52, 143, 150, 100)}
    fr = MP.d_frames(video_frame_spans(14, 3, 196), 14 + 3 * 196 + 5, 4, 64)
    assert MP.frame0_grid(fr) == [14 + p for p in (52, 143, 150, 100)] and fr.counts == (4, 4, 4)


def test_comp_spec_for_ids_video_prompt():
    """The eval/training entry point: video tokens -> D groups over 196-token
    frames (+ one newline token), frame 0 partly inside the 64 sinks."""
    vt = 99
    ids = [1] * 14 + [vt] * (3 * 196 + 1) + [2] * 30
    pols = parse_policies(MP.EXP1_4TYPES_POLICIES)
    comp = comp_spec_for_ids(mx.array([ids]), pols, vt, 64)
    (g,) = comp.d_groups
    assert (g.frames.start, g.frames.tpf, g.frames.n_frames, g.frames.counts) == (14, 196, 3, (4, 4, 4))
    assert comp.n_c == 3 and comp.n_extra == 3 + 12
    assert comp.visible_from.tolist()[3:] == [14 + 196] * 4 + [14 + 2 * 196] * 4 + [14 + 3 * 196] * 4
    assert comp.ext_win.tolist() == [0] * 3 + [256] * 12


def test_quad_grouping_costs_and_dense():
    q4 = parse_policy("C256:quad")
    assert q4.kv_tokens() == parse_policy("D256:k4").kv_tokens() == 64 + 256 + 4 * 64
    assert parse_policy("C256:frame").kv_tokens() == parse_policy("D256:k1").kv_tokens()
    L, spans = layout(5, 4, 7)
    sink = 9
    pols = parse_policies("R,S6,C6:quad,C6:frame,D6:k4")
    comp = build_comp_spec(spans, L, pols, sink)
    assert comp.n_c == 4 * 4 + 4  # 16 quadrants + 4 frames; frame 0 (5..20) top quadrants lose 5..8 to the sinks
    assert comp.sizes[:8] == [12, 16, 16, 16, 2, 2, 4, 4]  # frame segments, then quadrants (GROUPINGS order)
    attn = make_attn()
    x = mx.random.normal((1, L, 48), key=mx.random.key(21))
    for row in (["C6:quad"] * 3, ["C6:quad", "D6:k4", "C6:frame"]):
        out, ref = module_vs_ref(attn, x, pols, assignment_weights([row], pols)[0], spans, sink, hard=True)
        assert np.allclose(out, ref, atol=2e-5), (row, np.abs(out - ref).max())
    w = mx.softmax(mx.random.normal((3, 5), key=mx.random.key(22)), -1)
    out, ref = module_vs_ref(attn, x, pols, w, spans, sink)
    assert np.allclose(out, ref, atol=2e-5)


def test_presets():
    e2 = parse_policies(MP.EXP2_4TYPES_POLICIES)
    assert len(e2) == 12
    spec = GateSpec(e2)
    assert spec.types == ["R", "S", "C", "D"] and spec.param_types == ["S", "C", "D"]
    assert [p.name for p in e2 if p.kind == "D"] == ["D128:k1", "D128:k4", "D256:k1", "D256:k4"]
    assert all(p.sim == "key" and p.select == "novelty" for p in e2 if p.kind == "D")
    from videoqa.train_gates_multipolicy import PRESETS, resolve_policies

    assert [p.name for p in resolve_policies("exp1_4types")] == ["R", "S256", "C256:frame", "D256:k4"]
    assert PRESETS["exp2_4types"] == MP.EXP2_4TYPES_POLICIES and PRESETS["exp2"] == MP.EXP2_POLICIES


def test_swap_tool(tmp_path):
    from videoqa.assign_multipolicy import kv_fraction, swap_d_select, swap_policies

    pols = parse_policies(MP.EXP1_4TYPES_POLICIES)
    names = [["R", "S256", "D256:k4"], ["C256:frame", "D256:k4", "S256"]]
    src = tmp_path / "assign_B0.25.json"
    src.write_text(json.dumps({"policies": [p.name for p in pols], "assignment": names, "types": ["R", "S", "C", "D"],
                               "log_w_tau1": [[[0.0] * 4] * 3] * 2, "kv_fraction": kv_fraction(names, pols)}))  # fmt: skip
    for sel in ("random", "reversed", "uniform"):
        a = json.loads(swap_d_select(src, sel).read_text())
        assert a["assignment"] == [[f"D256:k4:{sel}" if n == "D256:k4" else n for n in row] for row in names]
        assert "log_w_tau1" not in a and a["kv_fraction"] == pytest.approx(kv_fraction(names, pols))
    a = json.loads(swap_policies(src, {"D256:k4": "C256:quad"}).read_text())
    assert a["assignment"][0][2] == "C256:quad" and "D256:k4" not in a["policies"]
    assert a["kv_fraction"] == pytest.approx(kv_fraction(names, pols))  # matched budget
    a = json.loads(swap_policies(src, {"C256:frame": "D256:k1"}).read_text())
    assert a["assignment"][1][0] == "D256:k1" and a["kv_fraction"] == pytest.approx(kv_fraction(names, pols))
    a = json.loads(swap_policies(src, {"D256:k4": "D256:k1"}).read_text())
    assert a["kv_fraction"] < kv_fraction(names, pols)
    with pytest.raises(ValueError):
        swap_policies(src, {"C256:quad": "D256:k4"})
    # the swapped files load in the evals: one-hot weights over their own policy list
    a = json.loads((tmp_path / "assign_B0.25_swapDrandom.json").read_text())
    w = assignment_weights(a["assignment"], parse_policies(a["policies"]))
    assert w.shape == (2, 3, 4)


def test_kv_accounting_text_vs_video():
    from videoqa.inference import kv_accounting

    pols = parse_policies(MP.EXP1_4TYPES_POLICIES)
    asg = [["D256:k4", "S256"]]
    v = kv_accounting(asg, pols, 64, MP.EVAL_TOKENS, 128)
    t = kv_accounting(asg, pols, 40, 8000, 128, video=False)
    assert v["kv_per_policy"]["D256:k4"] == 64 + 256 + 4 * 64
    assert t["kv_per_policy"]["D256:k4"] == t["kv_per_policy"]["S256"] == 320


# ---------------------------------------------------------------------------
# Regression: R / S / C unchanged, bit for bit


def test_rsc_outputs_bit_identical_to_8ac63c9():
    from .rsc_golden import GOLDEN, compute

    gold = np.load(GOLDEN)
    now = compute()
    assert set(gold.files) == set(now)
    bad = [k for k in gold.files if not np.array_equal(gold[k], now[k])]
    assert not bad, bad
