"""Multi-policy DuoAttention: each KV head picks one of P attention policies.

A policy is (kind, W, grouping):
  R          full attention
  S(W)       64 sink tokens + the W most recent tokens
  C(W, g)    S(W) plus one compensation token per segment of the context:
             key = mean of the segment's post-RoPE keys, value = mean of its
             values, and +ln(n) on its logit (n = tokens in the segment), so it
             gets the softmax mass of n tokens whose logits equal the mean
             logit (RazorAttention-style; exact if q.k is constant in the
             segment, a Jensen lower bound otherwise).

Groupings are defined by density, so a policy means the same at 16 training
frames and 64 eval frames:
  global     one segment over all frames (Razor)
  4frames    one segment per 4 consecutive frames
  frame      one segment per frame
  strided16  16 segments, segment j = frames j, j+16, j+32, ... (non-temporal
             control with 4frames' token count at 64 frames)
Text-only samples use 196-token blocks from the end of the sinks as "frames"
(only complete blocks).

Visibility: a query sees a segment's compensation token once the segment is
complete (its last token is before the query). Simplification: the summary
covers the whole segment even where it overlaps the query's recent window
(double counting there). Sink tokens are excluded from segments (with ~14
prompt tokens before the video, frame 0 loses its first ~50 tokens to the
sinks; n counts what is actually averaged).

Training mixes the policies per KV head: O = sum_i w_i O_i, with w from a
hierarchical gate (`GateSpec`): w(t, o) = p_type(t) * p_param(o | t), both
softmax(. / tau). The non-R branches share sink + recent keys, so they are
computed in one blockwise pass (`mixed_local_attention`): one score matrix,
one exp with a shared max, a per-branch normaliser Z_i, and the mix weights
w_i / Z_i folded in before the value products. No dense L x L masks.

Stretch hooks (not used yet):
  * variable W: just put e.g. S512 or C128:frame in the policy list; the
    kernel already handles distinct windows (one masked value product per
    distinct W).
  * per-modality gates: pass a second weight tensor and pick per query by
    token type inside `multipolicy_attention` (the kernel takes per-head
    weights; making them per-query (B, Hkv, 1, L, P) is a broadcast change).
"""

import math
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

import mlx.core as mx
import numpy as np

TOKENS_PER_FRAME = 196
SINK = 64
EVAL_FRAMES = 64
# 64 frames x 196 + 1 newline + ~14 prompt tokens before the video + ~60
# question tokens (median over VNBench test rows): the "~12.6k" eval length.
EVAL_TOKENS = EVAL_FRAMES * TOKENS_PER_FRAME + 1 + 14 + 61
GROUPINGS = ("global", "4frames", "frame", "strided16")


@dataclass(frozen=True)
class Policy:
    kind: str  # "R", "S" or "C"
    window: int = 0  # recent window W (S and C)
    grouping: str = ""  # C only

    def __post_init__(self):
        if self.kind not in ("R", "S", "C"):
            raise ValueError(f"policy kind must be R, S or C, got {self.kind}")
        if self.kind != "R" and self.window < 1:
            raise ValueError(f"{self.kind} needs a window W >= 1")
        if self.kind == "C" and self.grouping not in GROUPINGS:
            raise ValueError(f"C grouping must be one of {GROUPINGS}, got {self.grouping!r}")

    @property
    def name(self) -> str:
        if self.kind == "R":
            return "R"
        if self.kind == "S":
            return f"S{self.window}"
        return f"C{self.window}:{self.grouping}"

    def kv_tokens(self, n_frames: int = EVAL_FRAMES, total_tokens: int = EVAL_TOKENS, sink: int = SINK) -> int:
        """KV tokens this policy keeps per head for a prompt of `total_tokens`
        with `n_frames` frames (analytic; what a real cache would hold)."""
        if self.kind == "R":
            return total_tokens
        local = min(sink + self.window, total_tokens)
        if self.kind == "S":
            return local
        return local + n_segments(self.grouping, n_frames)


def parse_policy(s: str) -> Policy:
    s = s.strip()
    if s == "R":
        return Policy("R")
    m = re.fullmatch(r"S(\d+)", s)
    if m:
        return Policy("S", int(m.group(1)))
    m = re.fullmatch(r"C(\d+):(\w+)", s)
    if m:
        return Policy("C", int(m.group(1)), m.group(2))
    raise ValueError(f"can't parse policy {s!r} (use R, S256, C256:frame, ...)")


def parse_policies(spec) -> List[Policy]:
    if isinstance(spec, str):
        spec = spec.split(",")
    policies = [p if isinstance(p, Policy) else parse_policy(p) for p in spec]
    if len(set(policies)) != len(policies):
        raise ValueError("duplicate policies")
    if sum(p.kind == "R" for p in policies) > 1:
        raise ValueError("at most one R policy")
    return policies


# Run configs. exp1: one fixed C setting, so only the type gate is learned.
EXP1_POLICIES = "R,S256,C256:frame"
DUO_POLICIES = "R,S256"
# exp2: type gate + parameter gates (S: W; C: W x granularity), 10 branches.
EXP2_POLICIES = (
    "R,S128,S256,S512,"
    "C128:global,C128:4frames,C128:frame,C256:global,C256:4frames,C256:frame"
)
# The original 5-branch list from the brief.
FLAT5_POLICIES = "R,S256,C256:global,C256:4frames,C256:frame"


def n_segments(grouping: str, n_frames: int) -> int:
    return len(group_frames(grouping, n_frames))


def group_frames(grouping: str, n_frames: int) -> List[List[int]]:
    """Frame indices of each segment."""
    if n_frames <= 0:
        return []
    if grouping == "global":
        return [list(range(n_frames))]
    if grouping == "frame":
        return [[f] for f in range(n_frames)]
    if grouping == "4frames":
        return [list(range(f, min(f + 4, n_frames))) for f in range(0, n_frames, 4)]
    if grouping == "strided16":
        return [list(range(j, n_frames, 16)) for j in range(min(16, n_frames))]
    raise ValueError(f"unknown grouping {grouping!r}")


def eval_tokens(n_frames: int) -> int:
    """Prompt length at n_frames (video tokens + newline + ~75 text tokens)."""
    return EVAL_TOKENS + (n_frames - EVAL_FRAMES) * TOKENS_PER_FRAME


def sparsity_to_budget(sparsity: float, n_heads: int = 112, n_frames: int = EVAL_FRAMES,
                       total_tokens: Optional[int] = None, window: int = 256, sink: int = SINK) -> float:
    """KV budget B (fraction of full KV, actual token counts) of an old
    DuoAttention run at `sparsity`: round((1-s) * n_heads) full heads, the
    rest sink + window (same rounding as head_selection.gates_to_retrieval_heads)."""
    total = eval_tokens(n_frames) if total_tokens is None else total_tokens
    n_r = round((1.0 - sparsity) * n_heads)
    return (n_r * total + (n_heads - n_r) * min(sink + window, total)) / (n_heads * total)


def policy_costs(policies, n_frames=EVAL_FRAMES, total_tokens=EVAL_TOKENS, sink=SINK) -> mx.array:
    """cost_i / cost_R (KV tokens per head at the eval length), shape (P,)."""
    return mx.array([p.kv_tokens(n_frames, total_tokens, sink) / total_tokens for p in policies])


# ---------------------------------------------------------------------------
# Context layout and compensation segments


def video_frame_spans(start: int, n_frames: int, tpf: int = TOKENS_PER_FRAME):
    return [(start + f * tpf, start + (f + 1) * tpf) for f in range(n_frames)]


def text_frame_spans(length: int, sink: int = SINK, block: int = TOKENS_PER_FRAME):
    """Frame-sized blocks for text-only prompts: complete 196-token blocks
    from the end of the sinks."""
    n = max(0, (length - sink) // block)
    return [(sink + i * block, sink + (i + 1) * block) for i in range(n)]


@dataclass
class CompSpec:
    """Compensation tokens for one prompt and one policy list.

    avg: (E, L) float32 averaging matrix (row e = 1/n on segment e's tokens)
    bias: (E,) ln(n) per token
    visible_from: (E,) first position that may see token e
    member: (P_local, E) float32, 1 where local policy i uses token e
    """

    avg: mx.array
    bias: mx.array
    visible_from: mx.array
    member: mx.array
    sizes: List[int]

    @property
    def n_extra(self) -> int:
        return int(self.avg.shape[0])


def build_comp_spec(frame_spans, length: int, policies, sink: int = SINK) -> Optional[CompSpec]:
    """Segments for every grouping used by the C policies. Returns None when
    no policy is a C policy. `policies` may include R (it is skipped: the
    member rows follow the order of the non-R policies)."""
    local = [p for p in policies if p.kind != "R"]
    groupings = sorted({p.grouping for p in local if p.kind == "C"}, key=GROUPINGS.index)
    if not groupings:
        return None
    rows, bias, vis, sizes, owner = [], [], [], [], []
    for g in groupings:
        for frames in group_frames(g, len(frame_spans)):
            pos = np.concatenate([np.arange(*frame_spans[f]) for f in frames])
            pos = pos[(pos >= sink) & (pos < length)]
            if len(pos) == 0:
                continue
            row = np.zeros(length, np.float32)
            row[pos] = 1.0 / len(pos)
            rows.append(row)
            bias.append(math.log(len(pos)))
            vis.append(int(pos.max()) + 1)
            sizes.append(len(pos))
            owner.append(g)
    if not rows:
        return None
    member = np.array(
        [[float(p.kind == "C" and p.grouping == o) for o in owner] for p in local], np.float32
    )
    return CompSpec(
        mx.array(np.stack(rows)), mx.array(bias, mx.float32), mx.array(vis), mx.array(member), sizes
    )


def comp_spec_for_ids(ids, policies, video_token_index=None, sink: int = SINK) -> Optional[CompSpec]:
    """CompSpec for a prompt: video frames if it has video tokens, else
    196-token text blocks."""
    toks = np.array(ids[0].tolist() if hasattr(ids, "tolist") else ids[0])
    L = len(toks)
    vid = np.where(toks == video_token_index)[0] if video_token_index is not None else []
    if len(vid):
        n_frames, extra = divmod(len(vid) - 1, TOKENS_PER_FRAME)  # + one newline token
        if extra or not np.array_equal(vid, np.arange(vid[0], vid[0] + len(vid))):
            raise ValueError(f"unexpected video token layout ({len(vid)} tokens)")
        spans = video_frame_spans(int(vid[0]), n_frames)
    else:
        spans = text_frame_spans(L, sink)
    return build_comp_spec(spans, L, policies, sink)


# ---------------------------------------------------------------------------
# Attention


def mixed_local_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    scale: float,
    sink: int,
    windows: Sequence[int],
    weights: mx.array,
    comp_keys: Optional[mx.array] = None,
    comp_values: Optional[mx.array] = None,
    comp: Optional[CompSpec] = None,
    block_size: int = 512,
) -> mx.array:
    """sum_i weights[h, i] * Attn_i(q) over the local (S/C) policies.

    queries (B, H, L, D); keys, values (B, Hkv, L, D), the full prompt (no
    cache). windows: W of each local policy. weights: (Hkv, P_local), need
    not sum to 1. comp_keys / comp_values: (B, Hkv, E, D) compensation tokens,
    comp: their CompSpec (bias, visibility, which policy uses which token).

    Per query block: one score matrix over sink + recent(max W) keys and the
    compensation keys, one exp against a shared (stop-gradient) row max, and
    per policy i the normaliser Z_i = sum over its visible keys. The mixed
    attention is e * sum_i [visible_i] w_i / Z_i, applied as one value
    product per distinct W plus one for the compensation tokens.
    """
    B, H, L, D = queries.shape
    Hkv = keys.shape[1]
    if keys.shape[2] != L:
        raise ValueError("mixed_local_attention needs the whole prompt (no cache)")
    G = H // Hkv
    P = len(windows)
    sinks = min(sink, L)
    w_max = max(windows)
    distinct = sorted(set(windows))
    has_comp = comp is not None and comp.n_extra > 0
    if has_comp:
        member = comp.member  # (P, E)
        if member.shape[0] != P:
            raise ValueError("comp.member rows must match the local policies")
        ck = comp_keys.astype(mx.float32)[:, :, None]  # (B, Hkv, 1, E, D)
        cv = comp_values.astype(mx.float32)[:, :, None]
        cbias = comp.bias
        cvis = comp.visible_from

    wts = weights.astype(mx.float32).reshape(1, Hkv, 1, 1, P)
    qg = queries.reshape(B, Hkv, G, L, D)
    neg_inf = mx.array(-mx.inf, mx.float32)

    outputs = []
    for start in range(0, L, block_size):
        stop = min(start + block_size, L)
        lo = max(sinks, start - w_max + 1)
        if lo <= sinks:
            k, v = keys[..., :stop, :], values[..., :stop, :]
            k_pos = mx.arange(stop)
        else:
            k = mx.concatenate([keys[..., :sinks, :], keys[..., lo:stop, :]], axis=2)
            v = mx.concatenate([values[..., :sinks, :], values[..., lo:stop, :]], axis=2)
            k_pos = mx.concatenate([mx.arange(sinks), mx.arange(lo, stop)])
        q_pos = mx.arange(start, stop)[:, None]
        k_pos = k_pos[None]
        dist = q_pos - k_pos
        causal = dist >= 0
        is_sink = k_pos < sinks

        def window_mask(W):
            return causal & (is_sink | (dist < W))

        q = qg[..., start:stop, :].astype(mx.float32) * scale  # (B, Hkv, G, Lb, D)
        kf = k.astype(mx.float32)[:, :, None]  # (B, Hkv, 1, Kl, D)
        vf = v.astype(mx.float32)[:, :, None]
        s = mx.where(window_mask(w_max), q @ kf.swapaxes(-1, -2), neg_inf)
        m = s.max(axis=-1, keepdims=True)  # finite: the query itself is visible
        if has_comp:
            vis = q_pos >= cvis[None]  # (Lb, E)
            s_ext = mx.where(vis, q @ ck.swapaxes(-1, -2) + cbias, neg_inf)
            m = mx.maximum(m, s_ext.max(axis=-1, keepdims=True))
        m = mx.stop_gradient(m)
        # exp of -inf is 0 with zero gradient, so masked entries can't leak NaNs.
        e = mx.exp(s - m)
        e_by_w = {w_max: e}
        for W in distinct:
            if W != w_max:
                e_by_w[W] = mx.where(window_mask(W), e, 0.0)
        z_loc = {W: e_by_w[W].sum(axis=-1, keepdims=True) for W in distinct}
        Z = mx.concatenate([z_loc[W] for W in windows], axis=-1)  # (B, Hkv, G, Lb, P)
        if has_comp:
            e_ext = mx.exp(s_ext - m)
            Z = Z + e_ext @ member.T
        # Z >= 1 for the branch holding the row max; clamp so another branch's
        # Z can't underflow to 0 (inf * 0 = NaN) if a summary dominates.
        c = wts / mx.maximum(Z, 1e-30)  # (B, Hkv, G, Lb, P)
        out = None
        for W in distinct:
            a = sum(c[..., i : i + 1] for i, w in enumerate(windows) if w == W)
            term = (e_by_w[W] @ vf) * a
            out = term if out is None else out + term
        if has_comp:
            out = out + (e_ext * (c @ member)) @ cv
        outputs.append(out)
    out = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=3)
    return out.reshape(B, H, L, D).astype(queries.dtype)


def compensation_kv(keys, values, comp: CompSpec):
    """(B, Hkv, E, D) mean keys (post-RoPE) and values, in float32."""
    avg = comp.avg[None, None]
    return avg @ keys.astype(mx.float32), avg @ values.astype(mx.float32)


def _take_heads(t, kv_idx, per_kv):
    idx = mx.array([h * per_kv + j for h in kv_idx for j in range(per_kv)])
    return mx.take(t, idx, axis=1)


def multipolicy_attention(
    attn,
    x: mx.array,
    weights: mx.array,
    policies: Sequence[Policy],
    comp: Optional[CompSpec] = None,
    sink: int = SINK,
    hard: bool = False,
    block_size: int = 512,
    cache: Optional[dict] = None,
) -> mx.array:
    """Self-attention of one layer where KV head h mixes the policies with
    weights[h] (shape (Hkv, P)). hard=True: weights are one-hot (eval); each
    branch is then computed only on the heads that use it.

    cache: optional dict for generation. The first call (prefill) stores the
    full post-RoPE keys/values and the compensation tokens; later calls
    (decode, one token at a time) attend per policy with dense masks over
    the stored keys (mask simulation: the analytic KV is what a real cache
    would keep). Compensation tokens are fixed after prefill."""
    if getattr(attn, "is_reordered", False):
        raise ValueError("multipolicy_attention needs the original head order")
    B, L, _ = x.shape
    offset = cache.get("offset", 0) if cache is not None else 0
    queries, keys, values = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)
    queries = queries.reshape(B, L, attn.n_heads, -1).transpose(0, 2, 1, 3)
    keys = keys.reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    values = values.reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    queries = attn.rope(queries, offset=offset)
    keys = attn.rope(keys, offset=offset)
    G = attn.n_heads // attn.n_kv_heads
    Hkv = attn.n_kv_heads
    if offset:
        if cache.get("bounded"):
            out = _bounded_decode(attn, queries, keys, values, cache)
        else:
            out = _decode_attention(attn, queries, keys, values, weights, policies, comp, sink, cache)
        return attn.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))
    if cache is not None and cache.get("bounded"):
        _build_bounded_cache(cache, keys, values, weights, policies, comp, sink, L)
    elif cache is not None:
        cache["k"], cache["v"], cache["offset"] = keys, values, L
        if comp is not None and comp.n_extra:
            cache["ck"], cache["cv"] = compensation_kv(keys, values, comp)

    r_idx = [i for i, p in enumerate(policies) if p.kind == "R"]
    l_idx = [i for i, p in enumerate(policies) if p.kind != "R"]
    windows = [policies[i].window for i in l_idx]

    def local(q, k, v, w):
        ck = cv = None
        if comp is not None and comp.n_extra:
            if cache is not None and "ck" in cache and q.shape[1] == attn.n_heads:
                ck, cv = cache["ck"], cache["cv"]
            else:
                ck, cv = compensation_kv(k, v, comp)
        return mixed_local_attention(q, k, v, attn.scale, sink, windows, w, ck, cv, comp, block_size)

    def full(q, k, v):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, mask="causal")

    if hard:
        choice = np.array(mx.argmax(weights, axis=-1).tolist()).reshape(-1)
        r_heads = [h for h in range(Hkv) if r_idx and choice[h] == r_idx[0]]
        l_heads = [h for h in range(Hkv) if h not in r_heads]
        parts, order = [], []
        if r_heads:
            parts.append(full(_take_heads(queries, r_heads, G), _take_heads(keys, r_heads, 1), _take_heads(values, r_heads, 1)))
            order += r_heads
        if l_heads:
            w = mx.take(mx.take(weights, mx.array(l_heads), axis=0), mx.array(l_idx), axis=1)
            parts.append(local(_take_heads(queries, l_heads, G), _take_heads(keys, l_heads, 1), _take_heads(values, l_heads, 1), w))
            order += l_heads
        output = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
        if order != list(range(Hkv)):
            inv = [order.index(h) for h in range(Hkv)]
            output = _take_heads(output, inv, G)
    else:
        output = None
        if r_idx:
            g_r = mx.repeat(weights[:, r_idx[0]], G).reshape(1, attn.n_heads, 1, 1)
            output = g_r.astype(queries.dtype) * full(queries, keys, values)
        if l_idx:
            w = mx.take(weights, mx.array(l_idx), axis=1)
            lo = local(queries, keys, values, w)
            output = lo if output is None else output + lo
    output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
    return attn.o_proj(output)


def _build_bounded_cache(cache, keys, values, weights, policies, comp, sink, L):
    """A real per-policy cache after prefill (needs one-hot weights): R heads
    keep every token; S/C heads keep the sinks and their last W - 1 tokens
    (the next query completes the window); C heads also keep their F
    segment summaries (key, value, ln n bias), appended once and frozen."""
    choice = np.array(mx.argmax(weights, axis=-1).tolist()).reshape(-1)
    local_rows = [i for i, p in enumerate(policies) if p.kind != "R"]
    groups = []
    for i, p in enumerate(policies):
        heads = [h for h in range(len(choice)) if choice[h] == i]
        if not heads:
            continue
        k, v = _take_heads(keys, heads, 1), _take_heads(values, heads, 1)
        g = {"policy": p, "heads": heads}
        if p.kind == "R":
            g["k"], g["v"] = k, v
        else:
            sk = min(sink, L)
            lo = max(sk, L - (p.window - 1))
            g["sink_k"], g["sink_v"] = k[..., :sk, :], v[..., :sk, :]
            g["k"], g["v"] = k[..., lo:, :], v[..., lo:, :]
            if p.kind == "C" and comp is not None and comp.n_extra:
                sel = [e for e in range(comp.n_extra) if comp.member[local_rows.index(i), e].item() > 0]
                sel = [e for e in sel if comp.visible_from[e].item() <= L]
                if sel:
                    ck, cv = compensation_kv(k, v, comp)
                    idx = mx.array(sel)
                    g["ck"] = mx.take(ck, idx, axis=2).astype(keys.dtype)
                    g["cv"] = mx.take(cv, idx, axis=2).astype(values.dtype)
                    g["cbias"] = mx.take(comp.bias, idx)
        groups.append(g)
    cache["groups"], cache["offset"] = groups, L
    mx.eval([a for g in groups for a in g.values() if isinstance(a, mx.array)])


def kv_dims(lm):
    """(head_dim, n_kv_heads) of a language model; works for both the qwen2
    and the llava_onevision LanguageModel (which has neither attribute)."""
    attn = lm.layers[0].self_attn
    return lm.config.hidden_size // attn.n_heads, attn.n_kv_heads


def bounded_cache_nbytes(cache_list) -> int:
    """Bytes held by bounded multi-policy caches (keys, values, summaries)."""
    return sum(
        a.nbytes for c in cache_list for g in c.get("groups", ())
        for k_, a in g.items() if k_ in ("k", "v", "sink_k", "sink_v", "ck", "cv")
    )  # fmt: skip


def _bounded_decode(attn, queries, keys, values, cache):
    """One decode step on the bounded per-policy cache (fused SDPA per group)."""
    B, H, L, D = queries.shape
    if L != 1:
        raise NotImplementedError("bounded multi-policy cache decodes one token at a time")
    Hkv = keys.shape[1]
    G = H // Hkv
    parts, order = [], []
    for g in cache["groups"]:
        p, heads = g["policy"], g["heads"]
        q = _take_heads(queries, heads, G)
        k_new, v_new = _take_heads(keys, heads, 1), _take_heads(values, heads, 1)
        k = mx.concatenate([g["k"], k_new], axis=2)
        v = mx.concatenate([g["v"], v_new], axis=2)
        mask = None
        if p.kind == "R":
            g["k"], g["v"] = k, v
            kk, vv = k, v
        else:
            k, v = k[..., -p.window :, :], v[..., -p.window :, :]  # the window incl. this token
            g["k"], g["v"] = k[..., 1:, :] if p.window > 1 else k[..., :0, :], v[..., 1:, :] if p.window > 1 else v[..., :0, :]
            kk = mx.concatenate([g["sink_k"], k], axis=2)
            vv = mx.concatenate([g["sink_v"], v], axis=2)
            if "ck" in g:
                n = kk.shape[2]
                kk = mx.concatenate([kk, g["ck"]], axis=2)
                vv = mx.concatenate([vv, g["cv"]], axis=2)
                mask = mx.concatenate([mx.zeros((n,), q.dtype), g["cbias"].astype(q.dtype)])[None]
        parts.append(mx.fast.scaled_dot_product_attention(q, kk, vv, scale=attn.scale, mask=mask))
        order += heads
    cache["offset"] += 1
    out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
    if order != list(range(Hkv)):
        out = _take_heads(out, [order.index(h) for h in range(Hkv)], G)
    return out


def _decode_attention(attn, queries, keys, values, weights, policies, comp, sink, cache):
    """Generation steps after prefill: dense per-policy masks over the cache."""
    B, H, L, D = queries.shape
    Hkv = keys.shape[1]
    G = H // Hkv
    offset = cache["offset"]
    K = mx.concatenate([cache["k"], keys], axis=2)
    V = mx.concatenate([cache["v"], values], axis=2)
    cache["k"], cache["v"], cache["offset"] = K, V, offset + L
    q = queries.reshape(B, Hkv, G, L, D).astype(mx.float32) * attn.scale
    s = q @ K.astype(mx.float32)[:, :, None].swapaxes(-1, -2)  # (B, Hkv, G, L, Kt)
    q_pos = mx.arange(offset, offset + L)[:, None]
    k_pos = mx.arange(K.shape[2])[None]
    causal = k_pos <= q_pos
    has_comp = comp is not None and comp.n_extra and "ck" in cache
    if has_comp:
        s_ext = q @ cache["ck"][:, :, None].swapaxes(-1, -2) + comp.bias
        vis = comp.visible_from[None] <= q_pos
        vals = mx.concatenate([V.astype(mx.float32), cache["cv"]], axis=2)[:, :, None]
    else:
        vals = V.astype(mx.float32)[:, :, None]
    out = 0.0
    local_i = 0
    for i, p in enumerate(policies):
        if p.kind == "R":
            m = causal
        else:
            m = causal & ((k_pos < sink) | (q_pos - k_pos < p.window))
        si = mx.where(m, s, -mx.inf)
        if has_comp:
            if p.kind == "R":  # R heads never see compensation tokens
                ext = mx.zeros(vis.shape, mx.bool_)
            else:
                ext = vis & (comp.member[local_i] > 0)[None]
            si = mx.concatenate([si, mx.where(ext, s_ext, -mx.inf)], axis=-1)
        if p.kind != "R":
            local_i += 1
        w = weights[:, i].astype(mx.float32).reshape(1, Hkv, 1, 1, 1)
        out = out + w * (mx.softmax(si, axis=-1) @ vals)
    return out.reshape(B, H, L, D).astype(queries.dtype)


def multipolicy_forward(
    lm,
    ids,
    weights: mx.array,
    policies: Sequence[Policy],
    comp: Optional[CompSpec] = None,
    input_embeddings=None,
    sink: int = SINK,
    checkpoint: bool = True,
    hard: bool = False,
    cache: Optional[list] = None,
) -> mx.array:
    """Final hidden states (after the norm) with per-layer policy weights
    (num_layers, Hkv, P). Mirrors gates.gated_forward. cache: a list of one
    dict per layer (start with [{} for _ in layers]) for generation."""
    m = lm.model
    h = input_embeddings if input_embeddings is not None else m.embed_tokens(ids)
    for li, layer in enumerate(m.layers):

        def block(h, w, layer=layer, c=None if cache is None else cache[li]):
            x = layer.input_layernorm(h)
            h = h + multipolicy_attention(layer.self_attn, x, w, policies, comp, sink, hard, cache=c)
            return h + layer.mlp(layer.post_attention_layernorm(h))

        w = weights[li]
        h = mx.checkpoint(block)(h, w) if checkpoint and cache is None else block(h, w)
        if not checkpoint:
            mx.eval(h)  # eval: keep the graph per layer small
    return m.norm(h)


# ---------------------------------------------------------------------------
# Gates: init, loss term, hard assignment


class GateSpec:
    """Hierarchical gate over a policy list.

    Type gate per KV head: logits over the head types present (R, S, C, in
    list order), p_type = softmax(z_type / tau). Parameter gate per KV head
    for every type with more than one option (e.g. C's groupings; S's or C's
    windows in stretch 2): p_param|t = softmax(z_t / tau). The branch weight
    of policy (t, o) is p_type(t) * p_param(o | t). A type with one option
    has no parameter gate (one-hot), which is also how a fixed-granularity
    ablation is expressed: list a single C policy.

    Params are a dict {"type": (L, Hkv, T), "<t>": (L, Hkv, n_t)}.
    """

    def __init__(self, policies):
        self.policies = list(policies)
        self.types = []
        for p in self.policies:
            if p.kind not in self.types:
                self.types.append(p.kind)
        self.options = {t: [i for i, p in enumerate(self.policies) if p.kind == t] for t in self.types}
        self.param_types = [t for t in self.types if len(self.options[t]) > 1]

    def init(self, num_layers, n_kv, init_gates=None, lo=0.05, hi=0.95) -> dict:
        """p_R = clip(g_old, lo, hi), the other types split the rest equally,
        options within a type uniform (all uniform when no gates are given
        or there is no R type)."""
        T = len(self.types)
        params = {t: mx.zeros((num_layers, n_kv, len(self.options[t]))) for t in self.param_types}
        if init_gates is None or "R" not in self.types or T == 1:
            params["type"] = mx.zeros((num_layers, n_kv, T))
            return params
        g = mx.array(init_gates).astype(mx.float32)
        if g.shape != (num_layers, n_kv):
            raise ValueError(f"init gates have shape {g.shape}, expected {(num_layers, n_kv)}")
        p_r = mx.clip(g, lo, hi)
        rest = (1 - p_r) / (T - 1)
        params["type"] = mx.log(mx.stack([p_r if t == "R" else rest for t in self.types], axis=-1))
        return params

    def probs(self, params, tau):
        """(p_type (L, Hkv, T), {t: p_param|t (L, Hkv, n_t)})."""
        p_type = mx.softmax(params["type"] / tau, axis=-1)
        return p_type, {t: mx.softmax(params[t] / tau, axis=-1) for t in self.param_types}

    def log_weights(self, params, tau=1.0) -> np.ndarray:
        """log branch weights (L, Hkv, P) from the logits: finite (no float32
        saturation), for tie-free hard assignment."""
        lt = np.array(params["type"].tolist(), np.float64) / tau
        lt = lt - _logsumexp(lt)[..., None]
        cols = [None] * len(self.policies)
        for ti, t in enumerate(self.types):
            lp = None
            if t in self.param_types:
                lp = np.array(params[t].tolist(), np.float64) / tau
                lp = lp - _logsumexp(lp)[..., None]
            for oi, i in enumerate(self.options[t]):
                cols[i] = lt[..., ti] + (lp[..., oi] if lp is not None else 0.0)
        return np.stack(cols, axis=-1)

    def weights(self, params, tau) -> mx.array:
        """Effective branch weights (L, Hkv, P) in policy-list order."""
        p_type, p_param = self.probs(params, tau)
        cols = [None] * len(self.policies)
        for ti, t in enumerate(self.types):
            pt = p_type[..., ti]
            for oi, i in enumerate(self.options[t]):
                cols[i] = pt * p_param[t][..., oi] if t in p_param else pt
        return mx.stack(cols, axis=-1)


def expected_memory(weights: mx.array, costs: mx.array) -> mx.array:
    """Mean over heads of sum_i w_i cost_i / cost_R: the expected KV fraction."""
    return (weights * costs).sum(axis=-1).mean()


def local_memory(weights: mx.array, policies, n_frames=EVAL_FRAMES, sink=SINK, ref_window=256) -> mx.array:
    """Optional second penalty: mean over heads of sum over non-R branches of
    w_i cost_i / cost_S(ref_window), so window and summary sizes matter on
    their own scale (their gaps are 1-4% of R's cost)."""
    ref = sink + ref_window
    c = [0.0 if p.kind == "R" else p.kv_tokens(n_frames, 10**9, sink) / ref for p in policies]
    return (weights * mx.array(c)).sum(axis=-1).mean()


def log_weights_from_probs(spec: "GateSpec", p_type, p_param) -> np.ndarray:
    """log branch weights (L, Hkv, P) from saved probabilities (fallback for
    files without logits; saturated probabilities then tie)."""
    p_type = np.array(p_type, np.float64)
    cols = [None] * len(spec.policies)
    for ti, t in enumerate(spec.types):
        for oi, i in enumerate(spec.options[t]):
            w = p_type[..., ti] * (np.array(p_param[t], np.float64)[..., oi] if t in p_param else 1.0)
            cols[i] = np.log(np.maximum(w, 1e-300))
    return np.stack(cols, axis=-1)


def _logsumexp(x, axis=-1):
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(x - m), axis=axis))


def hard_assignment(
    spec: "GateSpec",
    log_w,
    budget: float,
    allowed=None,
    n_frames: int = EVAL_FRAMES,
    total_tokens: int = EVAL_TOKENS,
    sink: int = SINK,
    r_heads=None,
):
    """Hardening at KV budget `budget` (fraction of full KV, actual tokens).

    log_w: (L, Hkv, P) log branch weights, log p_type(t) + log p_param(o|t),
    ideally from the logits at tau = 1 (GateSpec.log_weights): finite for
    every head, so the ranking has no ties where saturated float32
    probabilities would (and is tau-invariant for R vs the rest).
    allowed: policy names to keep; the branch weights are renormalised FLAT
    over them (product weights, not per level).
    1. R ranking score per head: log w_R - logsumexp(log w over allowed non-R
       branches); R goes to the top heads while total KV <= budget * full KV.
    2. Other heads: argmax over the allowed non-R types of the summed type
       weight, then argmax over that type's allowed options.
    r_heads: optional fixed set of (layer, head) that get R (e.g. the 64-frame
    head set reused at other lengths); then no budget search is done.
    Raises if even the all-local floor is over budget.
    Returns (policy names per layer per head, kv fraction)."""
    pols = spec.policies
    names = [p.name for p in pols]
    allowed = names if allowed is None else list(allowed)
    if not set(allowed) <= set(names):
        raise ValueError(f"allowed {sorted(allowed)} not all in {names}")
    keep = [i for i, n in enumerate(names) if n in allowed]
    lw = np.array(log_w, np.float64)
    nl, nh, _ = lw.shape
    cost = np.array([p.kv_tokens(n_frames, total_tokens, sink) for p in pols], np.float64)
    r_pol = next((i for i in keep if pols[i].kind == "R"), None)
    local = [i for i in keep if pols[i].kind != "R"]
    if not local:
        raise ValueError("need at least one allowed non-R policy")
    # Exact (or near-exact, |diff| < tol) ties go to the cheaper choice: types
    # and options are tried in order of KV cost and the first within tol of
    # the best wins (e.g. S over C at init, where they split the mass equally).
    tol = 1e-6
    types = [t for t in spec.types if t != "R" and any(pols[i].kind == t for i in local)]
    types.sort(key=lambda t: min(cost[i] for i in local if pols[i].kind == t))
    type_score = np.stack([_logsumexp(lw[..., [i for i in local if pols[i].kind == t]]) for t in types], -1)
    choice = np.zeros((nl, nh), int)
    for l in range(nl):
        for h in range(nh):
            ts = type_score[l, h]
            t = types[int(np.flatnonzero(ts >= ts.max() - tol)[0])]
            opts = sorted((i for i in local if pols[i].kind == t), key=lambda i: cost[i])
            os_ = lw[l, h, opts]
            choice[l, h] = opts[int(np.flatnonzero(os_ >= os_.max() - tol)[0])]
    total = cost[choice].sum()
    full = nl * nh * total_tokens
    if r_heads is not None:
        for l, h in r_heads:
            total += cost[r_pol] - cost[choice[l, h]]
            choice[l, h] = r_pol
    else:
        limit = budget * full
        if total > limit:
            raise ValueError(f"budget {budget} is below the all-local floor {total / full:.4f}")
        if r_pol is not None:
            score = (lw[..., r_pol] - _logsumexp(lw[..., local])).reshape(-1)
            for flat in np.argsort(-score, kind="stable"):
                l, h = divmod(int(flat), nh)
                delta = cost[r_pol] - cost[choice[l, h]]
                if total + delta > limit:
                    break
                choice[l, h] = r_pol
                total += delta
    out = [[names[choice[l, h]] for h in range(nh)] for l in range(nl)]
    return out, total / full


def assignment_weights(assignment, policies) -> mx.array:
    """One-hot (num_layers, Hkv, P) weights from per-head policy names."""
    names = [p.name for p in policies]
    idx = np.array([[names.index(n) for n in layer] for layer in assignment])
    return mx.array(np.eye(len(names), dtype=np.float32)[idx])
