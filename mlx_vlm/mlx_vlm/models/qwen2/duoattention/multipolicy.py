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

  D(W, k_f)  S(W) plus k_f EXACT tokens per video frame (redundancy-aware
             sparse retrieval): per KV head and frame, the k_f patches whose
             pre-RoPE key changed most since the same patch of the previous
             frame (novelty 1 - cos), with their true post-RoPE K/V and no
             logit bias. See "Head type D" below.

Groupings are defined by density, so a policy means the same at 16 training
frames and 64 eval frames:
  global     one segment over all frames (Razor)
  4frames    one segment per 4 consecutive frames
  frame      one segment per frame
  strided16  16 segments, segment j = frames j, j+16, j+32, ... (non-temporal
             control with 4frames' token count at 64 frames)
  quad       4 segments per frame, one per 2x2 quadrant of the patch grid
             (7x7 of the 14x14 patches): eval-only control with the token
             count of D(k_f=4)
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

Head type D (sparse exact retrieval), D(W, k_f[, sim][, selection]):
  * novelty n[h, t, p] = 1 - cos(k~[h, t, p], k~[h, t-1, p]), k~ = the KV
    head's PRE-RoPE key (RoPE would make the same content at two frames
    look different), CENTRED: both k~[t] and k~[t-1] minus the head's
    PREFIX mean of k~ over the frame tokens of frames 0..t (a cumsum over
    frames; Qwen2's k_proj bias pushes raw cosines towards 1). The
    selection of frame t is therefore strictly causal: it depends only on
    frames 0..t, as a cache policy deciding at eviction time would. sim
    "kv": cos = 0.5 cos_K + 0.5 cos_V (V has no RoPE, centred the same way).
  * frame 0 has no predecessor: it keeps k_f patches evenly spaced on the
    14 x 14 patch grid (centres of a ceil(sqrt k)^2 cell grid: k=1 the
    centre patch, k=4 the centres of the 4 quadrants), skipping sinks and
    taking the next points of finer grids when too few remain
    (`grid_patches`); the same for every head. Note: the centring mean uses every frame
    of the prompt, so frame t's selection depends (weakly, through one mean
    vector) on later frames; the selection is fixed at prefill.
  * no gradient through the selection (stop_gradient; the indices are
    integers); the gathered K/V are the real keys and values.
  * per frame keep the k_f eligible patches of highest novelty; eligible =
    not a sink token (frame 0 patches inside the sinks are visible anyway)
    and inside the prompt. Their post-RoPE K/V become extra keys (bias 0).
  * visibility of a selected token j for query i, per KV head (each head
    selects its own tokens): j >= n_sink AND i - j >= W (j has left that
    head's recent window, so no key is counted twice: D attends to the
    UNION of sinks, window and selection) AND j's frame is complete before
    i (same rule as C segments; implied by i - j >= W when W >= 196, kept
    for small W). Masks are (query block x E) per head, never L x L.
  * text adds nothing: on text-only prompts there are no D tokens and
    D(W, k) == S(W) exactly.
  * selections are pluggable (`D_SELECTORS`: (pre-RoPE keys, values, frame
    layout) -> token positions per head): "novelty" (default), and the
    eval-only controls "reversed" (the k_f LEAST novel patches), "random"
    (k_f random patches per frame, seeded per layer, head and frame) and
    "uniform" (k_f patches evenly spaced in raster order, the same for
    every head). Text tokens are never candidates.
  * cost per head: sink + W + k_f x frames (64 + 256 + 4 x 64 at eval).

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
GROUPINGS = ("global", "4frames", "frame", "strided16", "quad")
D_SIMS = ("key", "kv")
D_SELECTIONS = ("novelty", "reversed", "random", "uniform")
D_KV_ALPHA = 0.5  # sim "kv": alpha cos_K + (1 - alpha) cos_V
D_RANDOM_SEED = 0


@dataclass(frozen=True)
class Policy:
    kind: str  # "R", "S", "C" or "D"
    window: int = 0  # recent window W (S, C and D)
    grouping: str = ""  # C only
    k_f: int = 0  # D only: exact tokens per frame
    sim: str = ""  # D only: "key" or "kv"
    select: str = ""  # D only: "novelty", "random" or "uniform"

    def __post_init__(self):
        if self.kind not in ("R", "S", "C", "D"):
            raise ValueError(f"policy kind must be R, S, C or D, got {self.kind}")
        if self.kind == "D":
            if self.k_f < 1 or self.sim not in D_SIMS or self.select not in D_SELECTIONS:
                raise ValueError(f"D needs k_f >= 1, sim in {D_SIMS}, select in {D_SELECTIONS}")
        elif self.k_f or self.sim or self.select:
            raise ValueError("k_f / sim / select are for D policies only")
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
        if self.kind == "D":
            return f"D{self.window}:k{self.k_f}" + (":kv" if self.sim == "kv" else "") + (
                f":{self.select}" if self.select != "novelty" else "")  # fmt: skip
        return f"C{self.window}:{self.grouping}"

    def kv_tokens(self, n_frames: int = EVAL_FRAMES, total_tokens: int = EVAL_TOKENS, sink: int = SINK,
                  video: bool = True) -> int:  # fmt: skip
        """KV tokens this policy keeps per head for a prompt of `total_tokens`
        with `n_frames` frames (analytic; what a real cache would hold).
        video=False: the frames are text blocks (C summarises them, D keeps
        nothing extra)."""
        if self.kind == "R":
            return total_tokens
        local = min(sink + self.window, total_tokens)
        if self.kind == "S":
            return local
        if self.kind == "D":
            return local + (self.k_f * max(n_frames, 0) if video else 0)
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
    m = re.fullmatch(r"D(\d+):k(\d+)((?::\w+)*)", s)
    if m:
        opts = [o for o in m.group(3).split(":") if o]
        sim = [o for o in opts if o in D_SIMS]
        sel = [o for o in opts if o in D_SELECTIONS]
        if len(sim) > 1 or len(sel) > 1 or len(sim) + len(sel) != len(opts):
            raise ValueError(f"can't parse D options {opts} (sim {D_SIMS}, selection {D_SELECTIONS})")
        return Policy("D", int(m.group(1)), k_f=int(m.group(2)), sim=(sim or ["key"])[0], select=(sel or ["novelty"])[0])
    raise ValueError(f"can't parse policy {s!r} (use R, S256, C256:frame, D256:k4, ...)")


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
# Exp1 + head type D (sparse exact retrieval, 4 tokens per frame).
EXP1_4TYPES_POLICIES = "R,S256,C256:frame,D256:k4"
# Exp2 + D (not queued): type gate over R/S/C/D, S: W in {128, 256, 512},
# C: W in {128, 256} x {global, frame}, D: W in {128, 256} x k_f in {1, 4}
# (key similarity); 12 branches.
EXP2_4TYPES_POLICIES = (
    "R,S128,S256,S512,"
    "C128:global,C128:frame,C256:global,C256:frame,"
    "D128:k1,D128:k4,D256:k1,D256:k4"
)


def patch_grid(tpf: int):
    """(rows, cols) of a frame's patches: square if possible (14 x 14), else 1 x tpf."""
    side = int(round(math.sqrt(tpf)))
    return (side, side) if side * side == tpf else (1, tpf)


def quadrant_patches(tpf: int):
    """Patch indices of the 4 quadrants (top-left, top-right, bottom-left,
    bottom-right) of a frame's patch grid."""
    r, c = patch_grid(tpf)
    if r < 2 or c < 2:
        raise ValueError(f"quad grouping needs a 2-D patch grid, got {r} x {c}")
    idx = np.arange(tpf).reshape(r, c)
    h, w = r // 2, c // 2
    return [idx[:h, :w].ravel(), idx[:h, w:].ravel(), idx[h:, :w].ravel(), idx[h:, w:].ravel()]


def grid_patches(tpf: int, k: int, eligible=None):
    """k patch indices evenly spaced on the frame's patch grid: the centres
    of a g x g grid of cells, g = ceil(sqrt(k)), first k in raster order.
    Patches not `eligible` (e.g. sinks) are skipped and the next points are
    taken from the g+1, g+2, ... grids (then any eligible patch in raster
    order). Deterministic."""
    r, c = patch_grid(tpf)
    ok = np.ones(tpf, bool) if eligible is None else np.asarray(eligible, bool)
    out, g = [], max(1, math.ceil(math.sqrt(k)))
    while len(out) < min(k, int(ok.sum())):
        gr, gc = min(g, r), min(g, c)
        pts = [int((2 * i + 1) * r // (2 * gr)) * c + int((2 * j + 1) * c // (2 * gc)) for i in range(gr) for j in range(gc)]
        for p in pts:
            if ok[p] and p not in out and len(out) < k:
                out.append(p)
        if gr == r and gc == c:
            out += [p for p in np.flatnonzero(ok) if p not in out][: k - len(out)]
            break
        g += 1
    return out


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
    if grouping == "quad":  # 4 sub-frame segments per frame (see quadrant_patches)
        return [[f] for f in range(n_frames) for _ in range(4)]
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


@dataclass(frozen=True)
class DFrames:
    """Video frames of one prompt as seen by a D policy.

    start, tpf, n_frames: frame t holds positions start + t*tpf + [0, tpf).
    eligible: (n_frames, tpf) bool, selectable (not a sink, inside the prompt).
    counts: tokens selected per frame, min(k_f, eligible in the frame).
    length: prompt length."""

    start: int
    tpf: int
    n_frames: int
    eligible: np.ndarray
    counts: tuple
    length: int

    @property
    def n_tokens(self) -> int:
        return int(sum(self.counts))


@dataclass(frozen=True)
class DGroup:
    """The selected tokens of one D policy: columns [offset, offset + n) of
    the extra tokens (after the C summaries), owned by local policy `local`."""

    policy: "Policy"
    local: int
    offset: int
    frames: DFrames


@dataclass
class CompSpec:
    """Extra (non-window) tokens for one prompt and one policy list: the C
    compensation summaries, then the D policies' selected exact tokens.

    avg: (E_c, L) float32 averaging matrix (row e = 1/n on segment e's tokens)
    bias: (E,) ln(n) per summary, 0 per D token
    visible_from: (E,) first position that may see token e
    member: (P_local, E) float32, 1 where local policy i uses token e
    d_groups: D policies' token groups (empty without D: then E = E_c and
        everything is as before head type D existed)
    ext_win: (E,) int32, 0 for summaries and W for a D token, which is
        hidden from queries less than W after it (it is in their window)
    """

    avg: mx.array
    bias: mx.array
    visible_from: mx.array
    member: mx.array
    sizes: List[int]
    d_groups: tuple = ()
    ext_win: Optional[mx.array] = None

    @property
    def n_extra(self) -> int:
        return int(self.bias.shape[0])

    @property
    def n_c(self) -> int:
        return int(self.avg.shape[0]) if self.avg is not None else 0


def d_frames(frame_spans, length: int, k_f: int, sink: int = SINK) -> Optional[DFrames]:
    """DFrames of equal-size contiguous video frames (None without frames)."""
    if not frame_spans:
        return None
    start, tpf = frame_spans[0][0], frame_spans[0][1] - frame_spans[0][0]
    if any(b - a != tpf or a != start + i * tpf for i, (a, b) in enumerate(frame_spans)):
        raise ValueError("D needs contiguous frames of equal size")
    pos = start + np.arange(len(frame_spans))[:, None] * tpf + np.arange(tpf)[None]
    elig = (pos >= sink) & (pos < length)
    counts = tuple(int(min(k_f, n)) for n in elig.sum(1))
    return DFrames(start, tpf, len(frame_spans), elig, counts, length)


def build_comp_spec(frame_spans, length: int, policies, sink: int = SINK, video: bool = True) -> Optional[CompSpec]:
    """Segments for every grouping used by the C policies, then the selected
    tokens of every D policy (video frames only: `video=False` for text-only
    prompts, where D == S). Returns None when there are no extra tokens.
    `policies` may include R (it is skipped: the member rows follow the
    order of the non-R policies)."""
    local = [p for p in policies if p.kind != "R"]
    groupings = sorted({p.grouping for p in local if p.kind == "C"}, key=GROUPINGS.index)
    d_pols = [(i, p) for i, p in enumerate(local) if p.kind == "D"] if video else []
    if d_pols:
        return _build_spec_with_d(frame_spans, length, local, groupings, d_pols, sink)
    if not groupings:
        return None
    rows, bias, vis, sizes, owner = [], [], [], [], []
    for g in groupings:
        for si, frames in enumerate(group_frames(g, len(frame_spans))):
            pos = np.concatenate([np.arange(*frame_spans[f]) for f in frames])
            if g == "quad":
                pos = pos[quadrant_patches(len(pos))[si % 4]]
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


def _build_spec_with_d(frame_spans, length, local, groupings, d_pols, sink):
    c = build_comp_spec(frame_spans, length, [p for p in local if p.kind != "D"], sink) if groupings else None
    n_c = c.n_extra if c is not None else 0
    bias = [float(x) for x in np.array(c.bias)] if c is not None else []
    vis = [int(x) for x in np.array(c.visible_from)] if c is not None else []
    win = [0] * n_c
    cols = []  # (owner local index) per D column
    groups = []
    for li, p in d_pols:
        fr = d_frames(frame_spans, length, p.k_f, sink)
        if fr is None or fr.n_tokens == 0:
            continue
        groups.append(DGroup(p, li, n_c + len(cols), fr))
        for t, n in enumerate(fr.counts):
            last = fr.start + t * fr.tpf + int(np.flatnonzero(fr.eligible[t]).max()) if n else 0
            for _ in range(n):
                bias.append(0.0)
                vis.append(last + 1)  # the frame is complete (as far as the prompt goes)
                win.append(p.window)
                cols.append(li)
    if not groups:
        return c
    member = np.zeros((len(local), n_c + len(cols)), np.float32)
    if c is not None:
        c_rows = [i for i, p in enumerate(local) if p.kind != "D"]
        member[c_rows, :n_c] = np.array(c.member)
    for j, li in enumerate(cols):
        member[li, n_c + j] = 1.0
    avg = c.avg if c is not None else None
    sizes = (c.sizes if c is not None else []) + [1] * len(cols)
    return CompSpec(avg, mx.array(bias, mx.float32), mx.array(vis), mx.array(member), sizes, tuple(groups), mx.array(win))


# ---------------------------------------------------------------------------
# Head type D: token selection (pluggable) and the extra keys


def _unit(x, eps=1e-12):
    return x / mx.maximum(mx.sqrt((x * x).sum(axis=-1, keepdims=True)), eps)


def _frames_view(x, fr: DFrames):
    """(B, H, n_frames, tpf, D) float32 view of the frames (zero-padded past the prompt)."""
    B, H, L, D = x.shape
    stop = fr.start + fr.n_frames * fr.tpf
    seg = x[..., fr.start : min(stop, L), :].astype(mx.float32)
    if stop > L:
        seg = mx.concatenate([seg, mx.zeros((B, H, stop - L, D), mx.float32)], axis=2)
    return seg.reshape(B, H, fr.n_frames, fr.tpf, D)


def d_cosine(x, fr: DFrames):
    """(B, H, n_frames - 1, tpf) cosine of each patch of frame t >= 1 with the
    same patch of frame t - 1, both CENTRED by the head's PREFIX mean over
    the frame tokens of frames 0..t (cumsum over frames; Qwen2's k_proj bias
    would push raw cosines towards 1). Strictly causal: frame t's cosines
    depend only on frames 0..t."""
    f = _frames_view(x, fr)  # (B, H, F, tpf, D), zero past the prompt
    pos = fr.start + np.arange(fr.n_frames)[:, None] * fr.tpf + np.arange(fr.tpf)[None]
    inside_np = (pos < fr.length).astype(np.float32)
    f = f * mx.array(inside_np)[..., None]
    count = np.maximum(np.cumsum(inside_np.sum(1)), 1.0)  # tokens in frames 0..t
    mean = mx.cumsum(f.sum(axis=3), axis=2) / mx.array(count, mx.float32)[:, None]  # (B, H, F, D)
    m = mean[:, :, 1:, None, :]  # prefix mean of frames 0..t, for t >= 1
    cur, prev = _unit(f[:, :, 1:] - m), _unit(f[:, :, :-1] - m)
    return (cur * prev).sum(-1)


def frame0_grid(fr: DFrames):
    """Frame 0 (no previous frame): counts[0] patches evenly spaced on the
    patch grid, skipping sinks (`grid_patches`). Positions, same for every head."""
    return [fr.start + p for p in grid_patches(fr.tpf, fr.counts[0], fr.eligible[0])]


def _top_by_frame(score, fr: DFrames):
    """Positions (B, H, n_tokens), frame-major: frame 0 from `frame0_grid`,
    then per frame t >= 1 the counts[t] eligible patches of highest score.
    score: (B, H, n_frames - 1, tpf) for frames 1.."""
    B, H = score.shape[:2]
    parts = []
    if fr.counts[0]:
        parts.append(mx.broadcast_to(mx.array(frame0_grid(fr), mx.int32), (B, H, fr.counts[0])))
    if fr.n_frames > 1:
        score = mx.where(mx.array(fr.eligible[1:]), score, -mx.inf)
        k = max(fr.counts[1:])
        order = mx.argsort(-score, axis=-1)[..., :k]  # (B, H, F-1, k)
        pos = order + mx.array(fr.start + np.arange(1, fr.n_frames)[:, None] * fr.tpf)
        flat = [t * k + j for t, n in enumerate(fr.counts[1:]) for j in range(n)]
        if flat:
            parts.append(mx.take(pos.reshape(B, H, -1), mx.array(flat), axis=2).astype(mx.int32))
    return mx.concatenate(parts, axis=2) if len(parts) > 1 else parts[0]


def d_novelty(keys_pre, values, fr: DFrames, sim="key"):
    """(B, H, F - 1, tpf) novelty 1 - cos of frames 1.. (no gradient)."""
    cos = d_cosine(mx.stop_gradient(keys_pre), fr)
    if sim == "kv":
        cos = D_KV_ALPHA * cos + (1 - D_KV_ALPHA) * d_cosine(mx.stop_gradient(values), fr)
    return 1.0 - cos


def select_novelty(keys_pre, values, fr: DFrames, policy, heads, layer):
    """The default: top-k_f novelty 1 - cos(centred pre-RoPE key, same patch
    of the previous frame)."""
    return mx.stop_gradient(_top_by_frame(d_novelty(keys_pre, values, fr, policy.sim), fr))


def select_reversed(keys_pre, values, fr: DFrames, policy, heads, layer):
    """Control: the k_f LEAST novel eligible patches per frame."""
    return mx.stop_gradient(_top_by_frame(-d_novelty(keys_pre, values, fr, policy.sim), fr))


def select_random(keys_pre, values, fr: DFrames, policy, heads, layer):
    """Control: counts[t] random eligible patches per frame, seeded by
    (D_RANDOM_SEED, layer, KV head, frame)."""
    B = keys_pre.shape[0]
    rows = []
    for h in heads:
        sel = []
        for t, n in enumerate(fr.counts):
            el = np.flatnonzero(fr.eligible[t])
            rng = np.random.default_rng([D_RANDOM_SEED, layer, h, t])
            sel += sorted((fr.start + t * fr.tpf + rng.choice(el, n, replace=False)).tolist())
        rows.append(sel)
    return mx.array(np.broadcast_to(np.array(rows, np.int32), (B, len(heads), fr.n_tokens)).copy())


def select_uniform(keys_pre, values, fr: DFrames, policy, heads, layer):
    """Control: in every frame the counts[t] patches evenly spaced on the
    patch grid (`grid_patches`, as frame 0 of the default), every head the same."""
    B = keys_pre.shape[0]
    sel = []
    for t, n in enumerate(fr.counts):
        sel += [fr.start + t * fr.tpf + p for p in grid_patches(fr.tpf, n, fr.eligible[t])]
    return mx.array(np.broadcast_to(np.array(sel, np.int32), (B, len(heads), len(sel))).copy())


# selection name -> fn(pre-RoPE keys (B, Hkv, L, D), values, DFrames, policy,
# KV head ids, layer) -> token positions (B, Hkv, frames.n_tokens), frame-major.
D_SELECTORS = {"novelty": select_novelty, "reversed": select_reversed, "random": select_random, "uniform": select_uniform}


def extra_kv(keys, values, comp: CompSpec, keys_pre=None, heads=None, layer: int = 0):
    """(ck, cv, pos): the extra keys/values (B, Hkv, E, D) float32, C
    summaries then D tokens, and pos (B, Hkv, E) int32, each D token's
    position (summaries: -2^30, never hidden), or None without D.
    heads: the KV head ids of `keys` (default all), for seeded controls."""
    if not comp.d_groups:
        ck, cv = compensation_kv(keys, values, comp)
        return ck, cv, None
    B, Hkv, _, D = keys.shape
    heads = list(range(Hkv)) if heads is None else list(heads)
    ks, vs, ps = [], [], []
    if comp.n_c:
        ck, cv = compensation_kv(keys, values, comp)
        ks.append(ck)
        vs.append(cv)
        ps.append(mx.full((B, Hkv, comp.n_c), -(2**30), mx.int32))
    for g in comp.d_groups:
        pos = D_SELECTORS[g.policy.select](keys_pre, values, g.frames, g.policy, heads, layer)
        idx = mx.broadcast_to(pos[..., None], pos.shape + (D,))
        ks.append(mx.take_along_axis(keys, idx, axis=2).astype(mx.float32))
        vs.append(mx.take_along_axis(values, idx, axis=2).astype(mx.float32))
        ps.append(pos)
    return mx.concatenate(ks, axis=2), mx.concatenate(vs, axis=2), mx.concatenate(ps, axis=2)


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
    return build_comp_spec(spans, L, policies, sink, video=bool(len(vid)))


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
    ext_pos: Optional[mx.array] = None,
) -> mx.array:
    """sum_i weights[h, i] * Attn_i(q) over the local (S/C/D) policies.

    queries (B, H, L, D); keys, values (B, Hkv, L, D), the full prompt (no
    cache). windows: W of each local policy. weights: (Hkv, P_local), need
    not sum to 1. comp_keys / comp_values: (B, Hkv, E, D) compensation tokens,
    comp: their CompSpec (bias, visibility, which policy uses which token).
    ext_pos: (B, Hkv, E) positions of the extra tokens when D tokens are
    among them (`extra_kv`); a D token is then also hidden from queries
    less than its policy's W after it (already in their window).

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
        dpos = None
        if ext_pos is not None and comp.d_groups:
            dpos = ext_pos[:, :, None, None, :]  # (B, Hkv, 1, 1, E)
            dwin = comp.ext_win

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
            if dpos is not None:  # D: outside the window too -> (B, Hkv, 1, Lb, E)
                vis = vis & ((q_pos - dpos) >= dwin)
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
    layer_idx: int = 0,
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
    has_d = comp is not None and bool(comp.d_groups)
    keys_pre = keys if has_d and not offset else None  # D selects on pre-RoPE keys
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
        _build_bounded_cache(cache, keys, values, weights, policies, comp, sink, L, keys_pre, layer_idx)
    elif cache is not None:
        cache["k"], cache["v"], cache["offset"] = keys, values, L
        if has_d:
            cache["ck"], cache["cv"], cache["cpos"] = extra_kv(keys, values, comp, keys_pre, layer=layer_idx)
        elif comp is not None and comp.n_extra:
            cache["ck"], cache["cv"] = compensation_kv(keys, values, comp)

    r_idx = [i for i, p in enumerate(policies) if p.kind == "R"]
    l_idx = [i for i, p in enumerate(policies) if p.kind != "R"]
    windows = [policies[i].window for i in l_idx]

    def local(q, k, v, w, heads=None):
        ck = cv = pos = None
        if has_d:
            if cache is not None and "ck" in cache and q.shape[1] == attn.n_heads:
                ck, cv, pos = cache["ck"], cache["cv"], cache["cpos"]
            else:
                kp = keys_pre if heads is None else _take_heads(keys_pre, heads, 1)
                ck, cv, pos = extra_kv(k, v, comp, kp, heads, layer_idx)
            return mixed_local_attention(q, k, v, attn.scale, sink, windows, w, ck, cv, comp, block_size, pos)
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
            parts.append(local(_take_heads(queries, l_heads, G), _take_heads(keys, l_heads, 1), _take_heads(values, l_heads, 1), w,
                               l_heads))  # fmt: skip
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


def _build_bounded_cache(cache, keys, values, weights, policies, comp, sink, L, keys_pre=None, layer_idx=0):
    """A real per-policy cache after prefill (needs one-hot weights): R heads
    keep every token; S/C/D heads keep the sinks and their last W - 1 tokens
    (the next query completes the window); C heads also keep their F
    segment summaries (key, value, ln n bias), D heads their selected exact
    tokens (bias 0, positions kept to hide them while still in the window);
    both appended once and frozen."""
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
            if p.kind == "D" and comp is not None and comp.d_groups:
                sel = [e for e in range(comp.n_extra) if comp.member[local_rows.index(i), e].item() > 0]
                if sel:
                    ck, cv, pos = extra_kv(k, v, comp, _take_heads(keys_pre, heads, 1), heads, layer_idx)
                    idx = mx.array(sel)
                    g["ck"] = mx.take(ck, idx, axis=2).astype(keys.dtype)
                    g["cv"] = mx.take(cv, idx, axis=2).astype(values.dtype)
                    g["cbias"] = mx.take(comp.bias, idx)
                    g["cpos"] = mx.take(pos, idx, axis=2)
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
            if "cpos" in g:  # D: selected tokens, hidden while still inside this query's window
                n = kk.shape[2]
                kk = mx.concatenate([kk, g["ck"]], axis=2)
                vv = mx.concatenate([vv, g["cv"]], axis=2)
                ok = (cache["offset"] - g["cpos"]) >= p.window  # (B, h, E)
                ext = mx.where(ok, 0.0, -mx.inf).astype(q.dtype)
                ext = mx.repeat(ext, G, axis=1)[:, :, None, :]  # (B, h*G, 1, E)
                mask = mx.concatenate([mx.zeros(ext.shape[:3] + (n,), q.dtype), ext], axis=-1)
            elif "ck" in g:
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
        if "cpos" in cache:  # D tokens: outside the query's window too
            vis = vis & ((q_pos - cache["cpos"][:, :, None, None, :]) >= comp.ext_win)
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

        def block(h, w, layer=layer, c=None if cache is None else cache[li], li=li):
            x = layer.input_layernorm(h)
            h = h + multipolicy_attention(layer.self_attn, x, w, policies, comp, sink, hard, cache=c, layer_idx=li)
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
