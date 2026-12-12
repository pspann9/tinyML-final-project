"""R/S/C outputs of the multi-policy code, for the bit-exact regression test
(tests/test_sparse_d.py::test_rsc_outputs_bit_identical_to_8ac63c9).

The golden file tests/data/rsc_golden_8ac63c9.npz was written by
`python -m tests.rsc_golden` at commit 8ac63c9 (before head type D). Adding
D must not change any R/S/C number: every array is compared with
np.array_equal (bitwise), on the CPU."""

from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_vlm.models.qwen2.duoattention.multipolicy import (
    GateSpec,
    assignment_weights,
    build_comp_spec,
    comp_spec_for_ids,
    compensation_kv,
    mixed_local_attention,
    multipolicy_attention,
    multipolicy_forward,
    parse_policies,
    policy_costs,
    video_frame_spans,
)

GOLDEN = Path(__file__).parent / "data" / "rsc_golden_8ac63c9.npz"
SINK, TPF, START, F = 3, 16, 5, 5
L = START + F * TPF + 7
SPANS = video_frame_spans(START, F, TPF)
ORDERS = ["R,S10,C10:global,C10:4frames,C10:frame,C10:strided16,S6,C6:frame", "R,S10,C10:frame", "R,S10", "S10,C10:frame"]


def _cfg(heads, kv, hd, layers=2):
    from tests.duo_reference import config

    return config(heads, kv, hd, layers=layers)


def compute():
    from mlx_vlm.models.qwen2.language import Attention, LanguageModel

    mx.set_default_device(mx.cpu)
    out = {}
    # 1. the kernel
    mx.random.seed(0)
    q, k, v = mx.random.normal((1, 4, L, 8)), mx.random.normal((1, 2, L, 8)), mx.random.normal((1, 2, L, 8))
    pols = parse_policies(ORDERS[0])
    local = [p for p in pols if p.kind != "R"]
    comp = build_comp_spec(SPANS, L, pols, SINK)
    ck, cv = compensation_kv(k, v, comp)
    w = mx.softmax(mx.random.normal((2, len(local)), key=mx.random.key(1)), -1)
    for blk in (8, 16, 512):
        out[f"kernel_b{blk}"] = mixed_local_attention(q, k, v, 0.35, SINK, [p.window for p in local], w, ck, cv, comp, blk)
    out["costs"] = policy_costs(pols)
    # 2. one layer, soft / hard, + gradients w.r.t. the gate logits
    mx.random.seed(0)
    attn = Attention(_cfg(6, 3, 8))
    for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
        proj.bias = mx.random.normal(proj.bias.shape)
    mx.eval(attn.parameters())
    x = mx.random.normal((1, L, 48), key=mx.random.key(3))
    for oi, order in enumerate(ORDERS):
        pols = parse_policies(order)
        comp = build_comp_spec(SPANS, L, pols, SINK)
        spec = GateSpec(pols)
        params = spec.init(1, 3, mx.array([[0.9, 0.2, 0.5]]) if "R" in spec.types else None)
        params = {kk: vv + mx.random.normal(vv.shape, key=mx.random.key(4)) for kk, vv in params.items()}
        wt = spec.weights(params, 0.7)[0]
        out[f"attn_soft_{oi}"] = multipolicy_attention(attn, x, wt, pols, comp, SINK, block_size=16)
        names = [p.name for p in pols]
        hw = assignment_weights([[names[i % len(names)] for i in range(3)]], pols)[0]
        out[f"attn_hard_{oi}"] = multipolicy_attention(attn, x, hw, pols, comp, SINK, hard=True, block_size=16)

        def loss(p):
            return multipolicy_attention(attn, x, spec.weights(p, 0.7)[0], pols, comp, SINK, block_size=16).square().mean()

        for name, g in mx.grad(loss)(params).items():
            out[f"grad_{oi}_{name}"] = g
    # 3. two-layer LM: prefill + decode (mask simulation and bounded cache), hard and soft
    mx.random.seed(1)
    lm = LanguageModel(_cfg(6, 3, 8))
    mx.eval(lm.parameters())
    ids = mx.random.randint(0, 100, (1, L))
    P = L - 3
    for oi, order in enumerate(ORDERS):
        pols = parse_policies(order)
        names = [p.name for p in pols]
        hw = assignment_weights([[names[i % len(names)] for i in range(3)], [names[(i + 1) % len(names)] for i in range(3)]], pols)
        comp = build_comp_spec(SPANS, P, pols, SINK)
        for mode, w, bounded in (("hard", hw, False), ("bounded", hw, True), ("soft", mx.softmax(mx.random.normal(hw.shape, key=mx.random.key(7)), -1), False)):
            cache = [{"bounded": True} if bounded else {} for _ in lm.layers]
            hs = [multipolicy_forward(lm, ids[:, :P], w, pols, comp, sink=SINK, checkpoint=False, hard=mode != "soft", cache=cache)]
            for t in range(P, L):
                hs.append(multipolicy_forward(lm, ids[:, t : t + 1], w, pols, comp, sink=SINK, checkpoint=False, hard=mode != "soft", cache=cache))
            out[f"lm_{mode}_{oi}"] = mx.concatenate(hs, axis=1)
        out[f"lm_full_{oi}"] = multipolicy_forward(lm, ids, hw, pols, build_comp_spec(SPANS, L, pols, SINK), sink=SINK, checkpoint=True, hard=False)
    # 4. comp spec of a text-only prompt
    c = comp_spec_for_ids(mx.zeros((1, 700), mx.int32), parse_policies("R,S256,C256:frame"), None, 64)
    out["text_comp_avg"], out["text_comp_bias"], out["text_comp_vis"] = c.avg, c.bias, c.visible_from
    return {kk: np.array(vv) for kk, vv in out.items()}


if __name__ == "__main__":
    arrays = compute()
    GOLDEN.parent.mkdir(exist_ok=True)
    np.savez_compressed(GOLDEN, **arrays)
    print(f"wrote {GOLDEN}: {len(arrays)} arrays")
