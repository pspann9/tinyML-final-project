import mlx.core as mx

from ...base import scaled_dot_product_attention
from .streaming import streaming_attention


def gated_attention(
    attn,
    x: mx.array,
    gates: mx.array,
    mask="causal",
    sink_size: int = 64,
    recent_size: int = 256,
) -> mx.array:
    if getattr(attn, "is_reordered", False):
        raise ValueError(
            "gated_attention needs the original head order; call "
            "set_duo_attention(lm, False) before training gates"
        )
    B, L, D = x.shape

    queries, keys, values = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)

    queries = queries.reshape(B, L, attn.n_heads, -1).transpose(0, 2, 1, 3)
    keys = keys.reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    values = values.reshape(B, L, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

    queries = attn.rope(queries)
    keys = attn.rope(keys)

    retrieval_output = scaled_dot_product_attention(
        queries, keys, values, cache=None, scale=attn.scale, mask=mask
    )
    streaming_output = streaming_attention(
        queries, keys, values, attn.scale, sink_size, recent_size
    )

    group_size = attn.n_heads // attn.n_kv_heads
    gates = mx.repeat(gates, group_size).reshape(1, attn.n_heads, 1, 1)
    gates = gates.astype(retrieval_output.dtype)

    output = gates * retrieval_output + (1 - gates) * streaming_output
    output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
    return attn.o_proj(output)


def gated_forward(
    lm,
    ids: mx.array,
    gates: mx.array,
    sink_size: int = 64,
    recent_size: int = 256,
    input_embeddings=None,
    checkpoint: bool = True,
) -> mx.array:
    m = lm.model
    h = input_embeddings if input_embeddings is not None else m.embed_tokens(ids)
    for layer, layer_gates in zip(m.layers, gates):

        def block(h, layer_gates, layer=layer):
            x = layer.input_layernorm(h)
            h = h + gated_attention(
                layer.self_attn, x, layer_gates, "causal", sink_size, recent_size
            )
            return h + layer.mlp(layer.post_attention_layernorm(h))

        h = mx.checkpoint(block)(h, layer_gates) if checkpoint else block(h, layer_gates)
    return m.norm(h)
