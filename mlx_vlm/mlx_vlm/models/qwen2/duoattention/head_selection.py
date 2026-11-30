from ..language import Attention, DuoAttention


def set_duo_attention(
    language_model,
    enabled,
    retrieval_heads=None,
    sink_size=64,
    recent_size=256,
):

    layers = language_model.layers
    if retrieval_heads is not None and len(retrieval_heads) != len(layers):
        raise ValueError(
            f"expected {len(layers)} retrieval_heads entries (one per layer), "
            f"got {len(retrieval_heads)}"
        )

    for i, layer in enumerate(layers):
        old = layer.self_attn
        # Can siwth back and forth between original and 
        # DuoAttenion version without reloading model
        if enabled:
            attn = old if isinstance(old, DuoAttention) else DuoAttention(layer.args)
            attn.sink_size = sink_size
            attn.recent_size = recent_size
            if retrieval_heads is not None:
                attn.set_retrieval_heads(retrieval_heads[i])
        else:
            attn = old if type(old) is Attention else Attention(layer.args)

        if attn is not old:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "rope"):
                setattr(attn, name, getattr(old, name))
            layer.self_attn = attn
        layer.use_duo = enabled
