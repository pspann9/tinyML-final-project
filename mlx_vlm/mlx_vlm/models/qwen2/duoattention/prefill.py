"""Chunked pre-filling, as in DuoAttention (Sec. 3.4 of the paper).

The prompt goes through the model `chunk_size` tokens at a time. Retrieval
heads keep every token; after each chunk the streaming heads' cache is pruned
to sink + recent tokens, so their memory and per-chunk attention cost stay
constant instead of growing with the prompt. Activations (the MLP's
chunk x intermediate tensor, the attention scores) are bounded by the chunk
too, which is what keeps peak memory flat on long video prompts.

Every query still sees exactly the tokens it would see without chunking
(retrieval: all earlier tokens; streaming: the sinks plus the last
`recent_size` tokens), so the result matches one-shot pre-fill up to float
rounding for any chunk size. Works with plain KVCache layers too, so the
full-attention baseline can be pre-filled the same way for a fair comparison.
"""

from typing import Optional

import mlx.core as mx

from ...cache import DuoKVCache


def chunked_prefill(
    lm,
    inputs: mx.array,
    cache,
    input_embeddings: Optional[mx.array] = None,
    chunk_size: Optional[int] = None,
) -> mx.array:
    """Run the prompt through `lm.model` (a Qwen2Model, or anything with its
    call signature) and fill `cache`.

    Args:
        lm: the language model (anything with a `.model`).
        inputs: token ids, shape (B, L).
        cache: one cache per layer, e.g. `lm.make_cache()`.
        input_embeddings: optional (B, L, D) embeddings (video features spliced
            in); when given they are used instead of embedding `inputs`.
        chunk_size: tokens per chunk; None or >= L runs the prompt in one pass.

    Returns:
        The final norm's output at the last prompt position, shape (B, D).
        Project it with the LM head to get next-token logits; projecting only
        this row avoids materialising L x vocab logits.
    """
    L = inputs.shape[1]
    if input_embeddings is not None and input_embeddings.shape[1] != L:
        raise ValueError(
            f"inputs has {L} tokens but input_embeddings has {input_embeddings.shape[1]}"
        )
    if L == 0:
        raise ValueError("empty prompt")
    if chunk_size is None:
        chunk_size = L
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    hidden = None
    for start in range(0, L, chunk_size):
        end = min(start + chunk_size, L)
        embeds = None if input_embeddings is None else input_embeddings[:, start:end]
        hidden = lm.model(inputs[:, start:end], cache=cache, input_embeddings=embeds)
        hidden = hidden[:, -1]
        for c in cache:
            if isinstance(c, DuoKVCache):
                c.compact()
        # Evaluate before the next chunk so its graph (and the pruned tokens)
        # can be freed; otherwise the whole prompt's graph is built lazily.
        mx.eval(hidden, [c.state for c in cache])
    return hidden
