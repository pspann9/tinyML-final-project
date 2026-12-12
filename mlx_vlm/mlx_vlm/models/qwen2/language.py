from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import shard_linear

from ..base import (
    LanguageModelOutput,
    create_attention_mask,
    scaled_dot_product_attention,
)
from ..mlp import SwiGLUMLP as MLP
from ..rope_utils import initialize_rope
from .config import ModelConfig
from .duoattention.pooled import PooledConfig, pooled_kv
from .duoattention.streaming import streaming_attention


class Attention(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()

        dim = args.hidden_size
        self.n_heads = n_heads = args.num_attention_heads
        assert args.num_key_value_heads is not None
        self.n_kv_heads = n_kv_heads = args.num_key_value_heads

        head_dim = args.hidden_size // n_heads
        self.scale = head_dim**-0.5

        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=True)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=True)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=True)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)

        self.rope = initialize_rope(
            head_dim,
            base=args.rope_theta,
            traditional=args.rope_traditional,
            scaling_config=args.rope_scaling,
            max_position_embeddings=args.max_position_embeddings,
        )

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, L, D = x.shape

        queries, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        queries = queries.reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
        keys = keys.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        if cache is not None:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)

        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)
    

class DuoAttention(Attention):
    """Attention split into retrieval heads (full KV cache) and streaming heads
    (attention sinks + a window of recent tokens), as in DuoAttention.

    Like the paper, the projection weights are reordered once, when the
    retrieval heads are set, so each kind of head sits in one contiguous block:
    the forward pass slices the heads apart instead of gathering them, and the
    attention output already matches o_proj's (reordered) input columns.

    `_kv_order[p]` is the original KV head stored at position p of q/k/v_proj's
    output rows and o_proj's input columns (each KV head carries its group of
    query heads). `_retrieval_first` says whether the retrieval block comes
    first or last. The weights are only permuted when the retrieval heads are
    not already one block at either end, so with 2 KV heads (OneVision-0.5B)
    they are never copied. Call `restore_head_order` before using the
    projections anywhere else (set_duo_attention does this when switching off):
    while reordered, don't save, load, shard or train the weights, since head
    indices in them no longer match the original model's.
    """

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.retrieval_heads = tuple(range(self.n_kv_heads))
        self._kv_order = tuple(range(self.n_kv_heads))
        self._retrieval_first = True
        self.sink_size = 64
        self.recent_size = 256
        # Opt-in pooled-frame keys for streaming heads (duoattention/pooled.py).
        self.pooled = PooledConfig()
        self.pooled_frames = None

    @property
    def num_ret_heads(self) -> int:
        return len(self.retrieval_heads)

    @property
    def is_reordered(self) -> bool:
        return self._kv_order != tuple(range(self.n_kv_heads))

    def set_retrieval_heads(self, heads):
        heads = tuple(sorted(int(h) for h in heads))
        if len(set(heads)) != len(heads) or any(h < 0 or h >= self.n_kv_heads for h in heads):
            raise ValueError(f"retrieval heads must be unique KV head indices")
        new_order, retrieval_first = head_layout(self._kv_order, heads)
        if new_order is not None:
            self._reorder(new_order)  # may raise; then nothing has changed
        self._retrieval_first = retrieval_first
        self.retrieval_heads = heads

    def restore_head_order(self):
        """Put the weights back in the original head order."""
        if self.is_reordered:
            self._reorder(tuple(range(self.n_kv_heads)))

    def _reorder(self, new_order):
        # Build every permuted array before assigning any, so a failure (e.g. a
        # quantization group straddling two heads) leaves the layer untouched.
        updates = permuted_projections(self, self._kv_order, new_order)
        for proj, params in updates:
            proj.update(params)
        mx.eval([params for _, params in updates])
        self._kv_order = tuple(new_order)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        B, L, D = x.shape

        queries, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        queries = queries.reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
        keys = keys.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        offset = cache.offset if cache is not None else 0
        keys_pre = keys
        queries = self.rope(queries, offset=offset)
        keys = self.rope(keys, offset=offset)

        # Heads are stored as [retrieval | streaming] or [streaming | retrieval].
        group = self.n_heads // self.n_kv_heads
        n_ret = self.num_ret_heads
        n_str = self.n_kv_heads - n_ret
        split = n_ret if self._retrieval_first else n_str

        def blocks(t, per_kv):
            first, last = t[:, : split * per_kv], t[:, split * per_kv :]
            return (first, last) if self._retrieval_first else (last, first)

        (q_r, q_s), (k_r, k_s), (v_r, v_s) = (
            blocks(queries, group), blocks(keys, 1), blocks(values, 1)
        )
        if n_ret == 0:
            q_r = k_r = v_r = None
        if n_str == 0:
            q_s = k_s = v_s = None

        # Pooled-frame branch: built from this call's new streaming keys.
        pooled = None
        if n_str and self.pooled.p and self.pooled_frames is not None and L > 1:
            _, k_s_pre = blocks(keys_pre, 1)
            pooled = pooled_kv(
                k_s, k_s_pre, v_s, self.pooled_frames, self.pooled, offset, self.rope,
                self.sink_size, self.recent_size,
            )
            if cache is not None:
                cache.pooled = pooled[0], pooled[1], pooled[3]

        retrieval_mask = mask
        if cache is not None:
            k_s, v_s, k_r, v_r = cache.update_and_fetch(k_s, v_s, k_r, v_r)

        out_r = out_s = None
        if n_ret:
            out_r = mx.fast.scaled_dot_product_attention(
                q_r, k_r, v_r, scale=self.scale, mask=retrieval_mask
            )
        if n_str:
            if L == 1 and cache is not None:
                # Decoding: the streaming cache holds exactly sink + recent
                # tokens (in rotated order), all of them visible.
                mask_s = None
                if getattr(cache, "pooled", None) is not None:
                    # Every frame is complete: all pooled tokens are visible.
                    pk, pv, bias = cache.pooled
                    n = k_s.shape[2]
                    k_s = mx.concatenate([k_s, pk], axis=2)
                    v_s = mx.concatenate([v_s, pv], axis=2)
                    if bias:
                        mask_s = mx.concatenate(
                            [mx.zeros((n,), q_s.dtype), mx.full((pk.shape[2],), bias, q_s.dtype)]
                        )[None]
                out_s = mx.fast.scaled_dot_product_attention(
                    q_s, k_s, v_s, scale=self.scale, mask=mask_s
                )
            else:
                # Prefill (or no cache): only sink + recent keys per query.
                extra = {}
                if pooled is not None:
                    pk, pv, visible_from, bias = pooled
                    # streaming_attention's key index of position P is
                    # (K - L) + (P - offset).
                    first_query = k_s.shape[2] - L
                    extra = dict(
                        extra_keys=pk,
                        extra_values=pv,
                        extra_visible_from=visible_from - offset + first_query,
                        extra_bias=bias,
                    )
                out_s = streaming_attention(
                    q_s, k_s, v_s, self.scale, self.sink_size, self.recent_size, **extra
                )

        if out_r is None or out_s is None:
            output = out_s if out_r is None else out_r
        elif self._retrieval_first:
            output = mx.concatenate([out_r, out_s], axis=1)
        else:
            output = mx.concatenate([out_s, out_r], axis=1)

        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)


def head_layout(current_order, heads):
    """(new_order or None, retrieval_first) for putting `heads` in one block.

    new_order is None when the retrieval heads already form a block at either
    end of `current_order` (no weights need to move); otherwise retrieval heads
    go first, each block in ascending original order, as in the paper.
    """
    heads = tuple(sorted(heads))
    n_kv, n_ret = len(current_order), len(heads)
    if set(current_order[:n_ret]) == set(heads):
        return None, True
    if set(current_order[n_kv - n_ret :]) == set(heads):
        return None, False
    streaming = tuple(h for h in range(n_kv) if h not in heads)
    return heads + streaming, True


def permuted_projections(attn, current_order, new_order):
    """[(projection, permuted params)] taking `attn`'s q/k/v/o projections from
    `current_order` to `new_order`. Nothing is assigned or evaluated, so this
    doubles as a cheap check that the projections can be reordered."""
    moves = [tuple(current_order).index(h) for h in new_order]
    updates = [
        (proj, _permute_head_blocks(proj, moves, axis=0))  # output rows (+ bias)
        for proj in (attn.q_proj, attn.k_proj, attn.v_proj)
    ]
    updates.append((attn.o_proj, _permute_head_blocks(attn.o_proj, moves, axis=-1)))
    return updates


def _permute_head_blocks(module: nn.Module, moves, axis: int) -> dict:
    """`module`'s parameters reordered along `axis` in len(moves) equal blocks,
    one per KV head: block p of the result is block moves[p] of the input.

    Works for nn.Linear and nn.QuantizedLinear. Along the output rows (axis 0)
    every parameter (weight, bias, scales, biases) has one row per output
    feature. Along the input columns (axis -1) the packed weight, scales and
    biases each split evenly into per-head blocks only when no quantization
    group or packed word straddles two heads, which is checked. An output bias
    is not touched by an input-column permutation.
    """
    if not isinstance(module.get("weight"), mx.array):
        # e.g. a LoRA wrapper, whose weights live in a sub-module: permuting
        # only part of it would silently change the outputs.
        raise ValueError(
            f"can't reorder heads of a {type(module).__name__}; only Linear and "
            "QuantizedLinear projections are supported (merge LoRA adapters first)"
        )
    n = len(moves)
    names = ["weight", "scales", "biases"] if axis == -1 else ["weight", "bias", "scales", "biases"]
    params = {}
    for name in names:
        arr = module.get(name)
        if arr is None:
            continue
        size = arr.shape[axis]
        if size % n:
            raise ValueError(
                f"can't reorder {type(module).__name__}.{name}: dimension {size} "
                f"doesn't split into {n} per-head blocks (quantization group "
                "straddles two heads)"
            )
        width = size // n
        idx = mx.array([m * width + i for m in moves for i in range(width)])
        params[name] = mx.take(arr, idx, axis=axis)
    return params


class TransformerBlock(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()
        self.num_attention_heads = args.num_attention_heads
        self.hidden_size = args.hidden_size
        self.use_duo = getattr(args, "use_duo_attention", False)
        self.self_attn = DuoAttention(args) if self.use_duo else Attention(args)
        self.mlp = MLP(args.hidden_size, args.intermediate_size)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        self.args = args

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        r = self.self_attn(self.input_layernorm(x), mask, cache)
        h = x + r
        r = self.mlp(self.post_attention_layernorm(h))
        out = h + r
        return out


class Qwen2Model(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size
        self.num_hidden_layers = args.num_hidden_layers
        assert self.vocab_size > 0
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            TransformerBlock(args=args) for _ in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        inputs: mx.array,
        cache=None,
        input_embeddings: Optional[mx.array] = None,
    ):
        if input_embeddings is not None:
            h = input_embeddings
        else:
            h = self.embed_tokens(inputs)

        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(h, cache[0])

        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)

        return self.norm(h)


class Model(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = Qwen2Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache=None,
        input_embeddings: Optional[mx.array] = None,
    ):
        out = self.model(inputs, cache, input_embeddings)
        if self.args.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        return out

    def sanitize(self, weights):
        if self.args.tie_word_embeddings:
            weights.pop("lm_head.weight", None)
        return {
            k: v for k, v in weights.items() if "self_attn.rotary_emb.inv_freq" not in k
        }

    def shard(self, group: Optional[mx.distributed.Group] = None):
        group = group or mx.distributed.init()
        N = group.size()
        for layer in self.model.layers:
            layer.self_attn.q_proj = shard_linear(
                layer.self_attn.q_proj, "all-to-sharded", group=group
            )
            layer.self_attn.k_proj = shard_linear(
                layer.self_attn.k_proj, "all-to-sharded", group=group
            )
            layer.self_attn.v_proj = shard_linear(
                layer.self_attn.v_proj, "all-to-sharded", group=group
            )
            layer.self_attn.o_proj = shard_linear(
                layer.self_attn.o_proj, "sharded-to-all", group=group
            )
            layer.self_attn.n_heads //= N
            layer.self_attn.n_kv_heads //= N

            layer.mlp.gate_proj = shard_linear(
                layer.mlp.gate_proj, "all-to-sharded", group=group
            )
            layer.mlp.down_proj = shard_linear(
                layer.mlp.down_proj, "sharded-to-all", group=group
            )
            layer.mlp.up_proj = shard_linear(
                layer.mlp.up_proj, "all-to-sharded", group=group
            )

    @property
    def layers(self):
        return self.model.layers


class LanguageModel(nn.Module):
    def __init__(self, args: ModelConfig):
        super().__init__()
        self.args = args
        self.config = args
        self.model_type = args.model_type
        self.model = Qwen2Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: Optional[mx.array] = None,
        cache=None,
        input_embeddings: Optional[mx.array] = None,
        inputs_embeds: Optional[mx.array] = None,
        **kwargs,
    ) -> LanguageModelOutput:
        if inputs is None:
            inputs = kwargs.get("input_ids")
        if inputs_embeds is None:
            inputs_embeds = input_embeddings

        out = self.model(inputs, cache, inputs_embeds)
        if self.args.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        return LanguageModelOutput(logits=out)

    def sanitize(self, weights):
        return Model.sanitize(self, weights)

    def shard(self, group=None):
        Model.shard(self, group)

    @property
    def layers(self):
        return self.model.layers

    @property
    def head_dim(self):
        return self.args.hidden_size // self.args.num_attention_heads

    @property
    def n_kv_heads(self):
        return self.args.num_key_value_heads
