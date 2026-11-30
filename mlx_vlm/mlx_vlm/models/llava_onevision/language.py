from typing import Optional

import mlx.core as mx
import mlx.nn as nn

from ..base import LanguageModelOutput
from ..qwen2.language import Qwen2Model
from .config import TextConfig

from ..cache import DuoKVCache, KVCache


class LanguageModel(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.model = Qwen2Model(config)
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        mask: mx.array = None,
        cache=None,
        inputs_embeds: Optional[mx.array] = None,
        **kwargs,
    ):
        out = self.model(inputs, cache=cache, input_embeddings=inputs_embeds)
        if self.config.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        return LanguageModelOutput(out)

    def sanitize(self, weights):
        if self.config.tie_word_embeddings:
            weights.pop("language_model.lm_head.weight", None)
        return {
            k: v for k, v in weights.items() if "self_attn.rotary_emb.inv_freq" not in k
        }

    @property
    def layers(self):
        return self.model.layers
    
    def make_cache(self):
        caches = []
        for layer in self.layers:
            attn = layer.self_attn
            if layer.use_duo:
                caches.append(
                    DuoKVCache(
                        num_ret_heads=attn.num_ret_heads,
                        sink_size=attn.sink_size,
                        recent_size=attn.recent_size,
                    )
                )
            else:
                caches.append(KVCache())
        return caches
