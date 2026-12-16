"""A minimal language model assembled from the blocks in src/model.

The repository has no layer or model class yet. This one exists only to produce the
numbers and figures of the model walkthroughs in explanation.pdf.
"""

from __future__ import annotations

import math

import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig
from src.model.attention import make_attention
from src.model.mlp import make_mlp
from src.model.norm import make_norm
from src.model.positional import make_absolute_pos


class Layer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.pre_norm = cfg.norm_position == "pre"
        self.attn_norm = make_norm(cfg)
        self.attn = make_attention(cfg)
        self.mlp_norm = make_norm(cfg)
        self.mlp = make_mlp(cfg)

    def forward(self, x, offset=0, layer_cache=None):
        if self.pre_norm:
            x = x + self.attn(self.attn_norm(x), offset, layer_cache)
            x = x + self.mlp(self.mlp_norm(x))
        else:
            x = self.attn_norm(x + self.attn(x, offset, layer_cache))
            x = self.mlp_norm(x + self.mlp(x))
        return x


class LanguageModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        sinusoidal = cfg.position_embedding_type == "sinusoidal"
        self.embed_scale = math.sqrt(cfg.hidden_size) if sinusoidal else 1.0
        self.pos = make_absolute_pos(cfg)
        self.layers = nn.ModuleList([Layer(cfg) for _ in range(cfg.num_hidden_layers)])
        pre = cfg.norm_position == "pre"
        self.final_norm = make_norm(cfg) if pre else nn.Identity()
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(self, ids, offset=0, cache=None):
        x = self.embed_tokens(ids) * self.embed_scale
        if self.pos is not None:
            x = x + self.pos(ids.size(1), offset)
        for i, layer in enumerate(self.layers):
            x = layer(x, offset, None if cache is None else cache.layer(i))
        if cache is not None:
            cache.seq_len += ids.size(1)
        return self.lm_head(self.final_norm(x))


def training_loss(model: LanguageModel, ids):
    logits = model(ids[:, :-1])
    loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
    aux = sum(getattr(layer.mlp, "aux_loss", 0.0) for layer in model.layers)
    return loss + model.cfg.router_aux_loss_coef * aux
