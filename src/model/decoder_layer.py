"""
Decoder layer: attention + MLP, each with a residual connection and a
normalization. A Transformer is essentially a stack of these layers.

    Attention:  moves information BETWEEN tokens      (see attention.py).
    MLP:        processes each token on its OWN       (see mlp.py).
    Norm:       keeps the activation scale stable     (see norm.py).

Where to put the norm (cfg.norm_position)
-----------------------------------------
    pre-norm  (GPT-2 onwards):   x = x + Attn(Norm(x));   x = x + MLP(Norm(x))
    post-norm (2017 paper):      x = Norm(x + Attn(x));   x = Norm(x + MLP(x))

Why the residual "x + ..."? Each sub-layer only has to learn a CORRECTION to
x, and the derivative of x + F(x) is I + F'(x): the identity term lets the
gradient flow even when F' is very small (He et al., 2015, arXiv:1512.03385).

Why pre-norm? The path from the output back to the input is never normalized,
only added to, so deep models train stably with little warmup. In post-norm
the gradient must cross every norm, and training can diverge without a
careful warmup (Xiong et al., 2020, arXiv:2002.04745).
"""

from __future__ import annotations

import torch.nn as nn

from ..config import ModelConfig
from .attention import make_attention
from .mlp import make_mlp
from .norm import make_norm


class LabDecoderLayer(nn.Module):
    """
    One Transformer block. This is the pre-norm data flow:

        x (B, T, C) ──┬──> input_layernorm ──> self_attn ──> dropout ──┐
                      └───────────────────────────────────────────────(+)
                                                                       │
                      ┌────────────────────────────────────────────────┤
                      │    post_attention_layernorm ──> mlp ──> dropout
                      └───────────────────────────────────────────────(+)──> (B, T, C)

    The output has the same shape as the input, which is why any number of
    layers (cfg.num_hidden_layers) can be stacked one after another.

    Why factories (make_norm, make_attention, make_mlp)?
        The layer only knows the ROLE of each piece; the config picks the
        implementation. Changing MHA for MLA, or a GPT-2 MLP for SwiGLU or
        MoE, needs no change here.

    Why these submodule names?
        input_layernorm, self_attn, post_attention_layernorm and mlp are the
        names used by LlamaDecoderLayer in Hugging Face. PyTorch builds the
        state_dict keys from them (e.g. "self_attn.q_proj.weight"), so with a
        Llama-style config the real weights can be loaded without renaming.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        """
        Args:
            cfg (ModelConfig): Model configuration. This class reads
                norm_position and dropout; the factories read the rest.

        Raises:
            ValueError: If cfg.norm_position is not "pre" or "post".
        """
        super().__init__()

        # Fail early: without this check, a typo such as "Pre" would silently
        # build a post-norm model.
        if cfg.norm_position not in ("pre", "post"):
            raise ValueError(f"Unknown norm_position: {cfg.norm_position}")

        self.pre_norm = cfg.norm_position == "pre"

        # Two separate norms, each with its own learnable weights.
        #
        # NOTE: the names describe the pre-norm position. In post-norm,
        # input_layernorm runs AFTER attention and post_attention_layernorm
        # runs AFTER the MLP.
        self.input_layernorm = make_norm(cfg)
        self.self_attn = make_attention(cfg)
        self.post_attention_layernorm = make_norm(cfg)
        self.mlp = make_mlp(cfg)

        # Regularizes the OUTPUT of each sub-layer, before it is added to x.
        # It has no parameters (so one instance can be used twice) and it is
        # only active in training mode. It is not the same as the dropout on
        # the attention weights inside attention.py.
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, offset: int = 0, layer_cache: dict | None = None):
        """
        Run attention and then the MLP, each with its residual connection.

        Args:
            x (torch.Tensor): Hidden states of shape (B, T, C).

            offset (int): Absolute position of the first token in x. It is 0
                in training, and the number of cached tokens during
                generation. RoPE and ALiBi need it.

            layer_cache (dict | None): KV cache of THIS layer only, taken
                from KVCache.layer(i) in cache.py. None disables caching.
                Only attention uses it: the MLP has no memory of past tokens.

        Returns:
            torch.Tensor: Hidden states of shape (B, T, C).
        """
        if self.pre_norm:
            # 1. Normalize a COPY of x, attend, and add the result to the
            #    untouched x.
            x = x + self.dropout(
                self.self_attn(self.input_layernorm(x), offset, layer_cache)
            )

            # 2. Same pattern with the MLP, which already sees the context
            #    gathered by attention.
            x = x + self.dropout(self.mlp(self.post_attention_layernorm(x)))

        else:
            # Same two steps, but the sub-layers receive x as it is and the
            # norm is applied to the SUM, so x itself is rescaled every time.
            x = self.input_layernorm(
                x + self.dropout(self.self_attn(x, offset, layer_cache))
            )
            x = self.post_attention_layernorm(x + self.dropout(self.mlp(x)))

        # For the model class that stacks these layers:
        #   - With pre-norm the output is not normalized, so one final norm is
        #     needed after the last layer (model.norm in Llama).
        #   - With mlp_type="moe" the router loss is left in self.mlp.aux_loss
        #     and must be added to the training loss (see mlp.py).
        return x
