"""
Implements multiple Transformer attention mechanisms:

    MHA: Multi-Head Attention.
    MQA: Multi-Query Attention.
    GQA: Grouped-Query Attention.
    MLA: Multi-head Latent Attention.

Supports both manual (eager) and PyTorch SDPA implementations,
along with KV caching for autoregressive generation.

General attention formulation:

    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d) + bias + mask) @ V

Where:
    Q: Query representations.
    K: Key representations.
    V: Value representations.
    d: Query and Key head dimension.
    bias: Optional additive positional bias, such as ALiBi.
    mask: Optional attention mask that prevents access to
        disallowed token positions.

Attention architectures:
    MHA (Vaswani et al., 2017):
        Each Query head has its own Key and Value heads.
        num_key_value_heads = num_attention_heads.

    MQA (Shazeer, 2019):
        All Query heads share a single Key and Value head.
        num_key_value_heads = 1.

    GQA (Ainslie et al., 2023):
        Groups of Query heads share Key and Value heads.
        Used in architectures such as Llama 3 and Mistral.

    MLA (DeepSeek-V2, 2024):
        Keys and Values are reconstructed from a compressed
        latent representation. The cache stores this latent
        representation and, when applicable, a separate
        positional Key.

MQA, GQA, and MLA primarily reduce KV cache memory requirements
and memory bandwidth during autoregressive inference while
attempting to preserve model quality.

The method kv_cache_dims_per_token() measures the number of
cached scalar elements per token, per batch element, per layer.

Attention implementations:
    eager:
        Explicitly computes the attention equation.
        Materializes the full attention score matrix of shape
        (B, H, Tq, Tk). Useful as a reference implementation
        for debugging and numerical correctness tests.

    sdpa:
        Uses torch.nn.functional.scaled_dot_product_attention.
        PyTorch automatically selects a compatible backend,
        potentially including FlashAttention-2, memory-efficient
        attention, or the mathematical implementation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .cache import cache_append
from .norm import RMSNorm
from .positional import RotaryEmbedding, alibi_bias


def attend(
    q, k, v, impl: str, bias=None, dropout_p: float = 0.0, is_causal: bool = True
) -> torch.Tensor:
    """Computes scaled dot-product attention.

    Mathematical formulation:

        scores = Q @ K^T / sqrt(d_qk)
        scores = scores + bias + mask
        weights = softmax(scores)
        output = weights @ V

    Supports rectangular attention matrices during autoregressive
    generation with KV caching, where the Query sequence may be
    shorter than the Key and Value sequences.

    Args:
        q (torch.Tensor): Query tensor of shape
            (B, H, Tq, d_qk).

        k (torch.Tensor): Key tensor of shape
            (B, H, Tk, d_qk).

        v (torch.Tensor): Value tensor of shape
            (B, H, Tk, d_v).

        impl (str): Attention implementation to use.
            Supported values are "eager" and "sdpa".

        bias (torch.Tensor | None): Optional additive attention
            bias of shape (H, Tq, Tk), broadcast across the batch.

        dropout_p (float): Dropout probability applied to the
            attention weights. Defaults to 0.0.

        is_causal (bool): Whether to prevent Queries from
            attending to future Keys. Defaults to True.

    Returns:
        torch.Tensor: Attention output of shape
            (B, H, Tq, d_v).

    Raises:
        ValueError: If the requested attention implementation
            is not supported.

    Note:
        When using KV caching, the Queries are assumed to
        correspond to the final Tq positions of the Key sequence.

        Therefore, the absolute position of Query i is:

            query_position = Tk - Tq + i

        A Query can only attend to Keys satisfying:

            j <= Tk - Tq + i
    """

    # Extract the Query and Key sequence lengths.
    #
    # Without KV caching: Tq == Tk.
    # With KV caching:    Tq <= Tk.
    Tq, Tk = q.size(-2), k.size(-2)
    mask = None

    if is_causal:
        # Construct a boolean causal attention mask.
        #
        # True:  the Query is allowed to attend to the Key.
        # False: the Key must be excluded from attention.
        #
        # The diagonal offset aligns the Query positions with
        # the end of the cached Key sequence.
        #
        # Example with Tq = 2 and Tk = 5:
        #
        #     [[True, True, True, True, False],
        #      [True, True, True, True, True ]]
        #
        # Shape: (Tq, Tk)
        mask = torch.ones(Tq, Tk, dtype=torch.bool, device=q.device).tril(
            diagonal=Tk - Tq
        )

    if impl == "eager":
        # Compute the similarity between every Query and Key.
        # Tensor multiplication:
        #
        #     Q:   (B, H, Tq, d_qk)
        #     K^T: (B, H, d_qk, Tk)
        #
        # Result:  (B, H, Tq, Tk)
        # Scale the dot products by:
        #
        #     d_qk^(-0.5) = 1 / sqrt(d_qk)
        #
        # Assuming independent, zero-mean, unit-variance
        # components, the variance of the dot product grows
        # proportionally to d_qk.
        #
        # Scaling controls the magnitude of the attention logits
        # and reduces the risk of softmax saturation.
        scores = (q @ k.transpose(-2, -1)) * q.size(-1) ** -0.5  # (B, H, Tq, Tk)

        # Add optional positional biases, such as ALiBi,
        # directly to the scaled attention logits.
        if bias is not None:
            scores = scores + bias

        # Replace disallowed attention logits with negative infinity before applying softmax.
        # Since exp(-inf) = 0, masked positions receive zero attention probability.
        if mask is not None:
            scores = scores.masked_fill(
                ~mask, float("-inf")
            )  # The future does not exist

        # Compute softmax across the Key sequence dimension.
        # Perform the calculation in FP32 for improved
        # numerical stability, then restore the Query dtype.
        # Before dropout, attention probabilities sum to 1
        # along the last dimension.
        #
        # Shape: (B, H, Tq, Tk)
        weights = F.softmax(scores.float(), dim=-1).to(q.dtype)  # Softmax in fp32

        # Apply dropout to attention probabilities and compute
        # the weighted sum of Value vectors.
        #
        #     weights: (B, H, Tq, Tk)
        #     V:       (B, H, Tk, d_v)
        #
        # Output:      (B, H, Tq, d_v)
        return F.dropout(weights, p=dropout_p) @ v

    if impl == "sdpa":
        # Use the implicit masking path when no additive bias or custom rectangular causal mask is required.
        #
        # This allows PyTorch to select an optimized attention backend, potentially including FlashAttention.
        if bias is None and (not is_causal or Tq == Tk):
            # Fast option: FlashAttention with implicit causality
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=is_causal and Tq > 1, dropout_p=dropout_p
            )

        # Construct an additive floating-point attention mask
        # when positional biases or rectangular causal masking are required.
        #
        # Valid positions contain their positional bias or zero.
        # Invalid positions contain negative infinity.
        attn_mask = (
            bias.to(q.dtype)
            if bias is not None
            else torch.zeros(Tq, Tk, dtype=q.dtype, device=q.device)
        )

        # Combine the positional bias with the causal mask.
        if mask is not None:
            attn_mask = attn_mask.masked_fill(~mask, float("-inf"))

        # Delegate attention computation to PyTorch SDPA.
        # Causality is already represented by attn_mask, si implicit causal masking is not required.
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=dropout_p
        )

    raise ValueError(f"Unknown attention implementation: {impl} ")


class LabAttention(nn.Module): ...


class LabMLAttention(nn.Module): ...


# Same pattern as in Hugging Face
ATTENTION_CLASSES = {"mha": LabAttention, "mla": LabMLAttention}


def make_attention(cfg: ModelConfig, is_causal: bool = True) -> nn.Module:
    if cfg.attn_type not in ATTENTION_CLASSES:
        raise ValueError(
            f"Unknown attn_type: {cfg.attn_type}. Options: {list(ATTENTION_CLASSES)}"
        )

    return ATTENTION_CLASSES[cfg.attn_type](cfg, is_causal)
