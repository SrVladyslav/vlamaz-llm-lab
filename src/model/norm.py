"""
Normalization: LayerNorm (2016) and RMSNorm (2019: Llama, Qwen, DeepSeek).

LayerNorm:  y = (x - mean) / sqrt(var + eps) * weight + bias
RMSNorm:    y = x / sqrt(mean(x^2) + eps) * weight

RMSNorm removes the centering and the bias: cheaper and equally efficient. What stabilizes
the training is to control the scale of the activations, not their mean.
"""

from __future__ import annotations


import torch
import torch.nn as nn

from ..config import ModelConfig


class LayerNorm(nn.Module):
    """Written by hand in order to understand how it works under the hood.
    We will test it against the industrial nn.LayerNorm.

    Normalizes the input to have approximately zero mean and unit variance,
    followed by a learnable affine transformation.
    """

    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = True):
        """
        Args:
            dim (int): Size of the last dimension to normalize.
                Typically, the embedding dimension (d_model) in a Transformer architecture

            eps (float): Small constant added to the variance to ensure numerical
                stability and prevent division by zero. Defaults to 1e-5.

            bias (bool): Wheter to include a learnable additive bias parameter. Defaults to True.
        """
        super().__init__()
        self.eps = eps

        # Learnable scaling parameter (gamma)
        self.weight = nn.Parameter(torch.ones(dim))
        # Optional learnable shifting parameter (beta)
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length, dim).

        Returns:
            torch.Tensor: Normalized tensor with the same shape as the input.
        """
        # Compute the mean across the last dimension
        mean = x.mean(dim=-1, keepdim=True)

        # Compute the population variance across the last dimension
        variance = x.var(dim=-1, keepdim=True, unbiased=False)

        # Normalize the input and apply learnable scaling. It normalizes each token's
        # embedding independently
        y = (x - mean) / torch.sqrt(variance + self.eps) * self.weight

        # Apply the bias if needed
        return y + self.bias if self.bias is not None else y


class RMSNorm(nn.Module):
    """Same as the LlamaRMSNorm from Huggingface.

    Appllies Root Mean Square Layer Normalization.

    Normalizes the input across its last dimension using the root mean square
    of its components, followed by a learnable scalling transformation.

    Unlike LayerNorm, RMSNorm does not subtract the mean or include a learnable additive bias.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        """
        Args:
            dim (int): Size of the last dimension to normalize.
                Typically, the embedding dimension (d_model) in a Transformer architecture.

            eps (float): Small constant added to the mean square to ensure numerical
                stability and prevent division by zero. Defaults to 1e-6.
        """
        super().__init__()
        self.eps = eps

        # Learnable scaling parameter (gamma), initialized to ones.
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length, dim).

        Returns:
            x (torch.Tensor): RMS-normalized and scaled tensor with the same shape as the input.
        """

        # Convert to FP32 for improved numerical stability when computing squares and their mean.
        xf = x.float()

        # Normalize using the reciprocal root mean square.
        # keepdim=True preserves the reduced dimension with size 1, enabling
        # broadcasting against the input.
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)

        # Restore the original input dtype and apply learnable scaling
        return self.weight * xf.to(x.dtype)


def make_norm(cfg: ModelConfig, dim: int | None = None) -> nn.Module:
    """
    Factory: the config selects the norm approximationwhile the code does not care about it.
    """
    dim = dim or cfg.hidden_size
    if cfg.norm_type == "layernorm":
        return LayerNorm(
            dim=dim, eps=cfg.norm_eps
        )  # With bias, as in nn.LayerNorm and GPT-2
    if cfg.norm_type == "rmsnorm":
        return RMSNorm(dim=dim, eps=cfg.norm_eps)

    raise ValueError(f"Unknown norm_type: {cfg.norm_type}")
