"""
Position encoding. The attention byt its own is invariant to the order,
"The dog bites a man" and "the man bites the dog" would be the same without PE.

ABSOLUTES (They sum in the entrance once, before the first layer):
    - learned: GPT2: Learned table (T,C), does not extrapolate more than max_position_embedding.
    - sinusoidal: Paper 2017: fixed sin and cos without parameters.

RECURSIVE (Inside the attention on every layer):
    - RoPE: RoFormer 2021 (Llama, Qwen, DeepSeek): Rotates q and k depending on position. q·k depends only on the
            distance (m - n).
    - alibi: Press et.al 2021 (BLOOM, MPT): Sum -slope · distance to scores.

NOTE:
    C => Channel -> hidden_size or d_model
    B => Batch Size -> batch_size
    T => Sequence length(tokens) -> seq_len
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn

from ..config import ModelConfig


# ABSOLUTES
class LearnedPositionalEmbedding(nn.Module):
    """
    Implements learnable absolute positional embeddings.

    Each token position is associated with a learnable embedding vector
    that provides positional information to the Transformer.

    Unlike sinusoidal positional embeddings, these representations are
    learned during training through backpropagation.

    Supports position offsets for autoregressive generation with KV caching.
    """

    def __init__(self, cfg: ModelConfig):
        """
        Args:
            cfg (ModelConfig): Model configuration containing:

                max_position_embeddings (int): Maximum number of
                    token positions supported by the model.

                hidden_size (int): Dimensionality of each positional
                    embedding vector (d_model).
        """
        super().__init__()

        # Initialize learnable positional embeddings from a normal distribution
        # with zaero mean and a standard deviation of 0.02 to control the initial
        # magnitude of the embeddings. Shape: (max_position_embeddings, hidden_size)
        self.weight = nn.Parameter(
            torch.randn(cfg.max_position_embeddings, cfg.hidden_size) * 0.02
        )

    def forward(self, T: int, offset: int = 0) -> torch.Tensor:
        """
        Args:
            T (int): Number of token positions to retrieve,
                typically the current input sequence length.

            offset (int): Absolute position of the first input token.
                When using KV caching, previously processed tokens
                are not passed through the model again, so new tokens
                must start from the corresponding position offset.
                Defaults to 0.

        Returns:
            torch.Tensor: Positional embeddings of shape
                (T, hidden_size).

        Note:
            The requested position range must satisfy:
            0 <= offset <= offset + T <= max_position_embeddings.
        """

        # Retrieve positional embeddings for the requested token range.
        # The upper slicing bound is exclusive. Output shape: (T, hidden_size)
        return self.weight[offset : offset + T]  # (T,C)


class SinusoidalPositionalEmbedding(nn.Module):
    """Implements fixed sinusoidal positional embeddings.

    Introduced in "Attention Is All You Need" (Vaswani et al., 2017).

    Encodes absolute token positions using sine and cosine functions
    with geometrically spaced frequencies.

    Mathematical formulation:

        PE(pos, 2i)     = sin(pos / 10000^(2i/C))
        PE(pos, 2i + 1) = cos(pos / 10000^(2i/C))

    Where:
        pos: Absolute position of the token in the sequence.
        i: Index of the sine-cosine frequency pair.
        C: Hidden size (embedding dimension / d_model).
        10000: Base controlling the range of frequencies.

    Unlike learned positional embeddings, sinusoidal embeddings
    are deterministic and contain no trainable parameters.
    """

    def __init__(self, cfg: ModelConfig):
        """
        Args:
            cfg (ModelConfig): Model configuration containing:
                hidden_size (int): Dimensionality of each embedding.
                max_position_embeddings (int): Maximum number of precomputed token positions.

        Note:
            This implementation assumes an even hidden size.
        """
        super().__init__()

        # C: Hidden size (embedding dimension)
        # T: Maximum supported sequence length
        C, T = cfg.hidden_size, cfg.max_position_embeddings

        # Generate absolute token positions: [0,1,..., T-1]
        # unsqueeze(1) introduces a second dimension, allowing broadcasting against
        # all frequency components.
        pos = torch.arange(T).unsqueeze(1)  # (T, 1)

        # Compute the inverse frequencies for each sine-cosine pair.
        #
        # Original expression:
        #     1 / 10000^(2i/C)
        #
        # Using the exponential-logarithmic identity:
        #     a^b = exp(b * ln(a))
        #
        # Mathematical derivation:
        #     1 / 10000^(2i/C)
        #   = 10000^(-2i/C)
        #   = exp((-2i/C) * ln(10000))
        #   = exp(2i * (-ln(10000)/C))
        #
        # torch.arange(0, C, 2) generates the even dimension
        # indices [0, 2, 4, ..., C - 2], corresponding to 2i.
        #
        # Each frequency is shared by one sine-cosine pair.
        # Higher dimension indices correspond to lower frequencies
        # and therefore longer wavelengths.
        #
        # Shape: (C/2,)
        div = torch.exp(
            torch.arange(0, C, 2) * (-math.log(10000.0) / C)
        )  # 1 / 10000^(2i/C)
        pe = torch.zeros(T, C)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        # Is not a parameter, so will not be modified, but can automatically move
        # to GPU when is moved there.
        self.register_buffer(
            "pe", pe, persistent=False
        )  # buffer: travels with .to(), does not train

    def forward(self, T: int, offset: int = 0) -> torch.Tensor:
        return self.pe[offset : offset + T]


def make_absolute_pos(cfg: ModelConfig) -> nn.Module | None:
    kind = cfg.position_embedding_type
    if kind == "learned":
        return LearnedPositionalEmbedding(cfg)
    if kind == "sinusoidal":
        return SinusoidalPositionalEmbedding(cfg)
    if kind in ("rope", "alibi", "none"):
        return None  # Relative: they are part of the attention
    raise ValueError(f"position_embedding_type is unknown: {kind}")


# RoPE
class RotaryEmbedding(nn.Module):
    """Implements Rotary Position Embeddings (RoPE).

    Uses the rotate-half convention employed in Llama-style models.

    Instead of adding positional information to token embeddings,
    RoPE encodes positions by rotating pairs of feature components
    in the query and key vectors.

    Each pair of dimensions (x[i], x[i + d/2]) is rotated by:

        angle(pos, i) = pos * freq_i

    Where:

        freq_i = theta^(-2i/d)

        pos: Absolute token position.
        i: Index of the rotation pair.
        d: Rotary dimension, typically the attention head dimension.
        theta: Base controlling the frequency distribution.

    Lower-indexed pairs rotate faster, while higher-indexed pairs
    rotate more slowly, encoding positional information at
    different scales.

    The dot product between rotated query and key vectors depends
    on their relative positional displacement.

    This module contains no trainable parameters.
    """

    def __init__(self, dim: int, max_len: int, theta: float = 10000.0):
        """
        Args:
            dim (int): Number of feature dimensions to rotate, typically equal to the attention head dimension.
                Must be a positive even integer.

            max_len (int): Maximum number of token positions
                for which rotation angles are precomputed.

            theta (float): Base used to distribute rotation
                frequencies geometrically across dimension pairs.
                Larger values produce lower frequencies in the
                higher-indexed pairs. Defaults to 10000.0.
        """
        super().__init__()

        # RoPE operates on pairs of feature dimensions.
        assert dim % 2 == 0, "RoPE requires an even dimension"

        # Compute the inverse frequencies for each rotation pair.
        #
        # Mathematical formulation:
        #
        #     freq_i = 1 / theta^(2i/d)
        #            = theta^(-2i/d)
        #
        # torch.arange(0, dim, 2) generates:
        #     [0, 2, 4, ..., dim - 2]
        #
        # Each pair receives a different angular frequency,
        # allowing positions to be represented at multiple scales.
        inv_freq = theta ** (-torch.arange(0, dim, 2).float() / dim)  # (d/2, )

        # Compute the rotation angle for every combination
        # of absolute token position and inverse frequency.
        #
        #     angle(pos, i) = pos * freq_i
        #
        # The outer product produces a matrix where each row
        # represents a token position and each column represents
        # the rotation angle of a particular dimension pair.
        #
        # Shape: (max_len, d/2)
        angles = torch.outer(torch.arange(max_len).float(), inv_freq)  # (T, d/2)

        # Duplicate the angles across the two feature halves.
        #
        # The rotate-half convention pairs dimension i with
        # dimension i + d/2, rather than adjacent dimensions.
        #
        #     [a, b, c, d] -> [a, b, c, d, a, b, c, d]
        #
        # Both components of each rotation pair must use
        # the same rotation angle.
        #
        # Shape: (max_len, d)
        angles = torch.cat([angles, angles], dim=-1)  # (T, d)

        # Precompute sine and cosine values to avoid repeated
        # trigonometric calculations during each forward pass.
        #
        # Registered buffers automatically follow device and
        # dtype conversions but are not trainable parameters.
        # persistent=False excludes them from the state_dict
        # because they can be reconstructed deterministically.
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        """Applies a 90-degree rotation to each feature pair.

        Splits the last dimension into two equally sized halves
        and transforms each pair as follows:

            (a, b) -> (-b, a)

        This corresponds to multiplication by the rotation matrix:

            R(pi/2) = [[0, -1],
                       [1,  0]]

        Args:
            x (torch.Tensor): Input tensor with an even last
                dimension.

        Returns:
            torch.Tensor: Rotated tensor with the same shape
                as the input.
        """

        # Split the feature dimension into two equal halves.
        #
        # Example:
        #     x  = [a, b, c, d]
        #     x1 = [a, b]
        #     x2 = [c, d]
        x1, x2 = x.chunk(2, dim=-1)

        # Negate the second half and swap both halves.
        #
        # Example:
        #     [a, b, c, d] -> [-c, -d, a, b]
        #
        # This implements a 90-degree rotation for the
        # pairs (a, c) and (b, d).
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Applies position-dependent rotations to the input.

        Args:
            x (torch.Tensor): Input query or key tensor of shape
                (B, H, T, d), where:

                    B: Batch size.
                    H: Number of attention heads.
                    T: Current sequence length.
                    d: Attention head dimension.

            offset (int): Absolute position of the first token.
                Used during autoregressive generation with
                KV caching to preserve the correct positions.
                Defaults to 0.

        Returns:
            torch.Tensor: Positionally rotated tensor with
                the same shape as the input.
        """

        # Extract the current sequence length.
        T = x.size(-2)

        # Retrieve the precomputed rotation coefficients for
        # the requested absolute token positions.
        #
        # Convert them to the input dtype for compatibility
        # with mixed-precision training and inference.
        #
        # Shape: (T, d)
        cos = self.cos[offset : offset + T].to(x.dtype)
        sin = self.sin[offset : offset + T].to(x.dtype)

        # Apply the two-dimensional rotation formula:
        #
        #     a' = a * cos(angle) - b * sin(angle)
        #     b' = a * sin(angle) + b * cos(angle)
        #
        # Equivalent vectorized formulation:
        #
        #     R(angle)x = x * cos(angle)
        #               + R(pi/2)x * sin(angle)
        #
        # Broadcasting applies the same positional rotation
        # coefficients across all batches and attention heads.
        #
        # Output shape: (B, H, T, d)
        return x * cos + self.rotate_half(x) * sin


# ALiBi (Attention with Linear Biases)
def alibi_slopes(n_head: int) -> torch.Tensor:
    """Computes geometrically spaced slopes for ALiBi attention heads.

    Each attention head receives a fixed positive slope that controls
    how strongly distant tokens are penalized in the attention scores.

    Mathematical formulation for a power-of-two number of heads:

        start = 2^(-8 / H)
        slope(h) = start^(h + 1)
                 = 2^(-8 * (h + 1) / H)

    Where:
        H: Number of attention heads.
        h: Zero-based attention head index.

    Larger slopes impose stronger penalties on distant tokens,
    encouraging attention to nearby tokens.

    Smaller slopes impose weaker penalties, allowing attention
    to capture longer-range dependencies.

    Args:
        n_head (int): Number of attention heads. Must be positive.

    Returns:
        torch.Tensor: Fixed attention slopes of shape (H,).
    """

    def pow2(n: int) -> list[float]:
        """Generates slopes for a power-of-two number of heads."""

        # Compute the common ratio of the geometric progression.
        #
        #     start = 2^(-8 / n)
        #
        # This ensures that the smallest slope is always:
        #
        #     start^n = (2^(-8/n))^n
        #             = 2^(-8)
        #             = 1/256
        #
        # Increasing the number of heads creates a finer
        # distribution of slopes within this range.
        start = 2 ** (-8 / n)

        # Generate the geometric progression:
        #
        #     [start, start^2, ..., start^n]
        #
        # For n = 8:
        #     [1/2, 1/4, 1/8, ..., 1/256]
        return [start ** (i + 1) for i in range(n)]

    # If the number of heads is a power of two,
    # use the standard geometric slope distribution.
    #
    # log2(H) is an integer when H is a power of two.
    if math.log2(n_head).is_integer():
        return torch.tensor(pow2(n_head))

    # Find the largest power of two smaller than n_head.
    #
    # Example:
    #     n_head = 12
    #     floor(log2(12)) = 3
    #     closest = 2^3 = 8
    closest = 2 ** math.floor(math.log2(n_head))

    # Preserve the slopes from the closest power of two,
    # then generate additional slopes using twice that number
    # of heads.
    #
    # Selecting every second element starting from index 0
    # provides intermediate slopes that do not duplicate
    # the existing ones.
    #
    # Finally, select only the number of additional slopes
    # required to reach n_head.
    return torch.tensor(pow2(closest) + pow2(2 * closest)[0::2][: n_head - closest])


def alibi_bias(n_head: int, T: int) -> torch.Tensor:
    """Computes the ALiBi positional bias for causal self-attention.

    ALiBi adds a head-specific linear distance penalty directly
    to the attention logits before the softmax operation.

    Mathematical formulation:

        bias(h, i, j) = -slope(h) * max(i - j, 0)

    Where:
        h: Attention head index.
        i: Query token position.
        j: Key token position.

    For causal attention, only positions satisfying j <= i
    are accessible. Future positions must be excluded using
    a separate causal attention mask.

    Args:
        n_head (int): Number of attention heads.

        T (int): Sequence length, representing both the number
            of query and key positions.

    Returns:
        torch.Tensor: Additive attention bias of shape (H, T, T).
            The bias is shared across all sequences in the batch.
    """

    # Generate absolute token positions:
    #     [0, 1, 2, ..., T - 1]
    #
    # Shape: (T,)
    pos = torch.arange(T)

    # Compute pairwise relative distances between query
    # and key positions using broadcasting.
    #
    #     pos[None, :] -> (1, T): key positions (j)
    #     pos[:, None] -> (T, 1): query positions (i)
    #
    #     distance[i, j] = j - i
    #
    # Clamp positive values to zero because future positions
    # are handled separately by the causal attention mask.
    #
    # Shape: (T, T)
    distance = (pos[None, :] - pos[:, None]).clamp(max=0)

    # Retrieve one fixed slope per attention head.
    #
    # Reshape slopes from (H,) to (H, 1, 1), allowing
    # broadcasting across all query and key positions.
    #
    # Mathematical formulation:
    #
    #     bias[h, i, j] = slope[h] * distance[i, j]
    #
    # Each head receives a different linear distance penalty.
    #
    # Broadcasting:
    #     slopes:   (H, 1, 1)
    #     distance: (   T, T)
    #     result:   (H, T, T)
    return alibi_slopes(n_head)[:, None, None] * distance
