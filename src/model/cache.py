"""Implements a Key-Value (KV) cache for autoregressive generation.

Stores the Key and Value tensors (or compressed latent representations
in Multi-head Latent Attention, MLA) of previously processed tokens.

Without caching, generating a new token requires recomputing the
representations and attention scores of the entire preceding sequence,
resulting in O(T^2) attention complexity per generation step.

With caching, only the Query, Key, and Value tensors of the newly
generated token need to be computed. The new Query attends to both
the previously cached and newly computed Keys and Values, reducing
attention complexity to O(T) per generation step.

This is a simplified implementation of the DynamicCache mechanism
used in Hugging Face Transformers.
"""

from __future__ import annotations

import torch


class KVCache:
    """Manages cached tensors across Transformer layers.

    Each layer maintains an independent dictionary of cached tensors,
    allowing different attention architectures to store different
    representations, such as:

        - Standard MHA: Key and Value tensors.
        - GQA / MQA: Shared Key and Value tensors.
        - MLA: Compressed latent representations and positional keys.

    The cache grows dynamically as new tokens are processed.
    """

    def __init__(self):
        # Maps each Transformer layer index to a dictionary
        # containing its cached tensors.
        #
        # Example:
        # {
        #     0: {"k": key_tensor, "v": value_tensor},
        #     1: {"k": key_tensor, "v": value_tensor},
        # }
        self.layers: dict[int, dict[str, torch.Tensor]] = {}  # Layer index -> tensors

        # Number of tokens already processed by the model.
        # Also represents the absolute position offset for
        # the next input sequence during autoregressive generation.
        self.seq_len = 0

    def layer(self, idx: int) -> dict[str, torch.Tensor]:
        """Retrieves or initializes the cache for a specific layer.

        Uses lazy initialization: if the requested layer does not
        have a cache yet, an empty dictionary is created and stored.

        Args:
            idx (int): Zero-based index of the Transformer layer.

        Returns:
            dict[str, torch.Tensor]: Reference to the dictionary
                containing the cached tensors for the requested layer.
        """

        # Unlike dict.get(), setdefault() stores the default
        # dictionary if the requested key does not exist.
        return self.layers.setdefault(idx, {})

    def num_bytes(self) -> int:
        """Calculates the total logical size of cached tensors in bytes.

        The size of each tensor is calculated as:

            tensor_bytes = number_of_elements * bytes_per_element

        Common floating-point data types:

            FP32: 4 bytes per element.
            FP16: 2 bytes per element.
            BF16: 2 bytes per element.
            FP8:  1 byte per element.

        Returns:
            int: Total logical size of all cached tensors in bytes.

        Note:
            This calculation excludes Python object overhead,
            memory allocator overhead, and temporary allocations.
            Shared tensor storage may also be counted multiple times.
        """

        # Iterate over every cached tensor in every Transformer layer.
        #
        # numel(): Total number of scalar elements in the tensor.
        # element_size(): Number of bytes occupied by each element.
        return sum(
            t.numel() * t.element_size()
            for d in self.layers.values()
            for t in d.values()
        )


def cache_append(
    layer_cache: dict | None, name: str, t: torch.Tensor, dim: int
) -> torch.Tensor:
    """Appends newly computed tensors to an existing layer cache.

    Concatenates previously cached representations with newly computed
    representations along the specified dimension, typically the
    sequence dimension.

    This allows the current Query to attend to both previous and
    newly processed tokens without recomputing their representations.

    Args:
        layer_cache (dict | None): Dictionary containing the cached
            tensors for a specific Transformer layer.
            If None, caching is disabled.

        name (str): Identifier of the tensor being cached,
            such as "k", "v", or "latent".

        t (torch.Tensor): Newly computed tensor to append.

        dim (int): Dimension along which tensors are concatenated.
            For standard attention tensors of shape (B, H, T, d),
            the sequence dimension is typically dim=-2.

    Returns:
        torch.Tensor: Complete tensor containing both previously
            cached and newly computed representations.

            If caching is disabled, returns the input tensor unchanged.
    """

    # Return the original tensor when caching is disabled.
    if layer_cache is None:
        return t

    # If previous representations exist, concatenate them
    # with the newly computed representations.
    #
    # Example for standard attention with dim=-2:
    #
    # Cached tensor: (B, H, T_past, d)
    # New tensor:    (B, H, T_new,  d)
    # Result:        (B, H, T_past + T_new, d)
    #
    # All dimensions except the concatenation dimension must match.
    if name in layer_cache:
        t = torch.cat([layer_cache[name], t], dim=dim)

    # Store the complete tensor for subsequent generation steps
    layer_cache[name] = t

    # Return all the available representations for attention
    return t
