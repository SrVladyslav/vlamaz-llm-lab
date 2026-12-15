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


class LabAttention(nn.Module):
    """
    Unified implementation of Multi-Head Attention (MHA),
    Multi-Query Attention (MQA), and Grouped-Query Attention (GQA).

    The three attention architectures share the same mathematical
    formulation but differ in how many independent Key and Value
    heads are generated relative to the number of Query heads.

    Mathematical formulation
    ------------------------
    Attention(Q, K, V) = softmax(Q @ K.T / sqrt(d_k) + bias + mask) @ V

    Where:
        Q:
            Query vectors. Represent what information each token
            is looking for in the sequence.

        K:
            Key vectors. Represent the information against which
            each Query is compared.

        V:
            Value vectors. Represent the actual information that
            will be aggregated using the attention probabilities.

        d_k:
            Dimensionality of each Key and Query head.

        bias:
            Optional additive attention bias, such as ALiBi.

        mask:
            Optional attention mask that prevents tokens from
            attending to forbidden positions, such as future tokens
            in an autoregressive language model.

    Attention architectures
    -----------------------

    1. Multi-Head Attention (MHA):
       Introduced in "Attention Is All You Need" (2017).

       Every Query head has its own independent Key and Value head.

       num_attention_heads == num_key_value_heads

       Example:
           Query heads: 8
           Key heads:   8
           Value heads: 8

       Each attention head can learn a different representation
       of the input sequence.

       This provides independent K/V representations per head,
       but requires the largest KV cache among these architectures
       when the other dimensions remain constant.

    2. Multi-Query Attention (MQA):
       Introduced by Shazeer (2019).

       All Query heads share a single Key and Value head.

       num_key_value_heads == 1

       Example:
           Query heads: 8
           Key heads:   1
           Value heads: 1

       This significantly reduces KV cache memory consumption
       and memory bandwidth requirements during inference.

       The Query heads remain independent, allowing them to
       attend differently even though they share K/V representations.

    3. Grouped-Query Attention (GQA):
       Introduced by Ainslie et al. (2023).

       Query heads are divided into groups. Each group shares
       one Key and Value head.

       1 < num_key_value_heads < num_attention_heads

       Example:
           Query heads: 8
           Key heads:   2
           Value heads: 2

           Group 0: Q0, Q1, Q2, Q3 -> K0, V0
           Group 1: Q4, Q5, Q6, Q7 -> K1, V1

       GQA represents a compromise between the independent
       representations of MHA and the memory efficiency of MQA.

    Positional information
    ----------------------
    Supports:

        - RoPE (Rotary Positional Embeddings).
        - ALiBi (Attention with Linear Biases).
        - No positional transformation inside this module.

    KV caching
    ----------
    During autoregressive inference, previously computed Keys
    and Values are cached to avoid projecting the same historical
    tokens repeatedly.

    Importantly, the cache stores the compact K/V representation
    BEFORE expanding the Key and Value heads to match the number
    of Query heads.

    This preserves the memory advantages of GQA and MQA.

    Tensor notation
    ---------------
        B:
            Batch size.

        T:
            Number of tokens processed in the current forward pass.

        Tk:
            Total number of available Key/Value tokens,
            including previously cached tokens.

        C:
            Model hidden size.

        H:
            Number of Query attention heads.

        Hkv:
            Number of Key/Value attention heads.

        D:
            Dimensionality of each attention head.

    Implementation notes
    --------------------
    The actual attention computation is delegated to attend(),
    allowing the same architecture to support different attention
    implementations, such as eager attention or PyTorch SDPA.

    This educational implementation explicitly repeats K/V heads.
    Optimized production kernels may perform grouped attention
    directly without materializing these repeated tensors.

    The causal masking logic must correctly handle situations
    where the Query sequence is shorter than the Key sequence,
    particularly during cached autoregressive decoding.
    """

    def __init__(self, cfg: ModelConfig, is_causal: bool = True):
        """
        Initialize the attention projections, head configuration,
        and positional embedding mechanism.

        Parameters
        ----------
        cfg : ModelConfig
            Model configuration containing the hidden dimension,
            number of attention heads, number of Key/Value heads,
            attention implementation, dropout probability,
            and positional embedding configuration.

        is_causal : bool, default=True
            Whether attention must respect autoregressive ordering.

            When True, a token may attend only to itself and
            preceding tokens.

            When False, tokens may attend bidirectionally to
            all available positions, as in encoder-style attention.
        """

        # Initialize the parent PyTorch module.
        #
        # This is required before registering parameters,
        # submodules, or buffers.
        #
        # Without this initialization, PyTorch cannot correctly
        # track the Linear layers and other module components.
        super().__init__()

        # Store the configuration for use during the forward pass.
        # The configuration controls the attention backend,
        # dropout probability, and architectural hyperparameters
        self.cfg, self.is_causal = cfg, is_causal

        # Extract the fundamental attention dimensions.
        #
        # n_head: Number of independent Query heads.
        # n_kv: Number of independent Key and Value heads.
        # hd: Dimensionality of each attention head.
        self.n_head, self.n_kv, self.hd = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )

        # Calculate how many Query heads share each Key/Value head.
        #
        # This assumes:
        #
        #     n_head % n_kv == 0
        #
        # Examples:
        #
        #     MHA: 8 Query heads / 8 KV heads = 1
        #     GQA: 8 Query heads / 2 KV heads = 4
        #     MQA: 8 Query heads / 1 KV head  = 8
        #
        # The result determines how many times each K/V head
        # must be repeated before standard attention computation.
        self.n_rep = self.n_head // self.n_kv

        # C represents the model's hidden dimension.
        # b controls whether the Linear projections contain
        # trainable additive bias vectors.
        #
        # A Linear layer computes:
        #
        #     y = x @ W.T + b
        #
        # [NOTE]: Many modern decoder-only Transformers disable attention
        # projection biases to simplify the architecture and
        # slightly reduce the parameter count.
        C, b = cfg.hidden_size, cfg.attention_bias

        # -----------------------------------------------------
        # QUERY PROJECTION
        # -----------------------------------------------------
        #
        # Transform each input token into its Query representation.
        # Input shape:
        #     (B, T, C)
        #
        # Output shape:
        #     (B, T, H * D)
        #
        # Each token produces H independent Query vectors.
        # Although some Query heads may share Key/Value heads,
        # every Query head retains its own learned projection.
        # Consequently, different Query heads can produce
        # different attention distributions over the same Keys.
        #
        # Weight matrix shape:
        #     (H * D, C)
        self.q_proj = nn.Linear(C, self.n_head * self.hd, bias=b)

        # -----------------------------------------------------
        # KEY PROJECTION
        # -----------------------------------------------------
        #
        # Transform each input token into its Key representation.
        #
        # Input shape:
        #     (B, T, C)
        #
        # Output shape:
        #     (B, T, Hkv * D)
        #
        # Unlike the Query projection, the Key projection uses
        # the number of Key/Value heads rather than Query heads.
        #
        # In MHA:
        #     Hkv == H
        #
        # In GQA and MQA:
        #     Hkv < H
        #
        # This reduces both the number of projection parameters
        # and the size of the persistent Key cache.
        #
        # Weight matrix shape:
        #     (Hkv * D, C)
        self.k_proj = nn.Linear(
            C, self.n_kv * self.hd, bias=b
        )  # Much smaller with GQA/MQA

        # -----------------------------------------------------
        # VALUE PROJECTION
        # -----------------------------------------------------
        #
        # Transform each input token into its Value representation.
        #
        # Input shape:
        #     (B, T, C)
        #
        # Output shape:
        #     (B, T, Hkv * D)
        #
        # Keys determine how relevant a token is to a Query.
        # Values contain the information that will actually
        # contribute to the resulting contextual representation.
        #
        # Keys and Values use separate trainable weight matrices
        # because matching information and retrieving information
        # are conceptually different operations.
        #
        # Weight matrix shape:
        #     (Hkv * D, C)
        self.v_proj = nn.Linear(C, self.n_kv * self.hd, bias=b)

        # -----------------------------------------------------
        # OUTPUT PROJECTION
        # -----------------------------------------------------
        #
        # After attention, the independent head outputs are
        # concatenated into a single token representation.
        #
        # Input shape:
        #     (B, T, H * D)
        #
        # Output shape:
        #     (B, T, C)
        #
        # The output projection has two responsibilities:
        #
        # 1. Mix information produced by different attention heads.
        #
        # 2. Restore the model's hidden dimension so that the
        #    attention output is compatible with residual
        #    connections and subsequent Transformer components.
        #
        # Even when H * D == C, this projection remains useful
        # because it learns how to combine information across heads.
        self.o_proj = nn.Linear(self.n_head * self.hd, C, bias=b)

        # Retrieve the configured positional embedding strategy.
        #
        # Standard dot-product attention does not inherently
        # encode token order.
        #
        # Without positional information or a position-dependent
        # mask, permuting the input tokens would simply permute
        # their corresponding attention outputs.
        #
        # RoPE and ALiBi introduce positional information through
        # different mathematical mechanisms.
        pe = cfg.position_embedding_type

        # -----------------------------------------------------
        # ROTARY POSITIONAL EMBEDDINGS (RoPE)
        # -----------------------------------------------------
        #
        # RoPE applies position-dependent rotations to pairs
        # of dimensions in Query and Key vectors.
        #
        # Conceptually:
        #
        #     q_m' = R(m) @ q_m
        #     k_n' = R(n) @ k_n
        #
        # Their dot product becomes:
        #
        #     q_m'.T @ k_n' = q_m.T @ R(n - m) @ k_n
        #
        # Therefore, the attention compatibility score can
        # depend on the relative distance between token positions.
        #
        # Parameters:
        #
        #     hd:
        #         Number of dimensions to rotate per head.
        #
        #     max_position_embeddings:
        #         Configured positional range.
        #
        #     rope_theta:
        #         Base used to calculate rotation frequencies.
        #
        # Standard paired-dimension RoPE requires an even
        # rotary dimension.
        #
        # RoPE is initialized only when explicitly selected.
        self.rotary = (
            RotaryEmbedding(self.hd, cfg.max_position_embeddings, cfg.rope_theta)
            if pe == "rope"
            else None
        )

        # -----------------------------------------------------
        # ATTENTION WITH LINEAR BIASES (ALiBi)
        # -----------------------------------------------------
        #
        # Unlike RoPE, ALiBi does not rotate or directly modify
        # the Query and Key vectors.
        #
        # Instead, it adds a head-specific position-dependent
        # bias to the attention logits before softmax.
        #
        # Conceptually, for causal attention:
        #
        #     score(i, j) =
        #         dot(q_i, k_j) / sqrt(D) - slope_h * (i - j)
        #
        # This introduces a preference for nearby tokens,
        # with different attention heads using different slopes.
        #
        # Expected bias shape:
        #     (H, max_positions, max_positions)
        #
        # register_buffer() registers the tensor as module state
        # without treating it as a trainable parameter.
        #
        # Consequently, PyTorch automatically handles its device
        # placement when calling operations such as model.to().
        #
        # persistent=False prevents the buffer from being stored
        # in the model's state_dict.
        #
        # This is appropriate because ALiBi biases can be
        # deterministically reconstructed from the configuration.
        #
        # [NOTE]:
        #     Materializing a complete ALiBi matrix requires
        #     quadratic memory in the configured sequence length.
        self.register_buffer(
            "alibi",
            (
                alibi_bias(self.n_head, cfg.max_position_embeddings)
                if pe == "alibi"
                else None
            ),
            persistent=False,
        )

    def forward(self, x, offset: int = 0, layer_cache: dict | None = None):
        """
        Compute contextualized token representations using attention.

        The forward pass performs the following operations:

            1. Project input tokens into Queries, Keys, and Values.
            2. Separate the projected vectors into attention heads.
            3. Apply positional information when required.
            4. Append new Keys and Values to the optional KV cache.
            5. Expand shared K/V heads for GQA or MQA.
            6. Compute scaled dot-product attention.
            7. Concatenate the resulting attention heads.
            8. Project the result back to the model's hidden size.

        Parameters
        ----------
        x : torch.Tensor
            Input hidden states with shape:

                (B, T, C)

            Each token is represented by a C-dimensional vector.

        offset : int, default=0
            Absolute position of the first token in the current
            forward pass.

            During full-sequence processing:

                offset = 0

            During autoregressive generation with an existing
            cache of 100 tokens:

                offset = 100

            This ensures that newly generated tokens receive
            the correct absolute positional information.

            The caller is responsible for keeping the offset
            consistent with the cache and sequence positions.

        layer_cache : dict | None, default=None
            Optional mutable cache associated with this specific
            Transformer layer.

            Expected entries:

                "k": Cached Key representations.
                "v": Cached Value representations.

            Cached tensor shapes:

                (B, Hkv, previous_tokens, D)

            The cache must not be shared between different
            attention layers because each layer computes its
            own learned Key and Value representations.

            If None, cache_append() is expected to return
            the current tensor without retaining historical state.

        Returns
        -------
        torch.Tensor
            Contextualized hidden states with shape:

                (B, T, C)

            The output contains representations only for the
            tokens processed in the current forward pass,
            not necessarily the entire cached sequence.
        """

        # Extract the input dimensions.
        #
        # B: Number of independent sequences in the batch.
        # T: Number of tokens currently being processed.
        #
        # The hidden dimension is ignored here because it was
        # already defined when initializing the projection layers.
        #
        # Input:
        #     x.shape = (B, T, C)
        B, T, _ = x.shape

        # -----------------------------------------------------
        # COMPUTE QUERY VECTORS
        # -----------------------------------------------------
        #
        # Step 1: Apply the learned Query projection.
        #
        #     (B, T, C)
        #         ->
        #     (B, T, H * D)
        #
        # Step 2: Separate the concatenated head dimensions.
        #
        #     (B, T, H * D)
        #         ->
        #     (B, T, H, D)
        #
        # Step 3: Move the head dimension before the sequence
        # dimension.
        #
        #     (B, T, H, D)
        #         ->
        #     (B, H, T, D)
        #
        # This layout allows the attention operation to process
        # each batch element and attention head independently
        # using batched matrix multiplication.
        #
        # view() reorganizes compatible tensor dimensions without
        # copying the underlying data.
        #
        # transpose() changes the dimension ordering and typically
        # returns a view rather than copying the tensor.
        q = self.q_proj(x).view(B, T, self.n_head, self.hd).transpose(1, 2)

        # -----------------------------------------------------
        # COMPUTE KEY VECTORS
        # -----------------------------------------------------
        #
        # Apply the same structural transformation as Queries,
        # but use Hkv heads instead of H Query heads.
        #
        # Shape transformation:
        #
        #     (B, T, C)
        #         ->
        #     (B, T, Hkv * D)
        #         ->
        #     (B, T, Hkv, D)
        #         ->
        #     (B, Hkv, T, D)
        #
        # In GQA and MQA, this tensor is smaller than the
        # Query tensor because several Query heads share Keys.
        k = self.k_proj(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)

        # -----------------------------------------------------
        # COMPUTE VALUE VECTORS
        # -----------------------------------------------------
        #
        # Shape transformation:
        #
        #     (B, T, C)
        #         ->
        #     (B, T, Hkv * D)
        #         ->
        #     (B, T, Hkv, D)
        #         ->
        #     (B, Hkv, T, D)
        #
        # Values must remain aligned with their corresponding
        # Keys because attention probabilities are calculated
        # from Keys and subsequently applied to Values.
        v = self.v_proj(x).view(B, T, self.n_kv, self.hd).transpose(1, 2)

        # -----------------------------------------------------
        # APPLY ROTARY POSITIONAL EMBEDDINGS
        # -----------------------------------------------------
        #
        # RoPE modifies Queries and Keys before calculating
        # their dot products.
        #
        # This introduces relative positional information into
        # the attention scores without adding a separate
        # positional vector to the hidden states.
        #
        # Values are not rotated in standard RoPE attention.
        #
        # The reason is that positional information is introduced
        # into the matching operation Q @ K.T, while Values
        # remain the representations being retrieved.
        #
        # This is an architectural design choice rather than
        # a mathematical impossibility of rotating Values.
        #
        # The offset ensures that newly processed tokens are
        # rotated using their actual sequence positions.
        #
        # Keys are rotated BEFORE being stored in the cache
        # so historical Keys do not need to be rotated again
        # during subsequent decoding steps.
        if self.rotary is not None:  # RoPE uses in q and k, never on v
            q = self.rotary(q, offset)
            k = self.rotary(k, offset)

        # -----------------------------------------------------
        # UPDATE THE KEY/VALUE CACHE
        # -----------------------------------------------------
        #
        # During autoregressive generation, processing the
        # entire historical sequence at every decoding step
        # would repeatedly compute identical historical K/V
        # projections.
        #
        # The KV cache avoids this redundant computation.
        #
        # Before appending:
        #
        #     k.shape = (B, Hkv, T, D)
        #
        # Historical cache:
        #
        #     cached_k.shape = (B, Hkv, T_previous, D)
        #
        # After appending along dim=2, the sequence dimension:
        #
        #     k.shape = (B, Hkv, T_previous + T, D)
        #
        # Define:
        #
        #     Tk = T_previous + T
        #
        # Therefore:
        #
        #     k.shape = (B, Hkv, Tk, D)
        #     v.shape = (B, Hkv, Tk, D)
        #
        # Queries are not cached because historical Queries
        # are not needed to compute the attention outputs
        # of newly generated tokens.
        #
        # IMPORTANT:
        #
        # Cache the compact Hkv representation BEFORE repeating
        # the shared heads.
        #
        # Otherwise, GQA and MQA would lose their main
        # persistent KV cache memory advantage.
        #
        # KV caching avoids historical K/V projection work,
        # but the current Queries must still attend to the
        # available historical Keys and Values.
        k = cache_append(layer_cache, "k", k, dim=2)
        v = cache_append(layer_cache, "v", v, dim=2)

        # -----------------------------------------------------
        # EXPAND SHARED KEY/VALUE HEADS
        # -----------------------------------------------------
        #
        # Standard multi-head attention implementations expect
        # Queries, Keys, and Values to have compatible head
        # dimensions.
        #
        # Before expansion:
        #
        #     Q: (B, H,   T,  D)
        #     K: (B, Hkv, Tk, D)
        #     V: (B, Hkv, Tk, D)
        #
        # When H != Hkv, each shared Key/Value head must be
        # associated with the corresponding group of Queries.
        #
        # Example with GQA:
        #
        #     H   = 8
        #     Hkv = 2
        #     n_rep = 4
        #
        # Before repeat_interleave():
        #
        #     [K0, K1]
        #
        # After repeat_interleave(4):
        #
        #     [K0, K0, K0, K0, K1, K1, K1, K1]
        #
        # This preserves the correct contiguous grouping
        # between Query heads and Key/Value heads.
        #
        # After expansion:
        #
        #     Q: (B, H, T,  D)
        #     K: (B, H, Tk, D)
        #     V: (B, H, Tk, D)
        #
        # In MHA, n_rep == 1, so no expansion is necessary.
        #
        # IMPLEMENTATION LIMITATION:
        #
        # repeat_interleave() materializes repeated elements.
        # Although the persistent cache remains compact, this
        # introduces temporary memory and bandwidth overhead.
        #
        # Optimized GQA-aware attention kernels can avoid
        # explicitly materializing these repeated heads.
        if self.n_rep > 1:  # GQA/MQA: Each K/V give to n_rep the heads of Q
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # Determine the total number of available Key tokens.
        #
        # Without caching:
        #     Tk == T
        #
        # During cached autoregressive decoding:
        #     Tk >= T
        #
        # For example, when generating one token after a
        # sequence of 100 tokens:
        #
        #     T  = 1
        #     Tk = 101
        #
        # The new Query can attend to all 101 available
        # positions, subject to the attention mask.
        Tk = k.size(2)

        # -----------------------------------------------------
        # SELECT THE RELEVANT ALIBI BIAS
        # -----------------------------------------------------
        #
        # The precomputed ALiBi tensor contains biases for
        # every configured Query and Key position.
        #
        # Select only the rows corresponding to the current
        # Query positions and the columns corresponding to
        # the available Key positions.
        #
        # Full tensor:
        #     (H, max_positions, max_positions)
        #
        # Selected tensor:
        #     (H, T, Tk)
        #
        # Query positions:
        #     [offset, offset + T)
        #
        # Key positions:
        #     [0, Tk)
        #
        # The result is expected to broadcast across the
        # batch dimension of the attention logits.
        #
        # This indexing assumes that the cache starts at
        # absolute position zero and grows contiguously.
        #
        # A sliding-window cache would require additional
        # tracking of the absolute Key positions.
        #
        # If ALiBi is disabled, no additive bias is supplied.
        bias = (
            self.alibi[:, offset : offset + T, :Tk] if self.alibi is not None else None
        )

        # -----------------------------------------------------
        # COMPUTE SCALED DOT-PRODUCT ATTENTION
        # -----------------------------------------------------
        #
        # The attend() helper abstracts the underlying
        # implementation of the attention operation.
        #
        # Inputs:
        #
        #     Q: (B, H, T,  D)
        #     K: (B, H, Tk, D)
        #     V: (B, H, Tk, D)
        #
        # Mathematical operations:
        #
        # 1. Compute Query-Key compatibility scores:
        #
        #     scores = Q @ K.transpose(-2, -1)
        #
        #     scores.shape = (B, H, T, Tk)
        #
        # 2. Scale the scores:
        #
        #     scores = scores / sqrt(D)
        #
        #    Without scaling, the variance of the dot product
        #    tends to increase with the head dimensionality.
        #
        #    Large logits can saturate softmax and produce
        #    very small gradients.
        #
        # 3. Add optional positional bias.
        #
        # 4. Apply the causal attention mask when enabled.
        #
        #    The mask prevents future tokens from contributing
        #    to the representation of an earlier token.
        #
        # 5. Normalize scores using softmax:
        #
        #     probabilities = softmax(scores, dim=-1)
        #
        #    Each Query obtains a probability distribution
        #    over the available Key positions.
        #
        # 6. Apply attention dropout during training.
        #
        # 7. Compute the weighted sum of Value vectors:
        #
        #     Y = probabilities @ V
        #
        #     Y.shape = (B, H, T, D)
        #
        # The configured implementation may use explicit
        # matrix operations or an optimized SDPA backend.
        #
        # Dropout is disabled during inference because
        # inference should not randomly discard attention
        # connections.
        #
        # Passing zero explicitly is particularly important
        # for PyTorch SDPA, which applies dropout according
        # to dropout_p rather than the parent module's mode.
        #
        # CAUSAL MASK REQUIREMENT:
        #
        # During cached decoding, the Query and Key sequences
        # can have different lengths.
        #
        # attend() must correctly align the causal mask with
        # the actual Query positions. A naive triangular mask
        # based only on the local Query indices may be incorrect.
        y = attend(
            q,
            k,
            v,
            self.cfg.attn_implementation,
            bias,
            self.cfg.dropout if self.training else 0.0,
            self.is_causal,
        )

        # -----------------------------------------------------
        # CONCATENATE ATTENTION HEADS
        # -----------------------------------------------------
        #
        # Attention output:
        #
        #     (B, H, T, D)
        #
        # Move the token dimension before the head dimension:
        #
        #     (B, T, H, D)
        #
        # Flatten the head and head-dimension axes:
        #
        #     (B, T, H * D)
        #
        # reshape() is used instead of view() because
        # transpose() can produce a non-contiguous tensor.
        #
        # Unlike view(), reshape() can create a contiguous
        # copy when necessary.
        #
        # Finally, apply the output projection:
        #
        #     (B, T, H * D) -> (B, T, C)
        #
        # The resulting representation has the original model
        # hidden dimension and is therefore compatible with
        # the Transformer's residual connection.
        return self.o_proj(y.transpose(1, 2).reshape(B, T, -1))

    def kv_cache_dims_per_token(self) -> int:
        """
        Calculate the number of cached scalar values required
        per token, per batch element, and per attention layer.

        Each token stores:

            Key vectors:
                Hkv * D

            Value vectors:
                Hkv * D

        Total:

            cache_elements = 2 * Hkv * D

        The factor of two accounts for storing both Keys
        and Values.

        This method returns the number of scalar elements,
        NOT the number of bytes.

        To estimate the total logical KV cache size:

            cache_bytes = (
                batch_size
                * sequence_length
                * num_layers
                * cache_elements
                * bytes_per_element
            )

        Typical element sizes:

            FP32:     4 bytes
            FP16:     2 bytes
            BF16:     2 bytes
            INT8:     1 byte

        Example
        -------
        Assume:

            Query heads = 32
            Head dimension = 128

        MHA with 32 KV heads:

            2 * 32 * 128 = 8192 elements/token/layer

        GQA with 8 KV heads:

            2 * 8 * 128 = 2048 elements/token/layer

        MQA with 1 KV head:

            2 * 1 * 128 = 256 elements/token/layer

        Compared with MHA:

            GQA reduces the persistent cache size by 4x.
            MQA reduces the persistent cache size by 32x.

        These calculations exclude allocator overhead,
        temporary attention tensors, cache metadata,
        quantization scales, and unused preallocated capacity.

        Returns
        -------
        int
            Number of persistent cached scalar elements
            required for one token in this attention layer.
        """
        return 2 * self.n_kv * self.hd


class LabMLAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, is_causal: bool = True):
        super().__init__()
        self.cfg, self.is_causal = cfg, is_causal
        C, H, hd = cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim
        self.H, self.hd = H, hd
        self.r = cfg.kv_lora_rank or C // 4
        rope = cfg.position_embedding_type == "rope"
        self.d_r = (cfg.qk_rope_head_dim or hd // 2) if rope else 0
        b = cfg.attention_bias
        self.q_proj = nn.Linear(C, H * (hd + self.d_r), bias=b)
        self.kv_a_proj_with_mqa = nn.Linear(C, self.r + self.d_r, bias=b)
        self.kv_a_layernorm = RMSNorm(self.r)
        self.kv_b_proj = nn.Linear(self.r, H * (hd + hd), bias=False)  # k_nope y v
        self.o_proj = nn.Linear(H * hd, C, bias=b)
        self.rotary = (
            RotaryEmbedding(self.d_r, cfg.max_position_embeddings, cfg.rope_theta)
            if self.d_r
            else None
        )
        self.register_buffer(
            "alibi",
            (
                alibi_bias(H, cfg.max_position_embeddings)
                if cfg.position_embedding_type == "alibi"
                else None
            ),
            persistent=False,
        )

    def forward(self, x, offset: int = 0, layer_cache: dict | None = None):
        B, T, _ = x.shape
        H, hd, r, d_r = self.H, self.hd, self.r, self.d_r
        q = (
            self.q_proj(x).view(B, T, H, hd + d_r).transpose(1, 2)
        )  # (B, H, T, hd + d_r)
        c_kv, k_rope = self.kv_a_proj_with_mqa(x).split([r, d_r], dim=-1)
        c_kv = cache_append(
            layer_cache, "c_kv", self.kv_a_layernorm(c_kv), dim=1
        )  # (B, Tk, r)
        Tk = c_kv.size(1)
        kv = self.kv_b_proj(c_kv).view(B, Tk, H, 2 * hd).transpose(1, 2)
        k, v = kv.split([hd, hd], dim=-1)  # (B, H, Tk, hd)
        if d_r:
            q_nope, q_rope = q.split([hd, d_r], dim=-1)
            q = torch.cat([q_nope, self.rotary(q_rope, offset)], dim=-1)
            k_rope = self.rotary(k_rope.view(B, 1, T, d_r), offset)  # One shared head
            k_rope = cache_append(layer_cache, "k_rope", k_rope, dim=2)
            k = torch.cat([k, k_rope.expand(B, H, Tk, d_r)], dim=-1)
        bias = (
            self.alibi[:, offset : offset + T, :Tk] if self.alibi is not None else None
        )
        y = attend(
            q,
            k,
            v,
            self.cfg.attn_implementation,
            bias,
            self.cfg.dropout if self.training else 0.0,
            self.is_causal,
        )
        return self.o_proj(y.transpose(1, 2).reshape(B, T, H * hd))

    def kv_cache_dims_per_token(self) -> int:
        return self.r + self.d_r


# Same pattern as in Hugging Face
ATTENTION_CLASSES = {"mha": LabAttention, "mla": LabMLAttention}


def make_attention(cfg: ModelConfig, is_causal: bool = True) -> nn.Module:
    if cfg.attn_type not in ATTENTION_CLASSES:
        raise ValueError(
            f"Unknown attn_type: {cfg.attn_type}. Options: {list(ATTENTION_CLASSES)}"
        )

    return ATTENTION_CLASSES[cfg.attn_type](cfg, is_causal)
