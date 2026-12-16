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
    """
    Multi-Head Latent Attention (MLA), introduced in DeepSeek-V2.

    MLA is an attention architecture designed to reduce the memory
    consumption of the Key/Value cache during autoregressive inference
    while retaining head-specific Key and Value representations.

    Unlike MHA, MQA, and GQA, which cache explicit Key and Value
    vectors, MLA stores a compressed latent representation from which
    the original attention representations can be reconstructed.

    Architectural comparison
    ------------------------
    MHA:
        Every Query head has independent Key and Value heads.

    MQA:
        All Query heads share a single Key and Value head.

    GQA:
        Groups of Query heads share Key and Value heads.

    MLA:
        All attention heads share a compressed KV latent representation,
        but reconstruct independent content Keys and Values using
        head-specific learned projection weights.

    Mathematical formulation
    ------------------------
    Given an input hidden state x_t:

        c_kv = W_DKV @ x_t

    Where:
        W_DKV:
            Learned KV down-projection matrix.

        c_kv:
            Compressed latent representation containing information
            required to reconstruct Keys and Values.

    The compressed representation is normalized:

        c_kv = RMSNorm(c_kv)

    Content Keys and Values are reconstructed through:

        k_nope = W_UK @ c_kv
        v      = W_UV @ c_kv

    Where:
        W_UK:
            Learned Key up-projection matrix.

        W_UV:
            Learned Value up-projection matrix.

    The compression mechanism is learned during training rather than
    being a predefined mathematical compression algorithm.

    It is not necessarily lossless. The model learns which information
    should be retained within the latent space.

    Decoupled Rotary Positional Embeddings
    --------------------------------------
    MLA separates Queries and Keys into two independent components:

        q = [q_nope ; q_rope]
        k = [k_nope ; k_rope]

    Where:
        nope:
            Non-rotary dimensions responsible for content-based
            attention compatibility.

        rope:
            Rotary dimensions responsible for introducing
            position-dependent attention compatibility.

    The resulting attention score is:

        q.T @ k =
            q_nope.T @ k_nope
            + q_rope.T @ k_rope

    This separation is important because RoPE introduces a
    position-dependent rotation that would otherwise interfere
    with the matrix absorption optimization used by MLA.

    Without RoPE on the content Key component:

        q.T @ k = q.T @ W_UK @ c_kv

    By associativity of matrix multiplication:

        q.T @ k = (W_UK.T @ q).T @ c_kv

    Therefore, the Key up-projection can mathematically be moved
    to the Query side, allowing attention scores to be calculated
    directly against cached latent representations.

    This optimization is known as matrix absorption.

    The rotary Key component is kept separate and shared across
    all attention heads, minimizing its additional cache cost.

    Persistent KV cache
    -------------------
    Conventional MHA stores:

        2 * H * hd

    MLA stores:

        r + d_r

    Where:
        H:
            Number of attention heads.

        hd:
            Non-rotary head dimension and Value head dimension.

        r:
            Compressed KV latent dimensionality.

        d_r:
            Rotary Query/Key dimensionality.

    Tensor notation
    ---------------
        B:
            Batch size.

        T:
            Number of tokens processed in the current forward pass.

        Tk:
            Total number of available Key/Value tokens, including
            previously cached tokens.

        C:
            Model hidden size.

        H:
            Number of attention heads.

        hd:
            Non-rotary Query/Key head dimension and Value head dimension.

        r:
            KV latent compression dimension.

        d_r:
            Rotary Query/Key head dimension.

    Implementation limitations
    --------------------------
    This implementation is intended for educational experimentation
    rather than production inference.

    - Query compression is not implemented (q_lora_rank = None).
    - Matrix absorption is not implemented.
    - Historical Keys and Values are reconstructed on every forward pass.
    - Non-rotary Query/Key and Value dimensions are assumed to be equal.
    - ALiBi is supported as an experimental alternative to RoPE.
    - Matching Hugging Face layer names does not guarantee compatibility
      with official DeepSeek pretrained checkpoints.

    Although the persistent KV cache is compressed, temporary attention
    tensors and reconstruction operations may still consume substantial
    memory during inference.
    """

    def __init__(self, cfg: ModelConfig, is_causal: bool = True):
        """
        Initialize the Multi-Head Latent Attention module.

        Parameters
        ----------
        cfg : ModelConfig
            Model configuration containing the architectural
            hyperparameters required to construct the attention module.

            Relevant configuration attributes:

                hidden_size:
                    Dimensionality of the model's hidden representations.

                num_attention_heads:
                    Number of independent Query heads and reconstructed
                    content Key/Value heads.

                head_dim:
                    Dimensionality of the non-rotary Query/Key
                    components and Value vectors.

                kv_lora_rank:
                    Dimensionality of the compressed KV latent space.

                qk_rope_head_dim:
                    Number of rotary dimensions allocated to each Query
                    and Key representation.

                position_embedding_type:
                    Positional information mechanism used by attention.

                max_position_embeddings:
                    Configured maximum positional range.

                rope_theta:
                    Base frequency parameter used by RoPE.

                attention_bias:
                    Whether applicable Linear projections contain
                    trainable additive bias vectors.

                attn_implementation:
                    Attention computation backend, such as eager or SDPA.

                dropout:
                    Attention dropout probability during training.

        is_causal : bool, default=True
            Whether future token positions should be masked.

            True:
                Autoregressive attention. Each token may attend only
                to itself and preceding tokens.

            False:
                Bidirectional attention. Tokens may attend to all
                available sequence positions.

        Notes
        -----
        The surrounding model configuration is expected to validate
        architectural constraints, including positive dimensions and
        even rotary dimensions when using standard paired-dimension RoPE.
        """

        # Initialize the parent nn.Module class.
        #
        # PyTorch requires this initialization before assigning
        # trainable parameters, child modules, or registered buffers.
        #
        # It initializes the internal machinery responsible for:
        #
        #     - Parameter registration.
        #     - Submodule registration.
        #     - Gradient tracking integration.
        #     - Device and dtype conversion.
        #     - State dictionary serialization.
        super().__init__()

        # Store the model configuration and causal attention behavior.
        #
        # These values are required during the forward pass to select
        # the attention backend, dropout probability, and masking strategy.
        self.cfg, self.is_causal = cfg, is_causal

        # =============================================================
        # ARCHITECTURAL DIMENSIONS
        # =============================================================
        # Extract the fundamental architectural hyperparameters.
        #
        # C:
        #     Model hidden size, representing the number of features
        #     associated with each token before attention.
        #
        # H:
        #     Number of independent attention heads.
        #
        # hd:
        #     Dimensionality of each non-rotary Query/Key component
        #     and each Value vector.
        #
        # In this implementation, the relationship H * hd == C is
        # not strictly required because the Linear projections handle
        # the corresponding dimensional transformations.
        C, H, hd = cfg.hidden_size, cfg.num_attention_heads, cfg.head_dim

        # Store the dimensions required during the forward pass.
        #
        # Unlike GQA and MQA, MLA reconstructs independent content
        # Key and Value representations for every Query head.
        self.H, self.hd = H, hd

        # =============================================================
        # KV LATENT COMPRESSION DIMENSION
        # =============================================================

        # Define the dimensionality of the compressed KV latent space.
        #
        # The latent representation acts as an information bottleneck
        # between the input hidden state and the reconstructed Keys
        # and Values.
        #
        # Conceptually:
        #
        #     x_t in R^C -> c_kv in R^r
        #
        # Instead of storing all head-specific Keys and Values,
        # the model stores only r scalar values per token, excluding
        # the optional rotary Key component.
        #
        # Smaller r:
        #     - Smaller persistent KV cache.
        #     - Fewer up/down-projection parameters.
        #     - Stronger representational bottleneck.
        #
        # Larger r:
        #     - Larger persistent KV cache.
        #     - Greater potential representational capacity.
        #     - More projection computation.
        #
        # Example:
        #
        #     C = 4096
        #     r = 512
        #
        #     Input hidden state:
        #         4096 dimensions.
        #
        #     Compressed KV representation:
        #         512 dimensions.
        #
        # If kv_lora_rank is None or otherwise falsy, use one quarter
        # of the model hidden size as an educational default.
        #
        # Note:
        #     Despite the parameter name kv_lora_rank, this is not
        #     conventional LoRA fine-tuning. These projections are
        #     part of the model's native attention architecture.
        self.r = cfg.kv_lora_rank or C // 4

        # =============================================================
        # POSITIONAL EMBEDDING CONFIGURATION
        # =============================================================

        # Determine whether Rotary Positional Embeddings are enabled.
        #
        # MLA does not mathematically require RoPE to perform latent
        # KV compression. However, the original DeepSeek architecture
        # combines MLA with decoupled RoPE.
        rope = cfg.position_embedding_type == "rope"

        # Define the dimensionality of the rotary Query/Key component.
        #
        # Each Query and Key consists of two concatenated components:
        #
        #     [non-rotary content dimensions ; rotary dimensions]
        #
        # Therefore:
        #
        #     Query head dimension = hd + d_r
        #     Key head dimension   = hd + d_r
        #     Value head dimension = hd
        #
        # Values do not contain rotary dimensions because they are
        # not directly involved in Query-Key compatibility scores.
        #
        # When RoPE is enabled:
        #
        #     Use the explicitly configured rotary dimension.
        #
        #     Otherwise, default to half the non-rotary head dimension.
        #
        # When RoPE is disabled:
        #
        #     d_r = 0
        #
        # Keeping d_r relatively small minimizes the additional
        # persistent cache memory required for positional information.
        #
        # Important:
        #     Standard RoPE operates on pairs of dimensions, so d_r
        #     must be even. The fallback hd // 2 does not automatically
        #     guarantee that this condition is satisfied.
        self.d_r = (cfg.qk_rope_head_dim or hd // 2) if rope else 0

        # Determine whether applicable Linear projections should
        # include trainable additive bias vectors.
        #
        # A Linear transformation is defined as:
        #
        #     y = x @ W.T + b
        #
        # With bias=False:
        #
        #     y = x @ W.T
        #
        # Disabling bias slightly reduces the number of trainable
        # parameters and is common in modern decoder-only Transformers.
        b = cfg.attention_bias

        # =============================================================
        # QUERY PROJECTION
        # =============================================================
        # Project each token directly into H independent Query heads.
        #
        # Each Query head contains:
        #
        #     hd content dimensions.
        #     d_r rotary dimensions.
        #
        # Consequently, the total projection output size is:
        #
        #     H * (hd + d_r)
        #
        # Tensor transformation:
        #
        #     Input:
        #         (B, T, C)
        #
        #     Output:
        #         (B, T, H * (hd + d_r))
        #
        # Weight matrix shape:
        #
        #     (H * (hd + d_r), C)
        #
        # Unlike the KV projection, the Query projection is not
        # compressed into a lower-dimensional latent representation.
        #
        # This corresponds to the MLA variant in which:
        #
        #     q_lora_rank = None
        #
        # Queries are not stored in the persistent KV cache because
        # historical Queries are not required to calculate attention
        # outputs for newly generated tokens.
        #
        # Query compression would primarily affect parameter count,
        # intermediate representations, and projection computation,
        # rather than persistent KV cache memory.
        self.q_proj = nn.Linear(C, H * (hd + self.d_r), bias=b)

        # =============================================================
        # JOINT KV DOWN-PROJECTION
        # =============================================================

        # This projection implements the central compression mechanism
        # of Multi-Head Latent Attention.
        #
        # Instead of generating explicit Keys and Values for every
        # attention head, it produces two concatenated representations:
        #
        #     [c_kv ; k_rope]
        #
        # Where:
        #
        #     c_kv:
        #         Compressed content-based KV latent representation.
        #         Dimensionality: r.
        #
        #     k_rope:
        #         Shared rotary Key representation.
        #         Dimensionality: d_r.
        #
        # Tensor transformation:
        #
        #     (B, T, C)
        #         ->
        #     (B, T, r + d_r)
        #
        # Weight matrix shape:
        #
        #     (r + d_r, C)
        #
        # Mathematically, this single Linear layer is equivalent to
        # two separate Linear projections whose outputs are concatenated.
        #
        # Combining them into one projection simplifies the architecture
        # and can reduce operation-launch overhead.
        #
        # The name "with_mqa" follows DeepSeek/Hugging Face conventions.
        #
        # It refers specifically to the shared rotary Key component,
        # which behaves similarly to Multi-Query Attention because
        # all Query heads use the same rotary Key representation.
        #
        # The reconstructed content Keys and Values, however, remain
        # independent across attention heads.
        self.kv_a_proj_with_mqa = nn.Linear(C, self.r + self.d_r, bias=b)

        # =============================================================
        # LATENT REPRESENTATION NORMALIZATION
        # =============================================================
        # Apply Root Mean Square Normalization to the compressed
        # KV latent representation before reconstructing Keys and Values.
        #
        # RMSNorm is defined as:
        #
        #     RMS(x) = sqrt(mean(x^2) + epsilon)
        #
        #     RMSNorm(x) = gamma * x / RMS(x)
        #
        # Where:
        #
        #     gamma:
        #         Learnable feature-wise scaling parameters.
        #
        #     epsilon:
        #         Small constant preventing division by zero.
        #
        # Unlike LayerNorm, RMSNorm does not explicitly center the
        # input by subtracting its mean.
        #
        # Normalizing the compressed representation helps control
        # its numerical scale before the subsequent up-projection.
        #
        # This can improve optimization and numerical stability,
        # particularly when training deep Transformer architectures.
        #
        # Only the compressed content representation is normalized.
        # The shared rotary Key component follows a separate path.
        #
        # Input and output shape:
        #
        #     (B, T, r) -> (B, T, r)
        #
        # RMSNorm changes the feature values but preserves the
        # original tensor dimensionality.
        self.kv_a_layernorm = RMSNorm(self.r)

        # =============================================================
        # KV UP-PROJECTION
        # =============================================================

        # Reconstruct the independent content Keys and Values of
        # every attention head from the compressed latent representation.
        #
        # For each attention head h:
        #
        #     k_h = W_UK_h @ c_kv
        #     v_h = W_UV_h @ c_kv
        #
        # Although all attention heads receive the same compressed
        # latent vector, they use different learned reconstruction
        # weights and can therefore produce different Keys and Values.
        #
        # Each head reconstructs:
        #
        #     hd non-rotary Key dimensions.
        #     hd Value dimensions.
        #
        # Total output dimensionality:
        #
        #     H * (hd + hd) = H * 2 * hd
        #
        # Tensor transformation:
        #
        #     Input:
        #         (B, Tk, r)
        #
        #     Output:
        #         (B, Tk, H * 2 * hd)
        #
        # Weight matrix shape:
        #
        #     (H * 2 * hd, r)
        #
        # Bias is intentionally disabled to keep the reconstruction
        # operation purely linear.
        #
        # This simplifies mathematical reasoning about matrix
        # absorption, although matrix absorption is not implemented
        # in this version.
        #
        # Important:
        #     The rotary Key dimensions are not reconstructed here.
        #     They originate directly from the joint down-projection.
        self.kv_b_proj = nn.Linear(self.r, H * (hd + hd), bias=False)  # k_nope y v

        # =============================================================
        # OUTPUT PROJECTION
        # =============================================================

        # Combine the outputs of the independent attention heads
        # and project them back into the original model hidden space.
        #
        # Each attention head returns an hd-dimensional vector
        # because the attention output dimensionality is determined
        # by the Value vectors, not by the Query/Key dimensions.
        #
        # Therefore, the input dimensionality is:
        #
        #     H * hd
        #
        # Rather than:
        #
        #     H * (hd + d_r)
        #
        # Tensor transformation:
        #
        #     (B, T, H * hd)
        #         ->
        #     (B, T, C)
        #
        # Weight matrix shape:
        #
        #     (C, H * hd)
        #
        # The output projection serves two main purposes:
        #
        #     1. Learn how to combine information retrieved by
        #        different attention heads.
        #
        #     2. Restore the original hidden dimension so that
        #        the attention output is compatible with residual
        #        connections and subsequent Transformer components.
        self.o_proj = nn.Linear(H * hd, C, bias=b)

        # =============================================================
        # DECOUPLED ROTARY POSITIONAL EMBEDDINGS
        # =============================================================

        # Initialize RoPE exclusively for the dedicated rotary dimensions.
        #
        # In conventional attention, RoPE may rotate the complete
        # Query and Key vectors.
        #
        # In MLA, the Query and Key vectors are divided into:
        #
        #     Content component:
        #         hd dimensions.
        #
        #     Positional component:
        #         d_r dimensions.
        #
        # Only the positional component is rotated.
        #
        # Mathematically:
        #
        #     q = [q_nope ; R(position_q) @ q_rope]
        #
        #     k = [k_nope ; R(position_k) @ k_rope]
        #
        # This separation ensures that the content Key reconstruction
        # remains independent of the token position.
        #
        # Consequently, the content Key projection can theoretically
        # be absorbed into the Query projection during optimized
        # latent-space inference.
        #
        # If RoPE were applied directly to reconstructed content Keys,
        # each historical Key would have a different position-dependent
        # transformation, preventing straightforward matrix absorption.
        #
        # max_position_embeddings:
        #     Configured positional range.
        #
        # rope_theta:
        #     Base used to calculate the rotary frequencies.
        #
        # If d_r == 0, no rotary embedding module is required.
        self.rotary = (
            RotaryEmbedding(self.d_r, cfg.max_position_embeddings, cfg.rope_theta)
            if self.d_r
            else None
        )

        # =============================================================
        # OPTIONAL ALIBI ATTENTION BIAS
        # =============================================================

        # ALiBi (Attention with Linear Biases) introduces positional
        # information by modifying attention logits instead of
        # rotating Query and Key vectors.
        #
        # Conceptually, for causal attention:
        #
        #     score(i, j) =
        #         dot(q_i, k_j) / sqrt(d_k)
        #         - slope_h * (i - j)
        #
        # Each attention head uses a different slope, allowing
        # different heads to favor different positional ranges.
        #
        # ALiBi is provided here as an experimental alternative
        # to RoPE, rather than as part of the original DeepSeek
        # MLA architecture.
        #
        # Expected precomputed bias tensor shape:
        #
        #     (H, max_positions, max_positions)
        #
        # register_buffer() is used instead of nn.Parameter because
        # ALiBi biases are deterministic and should not be optimized
        # through gradient descent.
        #
        # Registered buffers:
        #
        #     - Follow the module when model.to(device) is called.
        #     - Are not included in model.parameters().
        #     - Are not updated by the optimizer.
        #
        # persistent=False:
        #
        #     Excludes the buffer from the model's state_dict.
        #
        #     This is appropriate because the bias can be reconstructed
        #     from the model configuration when the model is initialized.
        #
        # Memory consideration:
        #
        #     Precomputing the complete ALiBi matrix requires:
        #
        #         O(H * max_positions^2)
        #
        #     This may become prohibitively expensive for models
        #     configured with very long context windows.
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
        """
        Compute Multi-Head Latent Attention for the current input tokens.

        The forward pass performs the following sequence of operations:

            1. Project input hidden states into Query representations.
            2. Compress Key/Value information into a latent space.
            3. Separate the shared rotary Key component.
            4. Normalize and cache the compressed KV representation.
            5. Reconstruct head-specific content Keys and Values.
            6. Apply decoupled RoPE when enabled.
            7. Cache the shared rotary Key representation.
            8. Combine content and positional Key components.
            9. Calculate scaled dot-product attention.
           10. Concatenate attention head outputs.
           11. Project the result back to the model hidden dimension.

        Parameters
        ----------
        x : torch.Tensor
            Input hidden representations.

            Shape:
                (B, T, C)

            Each token is represented by a C-dimensional vector.

        offset : int, default=0
            Absolute position of the first token processed during
            the current forward pass.

            Example during full-sequence processing:

                T = 128
                offset = 0

            Example during autoregressive decoding:

                Cached tokens = 128
                T = 1
                offset = 128

            The offset ensures that newly processed tokens receive
            positional information corresponding to their actual
            positions in the complete sequence.

            The caller is responsible for maintaining consistency
            between the offset and the cache contents.

        layer_cache : dict | None, default=None
            Optional mutable cache associated with the current
            Transformer attention layer.

            Expected entries:

                "c_kv":
                    Normalized compressed KV representations.

                    Shape:
                        (B, previous_tokens, r)

                "k_rope":
                    Shared rotated positional Key representations.

                    Shape:
                        (B, 1, previous_tokens, d_r)

            The rotary entry is used only when RoPE is enabled.

            Unlike conventional attention, the cache does not retain
            complete reconstructed Keys and Values.

            When layer_cache is None, cache_append() is expected
            to return the current tensor without retaining it.

        Returns
        -------
        torch.Tensor
            Contextualized hidden representations corresponding
            to the current input tokens.

            Shape:
                (B, T, C)

            The output sequence length is T rather than Tk because
            attention outputs are calculated only for the current
            Query tokens.

        Notes
        -----
        This implementation reconstructs the complete historical
        content Keys and Values during every cached forward pass.

        Consequently, compressed persistent cache storage does not
        necessarily translate into lower total inference memory
        or faster inference.

        Correct cached causal attention also depends on attend()
        properly handling different Query and Key sequence lengths.
        """

        # =============================================================
        # EXTRACT INPUT AND ARCHITECTURAL DIMENSIONS
        # =============================================================

        # Extract the input batch size and current sequence length.
        #
        # x.shape:
        #
        #     (B, T, C)
        #
        # B:
        #     Number of independent sequences processed together.
        #
        # T:
        #     Number of tokens processed during this forward pass.
        #
        # The hidden dimension C is ignored because it has already
        # been incorporated into the Linear projection definitions.
        #
        # During training:
        #     T generally represents the complete training sequence.
        #
        # During inference prefill:
        #     T generally represents the input prompt or prompt chunk.
        #
        # During autoregressive decoding:
        #     T is commonly equal to one.
        B, T, _ = x.shape

        # Create local aliases for frequently accessed architectural
        # dimensions to improve readability of tensor operations.
        #
        # H:
        #     Number of attention heads.
        #
        # hd:
        #     Non-rotary head dimension and Value dimension.
        #
        # r:
        #     Compressed KV latent dimension.
        #
        # d_r:
        #     Rotary Query/Key dimension.
        H, hd, r, d_r = self.H, self.hd, self.r, self.d_r

        # =============================================================
        # COMPUTE QUERY REPRESENTATIONS
        # =============================================================

        # Project each hidden state into H independent Query heads.
        #
        # Step 1: Apply the Query projection.
        #
        #     self.q_proj(x)
        #
        #     (B, T, C)
        #         ->
        #     (B, T, H * (hd + d_r))
        #
        # Step 2: Separate the attention head dimension.
        #
        #     .view(B, T, H, hd + d_r)
        #
        #     (B, T, H * (hd + d_r))
        #         ->
        #     (B, T, H, hd + d_r)
        #
        # Step 3: Move the head dimension before the sequence dimension.
        #
        #     .transpose(1, 2)
        #
        #     (B, T, H, hd + d_r)
        #         ->
        #     (B, H, T, hd + d_r)
        #
        # Attention implementations commonly use this layout because
        # it enables independent batched matrix multiplication for
        # each attention head.
        #
        # view():
        #     Reinterprets compatible tensor dimensions without
        #     allocating new underlying storage.
        #
        # transpose():
        #     Changes the ordering of tensor dimensions, typically
        #     by returning a view with modified strides.
        #
        # At this stage, rotary and non-rotary Query dimensions
        # remain concatenated.
        q = (
            self.q_proj(x).view(B, T, H, hd + d_r).transpose(1, 2)
        )  # (B, H, T, hd + d_r)

        # =============================================================
        # COMPRESS KEY/VALUE INFORMATION
        # =============================================================

        # Apply the joint KV down-projection.
        #
        #     (B, T, C)
        #         ->
        #     (B, T, r + d_r)
        #
        # The resulting vector contains two different representations:
        #
        #     [c_kv ; k_rope]
        #
        # Split the last dimension into:
        #
        #     c_kv:
        #         Compressed content KV representation.
        #
        #         Shape:
        #             (B, T, r)
        #
        #     k_rope:
        #         Shared rotary Key representation.
        #
        #         Shape:
        #             (B, T, d_r)
        #
        # dim=-1 selects the final tensor dimension, which contains
        # the feature representations of each token.
        #
        # The split is performed along the feature dimension rather
        # than the sequence dimension because both representations
        # must describe the same input tokens.
        #
        # When d_r == 0, k_rope has an empty final dimension and
        # the rotary processing branch is skipped later.
        c_kv, k_rope = self.kv_a_proj_with_mqa(x).split([r, d_r], dim=-1)

        # =============================================================
        # NORMALIZE AND CACHE THE KV LATENT REPRESENTATION
        # =============================================================

        # Normalize the compressed KV representation before caching it.
        #
        #     self.kv_a_layernorm(c_kv)
        #
        #     (B, T, r) -> (B, T, r)
        #
        # Caching the normalized representation rather than the
        # unnormalized latent avoids repeatedly applying RMSNorm
        # to historical tokens during subsequent decoding steps.
        #
        # The cache_append() helper is expected to concatenate
        # newly computed latent representations with cached
        # historical latent representations.
        #
        # Current latent:
        #
        #     (B, T, r)
        #
        # Historical latent:
        #
        #     (B, T_previous, r)
        #
        # Combined latent:
        #
        #     (B, T_previous + T, r)
        #
        # Define:
        #
        #     Tk = T_previous + T
        #
        # The concatenation dimension is dim=1 because the latent
        # tensor has the following layout:
        #
        #     dim=0: Batch.
        #     dim=1: Sequence.
        #     dim=2: Latent features.
        #
        # Unlike conventional KV caches, this tensor does not contain
        # an explicit attention head dimension.
        #
        # Conventional MHA cache:
        #
        #     K: (B, H, Tk, hd)
        #     V: (B, H, Tk, hd)
        #
        # MLA content cache:
        #
        #     c_kv: (B, Tk, r)
        #
        # This structural difference is the primary reason for
        # MLA's reduced persistent KV cache requirements.
        c_kv = cache_append(
            layer_cache, "c_kv", self.kv_a_layernorm(c_kv), dim=1
        )  # (B, Tk, r)

        # Retrieve the total number of available tokens after
        # incorporating the historical latent cache.
        #
        # Without caching:
        #
        #     Tk == T
        #
        # With caching:
        #
        #     Tk >= T
        #
        # Example:
        #
        #     Previously cached tokens = 1024
        #     Newly processed tokens   = 1
        #
        #     T  = 1
        #     Tk = 1025
        #
        # The distinction is important because attention scores
        # will have shape:
        #
        #     (B, H, T, Tk)
        #
        # Each current Query is compared against every available
        # Key position, subject to the attention mask.
        Tk = c_kv.size(1)

        # =============================================================
        # RECONSTRUCT HEAD-SPECIFIC KEYS AND VALUES
        # =============================================================

        # Reconstruct the complete content Key and Value representations
        # from the cached compressed latent vectors.
        #
        # Step 1: Apply the KV up-projection.
        #
        #     self.kv_b_proj(c_kv)
        #
        #     (B, Tk, r)
        #         ->
        #     (B, Tk, H * 2 * hd)
        #
        # Step 2: Separate the attention heads.
        #
        #     .view(B, Tk, H, 2 * hd)
        #
        #     (B, Tk, H * 2 * hd)
        #         ->
        #     (B, Tk, H, 2 * hd)
        #
        # Step 3: Move the attention head dimension before the
        # sequence dimension.
        #
        #     .transpose(1, 2)
        #
        #     (B, Tk, H, 2 * hd)
        #         ->
        #     (B, H, Tk, 2 * hd)
        #
        # Each attention head now contains its reconstructed:
        #
        #     [k_nope ; v]
        #
        # IMPORTANT IMPLEMENTATION LIMITATION:
        #
        # This operation reconstructs all historical content Keys
        # and Values on every forward pass.
        #
        # For example, during single-token autoregressive decoding:
        #
        #     T  = 1
        #     Tk = 8192
        #
        # The model generates one new Query but reconstructs
        # Key/Value representations for all 8192 available tokens.
        #
        # The persistent cache remains compressed, but historical
        # reconstruction introduces additional computation and
        # temporary memory allocations.
        #
        # Optimized MLA inference can avoid this explicit reconstruction
        # through matrix absorption and latent-space attention.
        #
        # Therefore, this implementation should not be considered
        # equivalent to the fully optimized DeepSeek inference path.
        kv = self.kv_b_proj(c_kv).view(B, Tk, H, 2 * hd).transpose(1, 2)

        # =============================================================
        # SEPARATE CONTENT KEYS AND VALUES
        # =============================================================

        # Split each reconstructed head into its Key and Value
        # components along the final feature dimension.
        #
        # Before splitting:
        #
        #     kv.shape = (B, H, Tk, 2 * hd)
        #
        # After splitting:
        #
        #     k.shape = (B, H, Tk, hd)
        #     v.shape = (B, H, Tk, hd)
        #
        # The Key tensor currently contains only the non-rotary
        # content component.
        #
        # If RoPE is enabled, the shared rotary Key component will
        # be concatenated with these reconstructed content Keys.
        #
        # Values remain unchanged because positional rotations
        # are applied only to the Query-Key matching operation.
        #
        # torch.split() returns tensor views, allowing the two
        # components to reference the reconstructed tensor storage
        # without immediately copying their data.
        k, v = kv.split([hd, hd], dim=-1)  # (B, H, Tk, hd)

        # =============================================================
        # DECOUPLED ROTARY POSITIONAL EMBEDDINGS
        # =============================================================
        # Execute the rotary positional embedding branch only when
        # additional rotary dimensions exist.
        #
        # If d_r == 0:
        #
        #     Q and K already have matching head dimensions.
        #
        #     No rotary Key cache is required.
        #
        # If d_r > 0:
        #
        #     Queries and Keys must include both content and
        #     positional components before attention is calculated.
        if d_r:
            # ---------------------------------------------------------
            # SEPARATE CONTENT AND ROTARY QUERIES
            # ---------------------------------------------------------
            # Split the Query representation into its two components.
            #
            # Before splitting:
            #
            #     q.shape = (B, H, T, hd + d_r)
            #
            # After splitting:
            #
            #     q_nope.shape = (B, H, T, hd)
            #     q_rope.shape = (B, H, T, d_r)
            #
            # q_nope:
            #     Content-based Query representation.
            #
            # q_rope:
            #     Query representation responsible for positional
            #     compatibility.
            #
            # Keeping the content component unrotated allows the
            # content Key projection to remain position-independent,
            # which is essential for matrix absorption.
            q_nope, q_rope = q.split([hd, d_r], dim=-1)

            # ---------------------------------------------------------
            # APPLY ROPE TO THE POSITIONAL QUERY COMPONENT
            # ---------------------------------------------------------
            # Rotate only the dedicated positional Query dimensions.
            #
            # Conceptually:
            #
            #     q_rope_rotated = R(position) @ q_rope
            #
            # Where R(position) is a position-dependent rotation.
            #
            # The offset determines the absolute position of the
            # first token processed during the current forward pass.
            #
            # Concatenate the unmodified content Query with the
            # rotated positional Query.
            #
            # Before concatenation:
            #
            #     q_nope:
            #         (B, H, T, hd)
            #
            #     rotated q_rope:
            #         (B, H, T, d_r)
            #
            # After concatenation:
            #
            #     q:
            #         (B, H, T, hd + d_r)
            #
            # dim=-1 is used because the two representations belong
            # to the feature dimensions of the same Query head.
            #
            # torch.cat() allocates a combined output tensor.
            q = torch.cat([q_nope, self.rotary(q_rope, offset)], dim=-1)

            # ---------------------------------------------------------
            # APPLY ROPE TO THE SHARED POSITIONAL KEY
            # ---------------------------------------------------------
            # The shared positional Key initially has shape:
            #
            #     (B, T, d_r)
            #
            # Insert a singleton head dimension:
            #
            #     .view(B, 1, T, d_r)
            #
            # Result:
            #
            #     (B, 1, T, d_r)
            #
            # This makes the tensor compatible with the standard
            # four-dimensional attention tensor layout expected
            # by the RotaryEmbedding implementation.
            #
            # The head dimension is intentionally equal to one.
            #
            # Unlike the content Key component, which is independently
            # reconstructed for every attention head, the rotary Key
            # component is shared across all Query heads.
            #
            # Each Query head still has an independent rotary Query,
            # so different heads can calculate different positional
            # compatibility scores against the same rotary Key.
            #
            # Rotate the new Key representations before caching them.
            #
            # This avoids repeatedly applying position-dependent
            # rotations to historical rotary Keys during decoding.
            k_rope = self.rotary(k_rope.view(B, 1, T, d_r), offset)  # One shared head

            # ---------------------------------------------------------
            # CACHE THE SHARED ROTARY KEY REPRESENTATION
            # ---------------------------------------------------------
            # Append the newly rotated positional Keys to the
            # historical rotary Key cache.
            #
            # Before appending:
            #
            #     (B, 1, T, d_r)
            #
            # Historical cache:
            #
            #     (B, 1, T_previous, d_r)
            #
            # After appending:
            #
            #     (B, 1, Tk, d_r)
            #
            # dim=2 is the sequence dimension because this tensor
            # contains an explicit singleton head dimension.
            #
            # Compare the cache layouts:
            #
            #     c_kv:
            #         (B, Tk, r)
            #
            #         Sequence dimension = 1
            #
            #     k_rope:
            #         (B, 1, Tk, d_r)
            #
            #         Sequence dimension = 2
            #
            # The rotary Key cache requires only d_r scalar elements
            # per token rather than H * d_r because all heads share
            # the same positional Key representation.
            #
            # Both cache entries must remain synchronized in terms
            # of token ordering and total sequence length.
            k_rope = cache_append(layer_cache, "k_rope", k_rope, dim=2)

            # ---------------------------------------------------------
            # COMBINE CONTENT AND ROTARY KEY REPRESENTATIONS
            # ---------------------------------------------------------
            # Expand the shared rotary Key across the H attention heads.
            #
            # Before expansion:
            #
            #     (B, 1, Tk, d_r)
            #
            # After expansion:
            #
            #     (B, H, Tk, d_r)
            #
            # expand() creates a broadcasted view by assigning
            # a zero stride to the expanded singleton dimension.
            #
            # Unlike repeat() or repeat_interleave(), expand() does
            # not directly allocate H independent copies of the
            # shared rotary Key representation.
            #
            # Every logical head references the same underlying
            # positional Key data.
            #
            # Concatenate the expanded positional Keys with the
            # independently reconstructed content Keys.
            #
            # Before concatenation:
            #
            #     k:
            #         (B, H, Tk, hd)
            #
            #     expanded k_rope:
            #         (B, H, Tk, d_r)
            #
            # After concatenation:
            #
            #     k:
            #         (B, H, Tk, hd + d_r)
            #
            # The final Query and Key head dimensions now match:
            #
            #     q.shape = (B, H, T,  hd + d_r)
            #     k.shape = (B, H, Tk, hd + d_r)
            #
            # This is required for the Query-Key dot product.
            #
            # Memory consideration:
            #
            # Although expand() itself does not materialize repeated
            # rotary Keys, torch.cat() allocates a new combined Key
            # tensor containing all head-specific representations.
            #
            # Therefore, temporary attention memory is still larger
            # than the compressed persistent cache.
            k = torch.cat([k, k_rope.expand(B, H, Tk, d_r)], dim=-1)

        # =============================================================
        # SELECT THE RELEVANT ALIBI POSITIONAL BIAS
        # =============================================================
        # Select the portion of the precomputed ALiBi bias matrix
        # corresponding to the current Query and Key positions.
        #
        # Complete ALiBi tensor:
        #
        #     (H, max_positions, max_positions)
        #
        # Selected tensor:
        #
        #     (H, T, Tk)
        #
        # Query positions:
        #
        #     offset : offset + T
        #
        # Key positions:
        #
        #     0 : Tk
        #
        # Example:
        #
        #     offset = 100
        #     T      = 1
        #     Tk     = 101
        #
        # The selected bias corresponds to:
        #
        #     Query position:
        #         100
        #
        #     Key positions:
        #         0 through 100
        #
        # The resulting bias is expected to broadcast across the
        # batch dimension of the attention logits.
        #
        # Attention logits:
        #
        #     (B, H, T, Tk)
        #
        # ALiBi bias:
        #
        #     (H, T, Tk)
        #
        # This indexing assumes that cached Key positions start
        # at absolute position zero and grow contiguously.
        #
        # A sliding-window or selectively evicted cache would require
        # additional tracking of the absolute Key positions.
        #
        # If ALiBi is disabled, no additive positional bias is supplied.
        bias = (
            self.alibi[:, offset : offset + T, :Tk] if self.alibi is not None else None
        )

        # =============================================================
        # SELECT THE RELEVANT ALIBI POSITIONAL BIAS
        # =============================================================

        # Select the portion of the precomputed ALiBi bias matrix
        # corresponding to the current Query and Key positions.
        #
        # Complete ALiBi tensor:
        #
        #     (H, max_positions, max_positions)
        #
        # Selected tensor:
        #
        #     (H, T, Tk)
        #
        # Query positions:
        #
        #     offset : offset + T
        #
        # Key positions:
        #
        #     0 : Tk
        #
        # Example:
        #
        #     offset = 100
        #     T      = 1
        #     Tk     = 101
        #
        # The selected bias corresponds to:
        #
        #     Query position:
        #         100
        #
        #     Key positions:
        #         0 through 100
        #
        # The resulting bias is expected to broadcast across the
        # batch dimension of the attention logits.
        #
        # Attention logits:
        #
        #     (B, H, T, Tk)
        #
        # ALiBi bias:
        #
        #     (H, T, Tk)
        #
        # This indexing assumes that cached Key positions start
        # at absolute position zero and grow contiguously.
        #
        # A sliding-window or selectively evicted cache would require
        # additional tracking of the absolute Key positions.
        #
        # If ALiBi is disabled, no additive positional bias is supplied.
        y = attend(
            q,
            k,
            v,
            self.cfg.attn_implementation,
            bias,
            self.cfg.dropout if self.training else 0.0,
            self.is_causal,
        )
        # =============================================================
        # CONCATENATE ATTENTION HEADS AND PROJECT OUTPUT
        # =============================================================

        # The attention output initially contains independent
        # contextualized representations for every attention head.
        #
        # Initial shape:
        #
        #     (B, H, T, hd)
        #
        # Step 1: Move the token dimension before the head dimension.
        #
        #     y.transpose(1, 2)
        #
        #     (B, H, T, hd)
        #         ->
        #     (B, T, H, hd)
        #
        # Step 2: Flatten the attention heads into a single
        # feature representation for each token.
        #
        #     .reshape(B, T, H * hd)
        #
        #     (B, T, H, hd)
        #         ->
        #     (B, T, H * hd)
        #
        # reshape() is preferred over view() here because transpose()
        # may produce a non-contiguous tensor.
        #
        # view() requires a compatible memory layout, whereas
        # reshape() can allocate a contiguous copy when necessary.
        #
        # Step 3: Apply the learned output projection.
        #
        #     self.o_proj(...)
        #
        #     (B, T, H * hd)
        #         ->
        #     (B, T, C)
        #
        # The original model hidden dimension is restored, allowing
        # the result to be added to the original input through a
        # residual connection in the surrounding Transformer block.
        #
        # The residual connection is not applied inside this module.
        return self.o_proj(y.transpose(1, 2).reshape(B, T, H * hd))

    def kv_cache_dims_per_token(self) -> int:
        # The compressed latent jointly represents the content
        # information required to reconstruct Keys and Values.
        #
        # The separate rotary component stores positional Key
        # information shared across all attention heads.
        #
        # When RoPE is disabled, self.d_r == 0, meaning that only
        # the compressed content latent needs to be cached.
        return self.r + self.d_r


# =====================================================================
# ATTENTION IMPLEMENTATION REGISTRY
# =====================================================================
# Registry mapping configuration identifiers to their corresponding
# attention implementation classes.
#
# This follows a registry-based construction pattern similar to
# patterns used in Hugging Face Transformers.
#
# Instead of directly instantiating a concrete attention class
# throughout the Transformer architecture, the model can select
# its implementation through a configuration value.
#
# Available implementations:
#
#     "mha":
#         LabAttention
#
#         Supports:
#             Multi-Head Attention.
#             Multi-Query Attention.
#             Grouped-Query Attention.
#
#         The specific architecture is determined by the relationship
#         between num_attention_heads and num_key_value_heads.
#
#     "mla":
#         LabMLAttention
#
#         Supports:
#             Multi-Head Latent Attention with compressed KV caching
#             and optional decoupled rotary positional embeddings.
#
# Important:
#
#     Dictionary values are class objects, not instantiated objects.
#
#     For example:
#
#         LabAttention
#
#     References the class itself.
#
#     Whereas:
#
#         LabAttention(cfg)
#
#     Creates an instance of that class.
#
# Storing class references allows the implementation to be selected
# dynamically before its constructor is invoked.
#
# Advantages of the registry pattern:
#
#     1. Centralized architecture selection.
#
#     2. Reduced coupling between Transformer blocks and concrete
#        attention implementations.
#
#     3. Easier architectural experimentation.
#
#     4. Configuration-driven model construction.
#
#     5. New attention architectures can be registered without
#        modifying the construction logic inside make_attention().
#
# Example of adding another implementation:
#
#     ATTENTION_CLASSES["linear"] = LabLinearAttention
#
# Provided that the new class exposes a compatible constructor,
# make_attention() can instantiate it without additional changes.
ATTENTION_CLASSES = {"mha": LabAttention, "mla": LabMLAttention}


def make_attention(cfg: ModelConfig, is_causal: bool = True) -> nn.Module:
    if cfg.attn_type not in ATTENTION_CLASSES:
        raise ValueError(
            f"Unknown attn_type: {cfg.attn_type}. Options: {list(ATTENTION_CLASSES)}"
        )

    return ATTENTION_CLASSES[cfg.attn_type](cfg, is_causal)
