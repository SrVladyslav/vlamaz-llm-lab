"""
Implements the feed-forward part of a Transformer layer:

    MLP:        Dense two-matrix feed-forward network (GPT-2 style).
    Gated MLP:  Gated Linear Unit variant (Llama style: SwiGLU).
    MoE:        Sparse Mixture of Experts (Mixtral / Qwen2-MoE style).

Role inside a Transformer layer
-------------------------------
A Transformer layer alternates two complementary operations:

    Attention:
        Moves information BETWEEN tokens.
        The output of token t depends on several positions.

    MLP:
        Processes each token INDEPENDENTLY.
        The output of token t depends only on the input of token t:

            y[b, t, :] = f(x[b, t, :])

        The same weights are applied at every position, which is why
        this block is also called a "position-wise feed-forward network".

Consequences of being position-wise:

    - No causal mask is needed, because no token can see another one.
    - No KV cache is needed during autoregressive generation.
    - Any input shape (..., C) could be processed by the dense variants.

In most Transformers the MLP holds the majority of the layer parameters
(about 8 * C^2, versus about 4 * C^2 for attention without biases).

A useful intuition (Geva et al., 2021) is to read the MLP as a soft
key-value memory:

    - Each row of the first matrix is a "pattern detector" (key).
    - Each column of the last matrix is the information written into
      the token when that pattern is detected (value).

Selecting a variant
-------------------
The variant is chosen with cfg.mlp_type, through make_mlp():

    "mlp"    ->  LabMLP
    "gated"  ->  LabGatedMLP
    "moe"    ->  LabSparseMoE

The residual connection and the normalization are NOT applied here.
They belong to the surrounding Transformer layer:

    x = x + mlp(norm(x))        (pre-norm)

Tensor notation
---------------
    B:      Batch size.
    T:      Number of tokens in the current forward pass.
    C:      Model hidden size (cfg.hidden_size).
    d_ff:   Intermediate (inner) dimension of the MLP.
    N:      Number of tokens after flattening, N = B * T.
    E:      Number of experts (MoE only).
    k:      Number of experts selected per token (MoE only).

References
----------
    Vaswani et al., 2017. "Attention Is All You Need". arXiv:1706.03762
    Hendrycks & Gimpel, 2016. "Gaussian Error Linear Units". arXiv:1606.08415
    Ramachandran et al., 2017. "Searching for Activation Functions" (Swish).
        arXiv:1710.05941
    Shazeer, 2020. "GLU Variants Improve Transformer". arXiv:2002.05202
    Shazeer et al., 2017. "Outrageously Large Neural Networks: The
        Sparsely-Gated Mixture-of-Experts Layer". arXiv:1701.06538
    Fedus et al., 2021. "Switch Transformers". arXiv:2101.03961
    Jiang et al., 2024. "Mixtral of Experts". arXiv:2401.04088
    Geva et al., 2021. "Transformer Feed-Forward Layers Are Key-Value
        Memories". arXiv:2012.14913
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig

# =====================================================================
# ACTIVATION FUNCTION REGISTRY
# =====================================================================
# Maps the configuration string cfg.hidden_act to an activation module.
# The keys are the same names used by ACT2FN in Hugging Face, so that
# configurations are easy to compare with published models.
#
# WHY IS AN ACTIVATION NEEDED?
#
# Without a nonlinearity, two Linear layers collapse into a single one:
#
#     W2 @ (W1 @ x) = (W2 @ W1) @ x
#
# The intermediate dimension would then add parameters and computation
# but no expressive power. The activation is what allows the MLP to
# represent nonlinear functions.
#
# AVAILABLE ACTIVATIONS
#
# "relu" (Rectified Linear Unit):
#
#     ReLU(x)  = max(0, x)
#     ReLU'(x) = 1 if x > 0 else 0
#
#     Pros: extremely cheap, produces sparse activations, and does not
#           saturate for positive inputs.
#     Cons: the gradient is exactly zero for negative inputs, so a
#           neuron that always receives negative values stops learning
#           ("dying ReLU"). Not differentiable at 0.
#     Used by: the original Transformer (Vaswani et al., 2017).
#
# "gelu" (Gaussian Error Linear Unit):
#
#     GELU(x)  = x * Phi(x)
#     GELU'(x) = Phi(x) + x * phi(x)
#
#     Phi is the cumulative distribution of the standard normal N(0, 1)
#     and phi is its density. It can be read as a smooth ReLU: the input
#     is weighted by "how large it is compared with a Gaussian".
#
#     Pros: smooth, with a small non-zero gradient for moderately
#           negative inputs.
#     Cons: more expensive than ReLU.
#     Used by: BERT.
#
# "gelu_pytorch_tanh" (tanh approximation of GELU):
#
#     GELU(x) ~= 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
#
#     Pros: avoids computing the error function.
#     Cons: not numerically identical to the exact GELU, which matters
#           when loading pretrained weights: use the variant the model
#           was trained with.
#     Used by: GPT-2 (under the name "gelu_new").
#
# "silu" (Sigmoid Linear Unit, also called Swish):
#
#     SiLU(x)  = x * sigmoid(x)
#     SiLU'(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
#
#     Pros: smooth, cheap, and very close in shape to GELU.
#     Cons: more expensive than ReLU and does not produce exact zeros.
#     Used by: Llama, Mistral, and Qwen (inside SwiGLU).
#
# NOTE ABOUT SHARING INSTANCES:
#
# The values are module instances, so every MLP using "silu" shares the
# same object. This is safe because these activations have no parameters
# and no state. It would NOT be safe for an activation with learnable
# weights (for example nn.PReLU), since all layers would share them.
#
# An unsupported cfg.hidden_act raises a KeyError when the MLP is built.
ACT2FN = {
    "gelu": nn.GELU(),
    "gelu_pytorch_tanh": nn.GELU(approximate="tanh"),
    "silu": nn.SiLU(),
    "relu": nn.ReLU(),
}


def default_intermediate(cfg: ModelConfig) -> int:
    """
    Return the intermediate dimension d_ff of the MLP.

    Priority:

        1. cfg.intermediate_size, if it is not zero.
        2. 4 * C, for cfg.mlp_type == "mlp".
        3. About 8 * C / 3, rounded up to a multiple of 8, for every
           other type ("gated" and "moe").

    Why 4 * C?
    ----------
    It is the ratio chosen in the original Transformer (C = 512,
    d_ff = 2048) and kept by GPT-2 and BERT. It is an empirical choice,
    not a theoretical requirement. A wider inner layer gives the model
    more "pattern detectors", at the price of more parameters and
    computation.

    Why 8 * C / 3 for gated MLPs?
    -----------------------------
    A gated MLP has THREE matrices instead of two. To compare it fairly
    with a dense MLP, both should have the same number of parameters:

        dense:  2 * C * d_dense       with d_dense = 4 * C  ->  8 * C^2
        gated:  3 * C * d_gated

        3 * C * d_gated = 8 * C^2
        d_gated = 8 * C / 3 = (2 / 3) * 4 * C

    This is the sizing rule proposed by Shazeer (2020).

    Why round to a multiple of 8?
    -----------------------------
    8 * C / 3 is rarely a "nice" number. Dimensions that are multiples
    of 8 (or larger powers of two) make better use of GPU tensor cores
    and vectorized kernels. Llama uses the same idea with a multiple
    of 256.

    The expression (n + 7) // 8 * 8 rounds n up to the next multiple
    of 8 (and leaves it unchanged if it is already a multiple).

    Example with C = 128:

        int(8 * 128 / 3) = int(341.33) = 341
        (341 + 7) // 8 * 8            = 344

        dense: 2 * 128 * 512 = 131,072 parameters
        gated: 3 * 128 * 344 = 132,096 parameters  (almost equal)

    Note:
        The default depends on cfg.mlp_type, not on cfg.hidden_act.

    Args:
        cfg (ModelConfig): Model configuration.

    Returns:
        int: Intermediate dimension d_ff.
    """

    # An explicit value in the configuration always wins.
    # The default value 0 means "choose automatically".
    if cfg.intermediate_size:
        return cfg.intermediate_size

    # Dense MLP: the classic 4x expansion.
    if cfg.mlp_type == "mlp":
        return 4 * cfg.hidden_size

    # Gated MLP and MoE: 2/3 of the classic expansion, rounded up to a
    # multiple of 8.
    return (int(8 * cfg.hidden_size / 3) + 7) // 8 * 8


class LabMLP(nn.Module):
    """
    Dense two-layer feed-forward network (GPT-2 / original Transformer).

    Mathematical formulation
    ------------------------
        MLP(x) = W_down @ phi(W_up @ x + b_up) + b_down

    Where:
        W_up:    Up-projection matrix of shape (d_ff, C).
        W_down:  Down-projection matrix of shape (C, d_ff).
        phi:     Elementwise activation function.
        b:       Optional biases (cfg.mlp_bias, disabled by default).

    The three steps
    ---------------
        1. Expand:   C -> d_ff. Compute d_ff different "features" of
                     the token.
        2. Activate: keep or suppress each feature (nonlinearity).
        3. Contract: d_ff -> C. Combine the features and return to the
                     model dimension, so the result can be added to the
                     residual stream.

    Cost per token (without biases)
    -------------------------------
        Parameters:       2 * C * d_ff
        Multiply-adds:    2 * C * d_ff

        With d_ff = 4 * C this is 8 * C^2.

    Pros
    ----
        - Simple, well understood, and a good baseline.
        - Only two matrix multiplications, very efficient on GPUs.

    Cons
    ----
        - Every parameter is used for every token.
        - At equal parameter count, gated variants usually achieve
          better quality (Shazeer, 2020).

    Note:
        cfg.dropout is not applied inside this module.
    """

    def __init__(self, cfg: ModelConfig):
        """
        Create the two projections and select the activation.

        Args:
            cfg (ModelConfig): Uses hidden_size, intermediate_size,
                mlp_type, mlp_bias, and hidden_act.
        """
        # Required before registering parameters or submodules.
        super().__init__()

        # Inner dimension d_ff (see default_intermediate()).
        inter = default_intermediate(cfg)

        # Up-projection: C -> d_ff. Weight shape (d_ff, C).
        self.up_proj = nn.Linear(cfg.hidden_size, inter, bias=cfg.mlp_bias)

        # Down-projection: d_ff -> C. Weight shape (C, d_ff).
        self.down_proj = nn.Linear(inter, cfg.hidden_size, bias=cfg.mlp_bias)

        # Elementwise nonlinearity placed between both projections.
        self.act_fn = ACT2FN[cfg.hidden_act]

    def forward(self, x):
        """
        Apply the MLP to every token independently.

        Shape transformation:

            x                  (B, T, C)
            up_proj(x)         (B, T, d_ff)
            act_fn(...)        (B, T, d_ff)
            down_proj(...)     (B, T, C)

        nn.Linear operates on the last dimension only, so B and T are
        never mixed.

        Args:
            x (torch.Tensor): Hidden states of shape (B, T, C).

        Returns:
            torch.Tensor: Output of shape (B, T, C).
        """
        return self.down_proj(self.act_fn(self.up_proj(x)))


class LabGatedMLP(nn.Module):
    """
    Feed-forward network with a Gated Linear Unit (GLU).

    One branch (gate) decides how much of the other branch (up) passes
    through.

    Mathematical formulation
    ------------------------
        GatedMLP(x) = W_down @ ( phi(W_gate @ x) * (W_up @ x) )

    Where "*" is the ELEMENTWISE (Hadamard) product.

    For every inner channel i:

        h_i = phi(w_gate_i . x) * (w_up_i . x)

        - w_up_i . x      is the content of channel i (linear, no
                          activation).
        - phi(w_gate_i . x) is a multiplier computed from the same token
                          that amplifies, attenuates, or closes it.

    The GLU family
    --------------
    The name depends on the activation phi:

        sigmoid  ->  GLU      (Dauphin et al., 2017)
        ReLU     ->  ReGLU
        GELU     ->  GEGLU
        SiLU     ->  SwiGLU   (Llama, Mistral, Qwen)

    With the default cfg.hidden_act = "gelu" this module is a GEGLU.
    Set hidden_act = "silu" to get SwiGLU.

    Note that with SiLU, GELU, or ReLU the gate is not limited to the
    range [0, 1], unlike with a sigmoid. It is a general multiplier.

    Why does gating help?
    ---------------------
    A dense MLP applies a fixed nonlinearity to each feature:

        h_i = phi(w_i . x)

    A gated MLP multiplies two learned functions of x, so each channel
    can express interactions between two different directions of the
    input (a second-order, "multiplicative" interaction).

    In addition, one branch is linear, so gradients have a path that is
    not squashed by the activation:

        dh_i / d(up_i)   = phi(gate_i)
        dh_i / d(gate_i) = phi'(gate_i) * up_i

    These are plausible reasons. The evidence for GLU variants is mainly
    empirical: Shazeer (2020) reports better results on the T5 setup and
    states that no theoretical explanation is offered.

    Cost per token (without biases)
    -------------------------------
        Parameters:       3 * C * d_ff
        Multiply-adds:    3 * C * d_ff

        With d_ff = 8 * C / 3 this is 8 * C^2, the same as a dense MLP
        with d_ff = 4 * C.

    Pros
    ----
        - Usually better quality at equal parameters and compute.
        - Standard choice in most modern open LLMs.

    Cons
    ----
        - Three matrices and an extra elementwise product.
        - Narrower inner layer at equal parameter count.
        - More activation memory: two (B, T, d_ff) branches are alive
          at the same time.

    Note:
        cfg.dropout is not applied inside this module.
    """

    def __init__(self, cfg: ModelConfig, intermediate_size: int | None = None):
        """
        Create the three projections and select the gate activation.

        Args:
            cfg (ModelConfig): Uses hidden_size, intermediate_size,
                mlp_type, mlp_bias, and hidden_act.

            intermediate_size (int | None): Overrides d_ff. LabSparseMoE
                uses it to build smaller experts. If None (or 0),
                default_intermediate(cfg) is used.
        """
        super().__init__()

        inter = intermediate_size or default_intermediate(cfg)

        # The layer names (gate_proj, up_proj, down_proj) are the same
        # ones used by Llama and Qwen2 in Hugging Face.

        # Gate branch: C -> d_ff. Goes through the activation.
        self.gate_proj = nn.Linear(cfg.hidden_size, inter, bias=cfg.mlp_bias)

        # Content branch: C -> d_ff. Stays linear.
        self.up_proj = nn.Linear(cfg.hidden_size, inter, bias=cfg.mlp_bias)

        # Output projection: d_ff -> C.
        self.down_proj = nn.Linear(inter, cfg.hidden_size, bias=cfg.mlp_bias)

        self.act_fn = ACT2FN[cfg.hidden_act]

    def forward(self, x):
        """
        Apply the gated MLP to every token independently.

        Shape transformation:

            x                           (..., C)
            act_fn(gate_proj(x))        (..., d_ff)
            up_proj(x)                  (..., d_ff)
            elementwise product         (..., d_ff)
            down_proj(...)              (..., C)

        The input is normally (B, T, C). Inside the MoE it is
        (num_selected_tokens, C), which works because only the last
        dimension is used.

        Args:
            x (torch.Tensor): Hidden states of shape (..., C).

        Returns:
            torch.Tensor: Output of shape (..., C).
        """
        # Only the gate branch is activated; "*" is elementwise.
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class LabSparseMoE(nn.Module):
    """
    Sparse Mixture of Experts (MoE) with top-k routing.

    Instead of one MLP, the layer holds E independent MLPs ("experts")
    and a small linear "router". Each token is processed by only k of
    the E experts.

    The module names (gate, experts) follow Qwen2-MoE. Here "gate" is
    the router and has nothing to do with the gate_proj of a gated MLP.

    Mathematical formulation
    ------------------------
    For each token x (a vector of size C):

        1. Router probabilities over the E experts:

               p = softmax(W_router @ x)

        2. Keep the k most probable experts:

               S = top_k(p)

        3. Renormalize their probabilities so they sum to 1:

               w_i = p_i / sum_{j in S} p_j        for i in S

        4. Weighted sum of the selected experts:

               y = sum_{i in S} w_i * expert_i(x)

    Why use MoE?
    ------------
    It separates the number of PARAMETERS from the COMPUTE per token.
    The model can store much more knowledge, while each token only pays
    for k experts.

    Sizing
    ------
    By default each expert has:

        d_expert = d_ff // k        (at least 8)

    so the k active experts together cost about the same as one dense
    gated MLP:

        active:  k * 3 * C * d_expert  ~=  3 * C * d_ff
        total:   E * 3 * C * d_expert  ~=  (E / k) * 3 * C * d_ff
        router:  C * E                     (very small)

    Example with C = 128, E = 4, k = 2, d_ff = 344:

        d_expert        = 172
        one expert      = 3 * 128 * 172   =  66,048 parameters
        active per token= 2 * 66,048      = 132,096
        total experts   = 4 * 66,048      = 264,192
        router          = 128 * 4         =     512

    This allows a comparison with a dense model at equal compute, with
    E / k times more total parameters.

    Load balancing
    --------------
    Routers tend to collapse: a few experts receive almost all tokens,
    they train more, and therefore get chosen even more. The remaining
    experts are wasted.

    To fight this, an auxiliary loss is computed (Switch Transformer):

        f_e = fraction of routing decisions assigned to expert e
        P_e = mean router probability of expert e over all tokens

        aux = E * sum_e f_e * P_e

    Properties:

        - Uniform routing (f_e = P_e = 1/E):
              aux = E * E * (1/E * 1/E) = 1
        - It grows when the same experts concentrate both the tokens
          and the probability mass.
        - 1 is NOT a strict lower bound: f and P are different
          statistics, and when they disagree slightly the value can be
          a little below 1 (for example 0.99 at initialization).
        - In this top-k version f_e <= 1/k (a token cannot select the
          same expert twice), so the maximum value is E / k.
        - If k == E every expert is always used and aux is always 1.

    Gradient:
        f_e comes from a hard top-k choice, so it has no gradient. The
        gradient flows only through P_e:

            d aux / d P_e = E * f_e

        which lowers the probability of overloaded experts in
        proportion to their load.

    How to use the auxiliary loss
    -----------------------------
    This module only STORES it. The training loop must add it:

        loss = cross_entropy + cfg.router_aux_loss_coef * aux

    where aux is collected from the MoE layers (for example, their
    average). The coefficient is small (0.01 by default): too small
    allows collapse, too large forces uniform routing and damages
    specialization.

    Caveat:
        If the same layer is executed several times in one forward pass
        (cfg.num_loops > 1), aux_loss and last_load keep only the values
        of the last execution.

    Pros
    ----
        - Much more capacity for about the same compute per token.
        - Experts can specialize.
        - Scales well: experts can be distributed across GPUs.

    Cons
    ----
        - All E experts must be kept in memory.
        - Needs load balancing and is harder to train and debug.
        - Top-k selection is not differentiable.
        - Dynamic token dispatch is less efficient than one dense
          matrix product and is unfriendly to torch.compile.

    Limitations of this implementation
    ----------------------------------
        - It loops over the experts in Python: clear, but slow when E
          is large.
        - The experts are always LabGatedMLP.
        - With k == 1, the renormalized weight is always p/p = 1, so the
          task loss sends NO gradient to the router. The router is then
          trained only by the auxiliary loss. Switch Transformer (k = 1)
          avoids this by multiplying by the original probability,
          without renormalizing.
    """

    def __init__(self, cfg: ModelConfig):
        """
        Create the router and the experts.

        Args:
            cfg (ModelConfig): Uses hidden_size, num_local_experts (E),
                num_experts_per_tok (k), moe_intermediate_size,
                mlp_bias, and hidden_act.

        Raises:
            AssertionError: If k is greater than E.
        """
        super().__init__()

        # E: total number of experts. k: experts used by each token.
        self.E, self.k = cfg.num_local_experts, cfg.num_experts_per_tok
        assert self.k <= self.E

        # Inner dimension of EACH expert.
        #
        # cfg.moe_intermediate_size wins if it is not zero. Otherwise the
        # dense size is split among the k active experts, so the compute
        # per token stays close to a dense MLP. max(8, ...) avoids
        # degenerate experts in very small toy configurations.
        inter = cfg.moe_intermediate_size or max(8, default_intermediate(cfg) // self.k)

        # Router: one score per expert, W_router of shape (E, C).
        # It has no bias, following Mixtral and Qwen2-MoE.
        self.gate = nn.Linear(cfg.hidden_size, self.E, bias=False)

        # E experts with identical architecture and independent weights.
        #
        # nn.ModuleList (instead of a plain Python list) registers them,
        # so their parameters are visible to the optimizer, to
        # model.to(device), and to the state_dict.
        self.experts = nn.ModuleList([LabGatedMLP(cfg, inter) for _ in range(self.E)])

        # Balancing loss of the last forward pass. It is a plain
        # attribute, not a parameter or buffer: it stays on the CPU until
        # the first forward overwrites it.
        self.aux_loss = torch.tensor(0.0)

        # Fraction of tokens per expert in the last forward pass. Meant
        # for plots and diagnostics, to detect router collapse.
        self.last_load = torch.zeros(self.E)

    def forward(self, x):
        """
        Route every token to k experts and combine their outputs.

        Steps:

            1. Flatten (B, T, C) into (N, C): tokens are independent.
            2. Compute router probabilities.
            3. Select the top-k experts and renormalize their weights.
            4. Run each expert only on the tokens that selected it.
            5. Compute the balancing loss and load statistics.
            6. Restore the (B, T, C) shape.

        Args:
            x (torch.Tensor): Hidden states of shape (B, T, C).

        Returns:
            torch.Tensor: Output of shape (B, T, C).

        Side effects:
            Updates self.aux_loss and self.last_load.
        """
        B, T, C = x.shape

        # -----------------------------------------------------
        # FLATTEN THE TOKENS
        # -----------------------------------------------------
        #
        # The MLP is position-wise, so the distinction between batch and
        # sequence is irrelevant here. Treat the input as N independent
        # tokens: (B, T, C) -> (N, C).
        flat = x.reshape(-1, C)  # (N, C)

        # -----------------------------------------------------
        # ROUTER PROBABILITIES
        # -----------------------------------------------------
        #
        #     logits = flat @ W_router^T                  (N, E)
        #     probs_ne = exp(logits_ne) / sum_e' exp(logits_ne')
        #
        # .float() computes the softmax in FP32 for numerical stability,
        # even when the model runs in BF16 or FP16.
        probs = F.softmax(self.gate(flat).float(), dim=-1)  # (N, E)

        # -----------------------------------------------------
        # TOP-K SELECTION
        # -----------------------------------------------------
        #
        #     top_p: the k largest probabilities of each token.
        #     top_i: the indices of the corresponding experts.
        #
        # The indices are discrete, so no gradient flows through the
        # choice itself. Gradient flows through the probability values.
        top_p, top_i = probs.topk(self.k, dim=-1)  # (N, k)

        # Renormalize the k weights so that they sum to 1. This keeps the
        # output scale independent of how much probability mass was
        # assigned to the experts that were not selected.
        #
        # .to(x.dtype) returns from FP32 to the model dtype.
        top_p = (top_p / top_p.sum(-1, keepdim=True)).to(x.dtype)

        # -----------------------------------------------------
        # DISPATCH TOKENS TO THE EXPERTS
        # -----------------------------------------------------
        #
        # Accumulator for the weighted expert outputs, initially zero.
        out = torch.zeros_like(flat)  # (N, C)

        # Loop over EXPERTS (not over tokens), so that each expert
        # processes all of its tokens in one batched operation.
        for e, expert in enumerate(self.experts):
            # (top_i == e) is an (N, k) boolean matrix. nonzero() returns
            # the coordinates of its True values:
            #
            #     rows: which tokens selected expert e.
            #     slot: in which of their k positions it appears, needed
            #           to read the matching weight from top_p.
            #
            # Example with N = 3, E = 4, k = 2:
            #
            #     top_i = [[2, 0],
            #              [1, 2],
            #              [0, 3]]
            #
            #     For e = 2:  rows = [0, 1],  slot = [0, 1]
            rows, slot = (top_i == e).nonzero(as_tuple=True)

            # Skip experts that received no tokens. Such an expert gets
            # no gradient in this step.
            if rows.numel():
                # flat[rows]:              (n_e, C)   tokens of expert e
                # expert(flat[rows]):      (n_e, C)
                # top_p[rows, slot, None]: (n_e, 1)   broadcast over C
                #
                # index_add_ adds each result to its original row:
                #
                #     out[rows[j]] += weight_j * expert(token_j)
                #
                # After the loop every row has received k contributions.
                out.index_add_(0, rows, top_p[rows, slot, None] * expert(flat[rows]))

        # -----------------------------------------------------
        # LOAD BALANCING LOSS
        # -----------------------------------------------------
        #
        # one_hot(top_i) has shape (N, k, E). Summing over tokens and
        # slots counts how many times each expert was chosen. Dividing by
        # N * k gives the load fractions f_e, which sum to 1.
        #
        # For the example above: counts = [2, 1, 2, 1], so
        # f = [0.333, 0.167, 0.333, 0.167].
        load = F.one_hot(top_i, self.E).float().sum(dim=(0, 1)) / top_i.numel()

        # aux = E * sum_e f_e * P_e, with P_e = probs.mean(dim=0).
        #
        # It uses the probabilities of ALL experts (not the renormalized
        # top-k ones), and its gradient reaches the router through P_e.
        self.aux_loss = self.E * (load * probs.mean(dim=0)).sum()

        # detach(): statistics only, without keeping the autograd graph.
        self.last_load = load.detach()

        # -----------------------------------------------------
        # RESTORE THE ORIGINAL SHAPE
        # -----------------------------------------------------
        #
        #     (N, C) -> (B, T, C)
        return out.view(B, T, C)


# =====================================================================
# MLP IMPLEMENTATION REGISTRY
# =====================================================================
# Maps cfg.mlp_type to the class that implements it, in the same way as
# ATTENTION_CLASSES in attention.py.
#
# The values are classes, not instances, so the selected implementation
# is constructed only when make_mlp() is called.
#
# Advantages:
#     - The Transformer layer does not depend on a concrete MLP.
#     - Ablations only need a configuration change, for example:
#           --set model.mlp_type=moe
#     - New variants are added with one entry, as long as their
#       constructor accepts cfg.
MLP_CLASSES = {"mlp": LabMLP, "gated": LabGatedMLP, "moe": LabSparseMoE}


def make_mlp(cfg: ModelConfig) -> nn.Module:
    """
    Build the MLP selected by cfg.mlp_type.

    Usage:

        mlp = make_mlp(cfg)
        x = x + mlp(norm(x))     # x: (B, T, C)

    Args:
        cfg (ModelConfig): Model configuration.

    Returns:
        nn.Module: A LabMLP, LabGatedMLP, or LabSparseMoE instance.

    Raises:
        ValueError: If cfg.mlp_type is not registered.
    """
    # Fail early with a readable message instead of a bare KeyError.
    if cfg.mlp_type not in MLP_CLASSES:
        raise ValueError(
            f"Unknown mlp_type: {cfg.mlp_type}. Options: {list(MLP_CLASSES)}"
        )
    return MLP_CLASSES[cfg.mlp_type](cfg)
