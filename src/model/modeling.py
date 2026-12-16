"""
The complete model, with the standard Hugging Face (HF) structure:

    LabModel:         the Transformer (embeddings + decoder layers + norm).
    LabForCausalLM:   LabModel + lm_head, with the loss, parameter/compute
                      measures, optimizer setup and save/load.

Data flow
---------
    input_ids (B, T)
        |
        h = embed_tokens(input_ids)          (B, T, C)
        h = h + embed_positions(T, offset)   only learned / sinusoidal
        h = dropout(h)
        h = layers(h), repeated num_loops times
        h = norm(h)                          only with pre-norm
        |
    logits = lm_head(h)                      (B, T, V)

    B: batch size.        T: sequence length (tokens).
    C: hidden_size.       V: vocab_size.

logits[b, t] holds one unnormalized score per vocabulary token for the token
that comes AFTER position t. softmax(logits[b, t]) is the model's estimate of
p(token_{t+1} | token_0 ... token_t).

Why copy the HF names?
----------------------
The API is the HF one: model(input_ids, labels=...) returns an output with
.loss and .logits, and there are save_pretrained() / from_pretrained().

The attribute names (model, embed_tokens, layers, norm, lm_head) are those of
LlamaForCausalLM. PyTorch builds the state_dict keys from them, for example
"model.layers.0.self_attn.q_proj.weight". With a Llama-style config (rmsnorm,
gated MLP, rope) the keys match, so real Llama weights can be copied without
renaming.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .cache import KVCache
from .decoder_layer import LabDecoderLayer
from .mlp import LabSparseMoE
from .norm import make_norm
from .positional import make_absolute_pos


@dataclass
class CausalLMOutput:
    """
    What LabForCausalLM.forward() returns. The field names follow HF.

    Attributes:
        loss (torch.Tensor | None): Scalar training loss. None if no labels
            were given.

        logits (torch.Tensor): Unnormalized scores of shape (B, T, V).

        aux_loss (torch.Tensor | None): Load-balancing loss of the MoE layers.
            It is ALREADY included in loss; it is returned separately only so
            that it can be logged.
    """

    loss: torch.Tensor | None
    logits: torch.Tensor
    aux_loss: torch.Tensor | None = None


class LabModel(nn.Module):
    """
    The Transformer without the output head: token ids in, hidden states out.

        ids (B, T) --> embed_tokens --(+ positions)--> dropout
                   --> [ layer 0 -> layer 1 -> ... -> layer L-1 ] x num_loops
                   --> norm --> hidden states (B, T, C)

    Where does position information enter?
    --------------------------------------
    Attention alone does not know the order of the tokens. There are two ways
    to add it (see positional.py):

        - Absolute ("learned", "sinusoidal"): a vector per position is added
          HERE, once, before the first layer: h_t = E[id_t] + P[t].
        - Inside attention ("rope", "alibi"): nothing is added here; every
          layer handles the position itself, using the offset.

    Looped Transformer (cfg.num_loops > 1)
    --------------------------------------
    The same stack of L layers is applied num_loops times, as in the Universal
    Transformer (Dehghani et al., 2018, arXiv:1807.03819). The effective depth
    is L * num_loops, but the number of parameters stays that of L layers. The
    price is num_loops times more compute and KV cache.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        """
        Args:
            cfg (ModelConfig): Model configuration. This class reads
                vocab_size, hidden_size, dropout, num_hidden_layers,
                norm_position, num_loops and max_position_embeddings; the
                factories and the decoder layers read the rest.
        """
        super().__init__()

        self.cfg = cfg

        # Lookup table E of shape (V, C): row i is the vector of token i.
        # Looking up a row is equivalent to multiplying a one-hot vector by E,
        # but without doing the multiplication.
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)

        # Returns None for "rope", "alibi" and "none", which add nothing here.
        self.embed_positions = make_absolute_pos(cfg)

        # Dropout on the embeddings, as in GPT-2. Active only in training.
        self.dropout = nn.Dropout(cfg.dropout)

        # ModuleList (not a plain list) registers the layers, so that their
        # parameters reach the optimizer, .to(device) and the state_dict.
        self.layers = nn.ModuleList(
            [LabDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        )

        # With pre-norm, the residual stream is never normalized: every layer
        # only ADDS to it, so its scale grows with depth. One last norm brings
        # it back before the output head. With post-norm, the last layer
        # already ends in a norm, and Identity keeps forward() free of "if"s.
        self.norm = make_norm(cfg) if cfg.norm_position == "pre" else nn.Identity()

    def forward(self, input_ids, cache: KVCache | None = None):
        """
        Compute the final hidden state of every input token.

        Args:
            input_ids (torch.Tensor): Token ids of shape (B, T).

            cache (KVCache | None): Keys and values of the tokens already
                processed. None in training. It is modified in place.

        Returns:
            torch.Tensor: Hidden states of shape (B, T, C).

        Raises:
            ValueError: If the cached plus the new tokens exceed
                cfg.max_position_embeddings.
        """
        B, T = input_ids.shape

        # Absolute position of the first token of input_ids. During generation
        # with a cache only the NEW tokens are passed in, so their positions
        # start after the cached ones.
        offset = cache.seq_len if cache is not None else 0

        # The position tables (learned, sinusoidal, RoPE, ALiBi) are built
        # with max_position_embeddings entries. Fail here with a clear message
        # instead of with a shape error deep inside a layer.
        if offset + T > self.cfg.max_position_embeddings:
            raise ValueError(
                f"{offset + T} tokens > max_position_embeddings = {self.cfg.max_position_embeddings}"
            )

        h = self.embed_tokens(input_ids)  # (B, T, C)
        if self.embed_positions is not None:
            # (T, C) is broadcast over B: all sequences share the positions.
            h = h + self.embed_positions(T, offset)

        h = self.dropout(h)

        L = len(self.layers)
        for loop in range(self.cfg.num_loops):
            for i, layer in enumerate(self.layers):
                # One cache slot per (loop, layer) pair, not per layer: the
                # weights are shared between loops, but the input h is
                # different on each pass, so the keys and values are too.
                layer_cache = cache.layer(loop * L + i) if cache is not None else None
                h = layer(x=h, offset=offset, layer_cache=layer_cache)

        # Advance only after ALL layers ran, so that all of them saw the same
        # offset.
        if cache is not None:
            cache.seq_len += T

        return self.norm(h)


class LabForCausalLM(nn.Module):
    """
    LabModel plus the output head for next-token prediction. "Causal" means
    that position t only sees positions <= t.

        input_ids --> model --> hidden (B, T, C) --> lm_head --> logits (B, T, V)

    Weight tying (cfg.tie_word_embeddings)
    --------------------------------------
    embed_tokens maps token -> vector, with a matrix E of shape (V, C).
    lm_head maps vector -> one score per token, with a matrix of the same
    shape (V, C). Tying uses E for both:

        logits[b, t, v] = h[b, t] . E[v]

    that is, the score of token v is the dot product between the hidden state
    and the embedding of v. It saves V * C parameters (GPT-2 small:
    50257 * 768 = 38.6 million) and often helps small models (Press & Wolf,
    2017, arXiv:1608.05859). Large models usually keep the two apart.
    """

    def __init__(self, cfg: ModelConfig):
        """
        Args:
            cfg (ModelConfig): Model configuration. vocab_size must be set.

        Raises:
            AssertionError: If cfg.vocab_size is not positive.
        """
        super().__init__()

        # vocab_size = 0 is the config default, meaning "take it from the
        # meta.json of the dataset". It must be resolved before this point.
        assert (
            cfg.vocab_size > 0
        ), "Not defined vocab_size (It reads from meta.json of the dataset)"

        self.config = cfg  # Same attribute name as in HuggingFace
        self.model = LabModel(cfg)

        # No bias, as in GPT-2 and Llama.
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        # ------------------------------------------------------------------
        # INITIALIZATION (GPT-2 scheme)
        # ------------------------------------------------------------------
        # 1. Every Linear and Embedding weight ~ N(0, 0.02^2). apply() calls
        #    _init_weights on every submodule. The norms and the learned
        #    positions are initialized in their own classes.
        self.apply(self._init_weights)

        # 2. Smaller weights for the projections that WRITE into the residual
        #    stream (o_proj of attention, down_proj of the MLP or experts).
        #
        #    After L layers the stream is a sum with 2 * L such terms:
        #
        #        x_L = x_0 + attn_1 + mlp_1 + ... + attn_L + mlp_L
        #
        #    If the terms are roughly independent, their variances add:
        #
        #        Var(x_L) ~= Var(x_0) + 2 * L * sigma^2
        #
        #    so it grows with depth. Multiplying the std of those weights by
        #    1 / sqrt(2 * L) divides the variance of each term by 2 * L, and
        #    the whole sum stays of order sigma^2 for any depth.
        #
        #    L is num_hidden_layers; num_loops is not taken into account.
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.num_hidden_layers)
                )

        # 3. Tie the head to the embeddings: both attributes now point to the
        #    SAME Parameter, so there is one tensor and one gradient (the sum
        #    of the gradients from its two uses).
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @staticmethod
    def _init_weights(m):
        """
        Initialize one submodule (called through self.apply()).

        A std of 0.02 keeps the initial activations and logits small, so the
        model starts close to a uniform prediction over the vocabulary.
        """
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self, input_ids, labels=None, cache: KVCache | None = None
    ) -> CausalLMOutput:
        """
        Compute the logits and, if labels are given, the training loss.

        The labels follow the HF convention: they are a copy of input_ids, with
        -100 where nothing should be learned (e.g. padding). The "predict the
        next token" shift is done HERE, not in the data:

            input_ids:     A    B    C    D
            prediction at: A    B    C    (D has no target, dropped)
            target:        B    C    D    (A is never predicted, dropped)

        So one sequence of T tokens gives T - 1 training examples at once,
        which the causal mask makes valid: the prediction at position t cannot
        see the tokens after t.

        The loss is the cross-entropy, averaged over the N targets:

            L = -(1/N) * sum_t log softmax(logits_t)[token_{t+1}]

        It is the mean negative log-probability given to the correct token, and
        exp(L) is the perplexity. An untrained model is close to uniform, so it
        should start near L = ln(V): with V = 65, ln(65) = 4.17. A very
        different initial value points to a bug.

        Args:
            input_ids (torch.Tensor): Token ids of shape (B, T).
            labels (torch.Tensor | None): Targets of shape (B, T), not shifted.
            cache (KVCache | None): KV cache, only for generation.

        Returns:
            CausalLMOutput: loss (or None), logits (B, T, V), aux_loss (or None).
        """
        logits = self.lm_head(self.model(input_ids, cache))
        loss = aux = None

        if labels is not None:
            # cross_entropy expects (N, V) logits and (N,) targets, with
            # N = B * (T - 1). reshape() is used because the slices are not
            # contiguous in memory. .float() computes the softmax in FP32,
            # which is safer when the model runs in BF16 or FP16.
            shift_logits = (
                logits[:, :-1].reshape(-1, logits.size(-1)).float()
            )  # Position t...
            shift_labels = labels[:, 1:].reshape(-1)  # ... predicts t+1

            # Targets equal to -100 are left out of the sum and of N.
            loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)

            # MoE: each layer stored its balancing loss during the forward
            # (see mlp.py). Average them and add them with a small weight:
            #
            #     loss = cross_entropy + router_aux_loss_coef * aux
            #
            # Only in training, so that the validation loss stays comparable
            # with the one of dense models.
            if self.config.mlp_type == "moe" and self.training:
                aux = torch.stack(
                    [m.aux_loss for m in self.modules() if isinstance(m, LabSparseMoE)]
                ).mean()
                loss = loss + self.config.router_aux_loss_coef * aux

        return CausalLMOutput(loss=loss, logits=logits, aux_loss=aux)

    # ==========================
    # MEASURES
    # ==========================
    def num_parameters(self, exclude_embeddings: bool = False) -> int:
        """
        Count the parameters of the model.

        Args:
            exclude_embeddings (bool): Leave out the token table, the position
                table (if any) and the output head, to keep only the layers
                and the final norm.

        Returns:
            int: Number of parameters.
        """
        # parameters() yields each tensor once, so tied weights count once.
        n = sum(p.numel() for p in self.parameters())
        if exclude_embeddings:
            n -= self.model.embed_tokens.weight.numel()
            if self.model.embed_positions is not None:
                n -= sum(p.numel() for p in self.model.embed_positions.parameters())

            # A tied head was already removed with the token table above.
            if not self.config.tie_word_embeddings:
                n -= self.lm_head.weight.numel()
        return n

    def num_active_parameters(self) -> int:
        """
        Count the parameters that ONE token actually uses.

        It only differs from the total with MoE. There, each token goes through
        k of the E experts of a layer, so for every MoE layer:

            active = total - (E - k) * parameters_of_one_expert

        All experts have the same size, and the router is always used. This
        separates capacity (total) from compute per token (active).
        """
        n = self.num_parameters()
        for m in self.modules():
            if isinstance(m, LabSparseMoE):
                n -= sum(p.numel() for p in m.experts[0].parameters()) * (m.E - m.k)

        return n

    def kv_cache_bytes_per_token(self, bytes_per_value: int = 2) -> int:
        """
        KV cache memory needed for each token of one sequence. This is the
        number that MQA, GQA and MLA try to reduce (see attention.py).

            bytes = values_per_layer * num_hidden_layers * num_loops
                    * bytes_per_value

        where values_per_layer is 2 * Hkv * head_dim for MHA/GQA/MQA, and the
        latent plus rotary dimensions for MLA. num_loops appears because every
        pass stores its own cache (see LabModel.forward).

        Args:
            bytes_per_value (int): 2 for BF16/FP16 (default), 4 for FP32.

        Returns:
            int: Bytes per token. Multiply by sequence length and batch size
                to get the total.
        """
        per_layer = self.model.layers[0].self_attn.kv_cache_dims_per_token()
        return (
            per_layer
            * self.config.num_hidden_layers
            * self.config.num_loops
            * bytes_per_value
        )

    def flops_per_token(self) -> float:
        """
        Estimate the floating point operations needed to TRAIN on one token,
        with the formula of PaLM (Chowdhery et al., 2022, arXiv:2204.02311,
        appendix B):

            FLOPs = 6 * N  +  12 * L * H * Q * T

        6 * N: the matrix multiplications with weights.
            In the forward pass each parameter takes part in one multiply and
            one add: 2 * N. The backward pass needs two such products (the
            gradient for the input and the one for the weights): 4 * N.

        12 * L * H * Q * T: attention, whose matrix products between
            activations have no weights. Per layer and per token, Q @ K^T
            costs 2 * H * Q * T and weights @ V another 2 * H * Q * T. That is
            4 * H * Q * T forward, and three times that with the backward pass.

            L: layers.  H: heads.  Q: head size.  T: context length.
            H * Q = hidden_size.

        Multiplying this by the training tokens per second and dividing by the
        peak FLOP/s of the GPU gives the MFU (Model FLOPs Utilization).

        It is an ESTIMATE:
            - The embedding lookup is not a multiplication, so its parameters
              are subtracted. With tied weights this also drops the lm_head
              multiplication, which does happen.
            - T is taken as max_position_embeddings.
            - With num_loops > 1 all of N is multiplied by num_loops,
              including the few parts that run only once.
            - With MLA the head sizes differ, so the attention term is rough.

        Returns:
            float: FLOPs per token.
        """
        c = self.config
        # N: only the parameters used by a token (matters for MoE), times the
        # number of passes over the layers.
        n = (
            self.num_active_parameters() - self.model.embed_tokens.weight.numel()
        ) * c.num_loops
        return (
            6 * n
            + 12
            * c.num_hidden_layers
            * c.num_loops
            * c.hidden_size
            * c.max_position_embeddings
        )

    # ==========================
    # TRAINING
    # ==========================
    def configure_optimizer(
        self, weight_decay, lr, betas, device_type
    ) -> torch.optim.AdamW:
        """
        Build the AdamW optimizer with two parameter groups.

        AdamW (Loshchilov & Hutter, 2017, arXiv:1711.05101) applies the weight
        decay directly to the weight, apart from the Adam step:

            theta = theta - lr * adam_step - lr * weight_decay * theta

        With plain L2 regularization the decay would go through the gradient,
        and Adam would rescale it differently for every parameter.

        Which tensors are decayed?
            dim >= 2: linear and embedding matrices. Pulling them towards 0
                      limits how large the weights grow (regularization).
            dim <  2: norm gains and biases. A norm gain starts at 1 and is
                      meant to stay around that scale, so pulling it to 0 is
                      harmful; these few values add little to overfitting.

        Args:
            weight_decay (float): Decay coefficient of the matrices.
            lr (float): Learning rate.
            betas (tuple[float, float]): Adam moment coefficients.
            device_type (str): "cuda" enables the fused implementation, which
                updates the tensors in fused GPU kernels and is faster.

        Returns:
            torch.optim.AdamW: The optimizer.
        """
        params = [p for p in self.parameters() if p.requires_grad]
        groups = [
            {
                "params": [p for p in params if p.dim() >= 2],
                "weight_decay": weight_decay,
            },
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
        ]

        return torch.optim.AdamW(
            groups, lr=lr, betas=betas, fused=device_type == "cuda"
        )

    # ==========================
    # SAVE / LOAD (HF layout)
    # ==========================
    def save_pretrained(self, save_directory: str | Path) -> None:
        """
        Write config.json + model.safetensors, the layout used by HF.

        Why safetensors instead of torch.save? torch.save uses pickle, and
        loading an untrusted pickle can execute arbitrary code. A safetensors
        file holds only tensors and their metadata, and it loads fast.

        save_model (not save_file) is used because it handles shared tensors:
        tied weights are stored once.

        Args:
            save_directory (str | Path): Created if it does not exist.
        """
        from safetensors.torch import save_model

        d = Path(save_directory)
        d.mkdir(parents=True, exist_ok=True)
        self.config.save_json(d / "config.json")
        save_model(self, str(d / "model.safetensors"))

    @classmethod
    def from_pretrained(
        cls, directory: str | Path, device: str = "cpu"
    ) -> LabForCausalLM:
        """
        Rebuild a model saved with save_pretrained().

        The architecture is created from config.json (with random weights) and
        then the saved weights overwrite them. The config.json must be one of
        this project: a Hugging Face one has other fields and is rejected.

        Args:
            directory (str | Path): Folder with the two files.
            device (str): Device where the model is loaded.

        Returns:
            LabForCausalLM: The model, in training mode (PyTorch's default).
                Call .eval() before evaluating or generating.
        """
        from safetensors.torch import load_model

        d = Path(directory)
        model = cls(ModelConfig.from_json(d / "config.json"))
        load_model(model, str(d / "model.safetensors"), device=device)
        return model.to(device)

    # ==========================
    # GENERATION
    # ==========================
    @torch.no_grad()  # No gradients at inference: less memory, faster
    def generate(self, input_ids, max_new_tokens: int, **kwargs):
        """
        HF-style shortcut to src/infer/generation.py.

        NOTE: generation.py is still a placeholder, so this does not work yet.
        """
        # Imported here, when it is needed, so that the model package does not
        # depend on the inference code at import time (no circular imports).
        from ..infer.generation import generate

        return generate(self, input_ids, max_new_tokens, **kwargs)
