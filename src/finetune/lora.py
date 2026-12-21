"""LoRA (low-rank adaptation), written by hand to understand what PEFT does.

Paper: Hu et al., 2021 (arXiv:2106.09685). The step-by-step version with figures
and a measured experiment is the "Fine-tuning" chapter of
study_materials/explanation.pdf.

WHY NOT JUST TRAIN THE WHOLE MODEL
----------------------------------
Fine-tuning means: take a trained model and train it a bit more, on the data of
one task. Training ALL the weights costs, for every weight:

    the weight itself + its gradient + the two moments of AdamW

that is four numbers, and at the end you have a complete new copy of the model
for every task.

THE IDEA
--------
Keep the trained matrix W frozen and learn only a CORRECTION that is added to
it. The correction is not a full matrix: it is the product of two thin ones.

    W' = W + (alpha / r) · B @ A

    W   (out, in)   frozen, from pretraining
    A   (r,   in)   trained: asks r "questions" about the input
    B   (out, r)    trained: says what to add to the output for each answer
    r               the rank, a small number such as 8

Because matrix multiplication distributes over the sum, W' never has to be
built while training:

    y = x Wᵀ + (alpha / r) · (x Aᵀ) Bᵀ

Worked example, in=4, out=3, r=1, alpha=2 (so alpha / r = 2):

    A = [1, 1, 0, -1]        B = [1, 0, -0.5]ᵀ        x = [1, 2, 0, 1]

    A x            = 1 + 2 + 0 - 1 = 2        one number: r of them in general
    B (A x)        = [2, 0, -1]               back to `out` numbers
    scaled by 2    = [4, 0, -2]               this is added to W x

It is the same as adding the full 3x4 matrix 2 · B @ A to W, but 7 numbers are
stored (4 in A, 3 in B) instead of 12.

WHY IT WORKS
------------
1.  B @ A has rank at most r: whatever the input, its output is a mix of the r
    columns of B. So LoRA can only make "simple" changes to W.
2.  Adapting an already trained model to a task is often a simple change: the
    paper shows that a very small r is enough for many tasks. That is an
    observation, not a theorem. Measure it on your task.
3.  Far fewer numbers to train: r · (in + out) instead of in · out. For a
    4096 x 4096 layer with r = 8 that is 65 536 instead of 16 777 216, or 256
    times fewer.

    Pros: little memory for gradients and optimizer; a task is a small set of
          A and B; after merging, inference costs nothing extra.
    Cons: cannot make high-rank changes; rank, alpha and the target layers are
          new choices to make; unmerged, every wrapped layer does two extra
          matrix products.

LIMITS OF THIS IMPLEMENTATION
-----------------------------
-   A and B are created on the CPU, in fp32. Call apply_lora BEFORE
    model.to(device). With a bf16 base, run the forward under autocast,
    otherwise the dtypes of x and A do not match.
-   Only nn.Linear is wrapped. A QuantLinear (src/quant) is not an nn.Linear,
    so LoRA on a quantized model (the QLoRA idea) is not supported.
-   There is no function to save or load only A and B.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    """An nn.Linear that is frozen, plus a small trainable correction B @ A."""

    def __init__(
        self,
        base: nn.Linear,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
    ) -> None:
        super().__init__()

        # The original layer is kept inside, not copied: W and b are the same
        # tensors the model already had. In the state_dict they are now called
        # "<name>.base.weight" and "<name>.base.bias".
        self.base = base
        # Freeze W: no gradient is computed for it, and the optimizer (which
        # takes only parameters with requires_grad) never touches it.
        self.base.weight.requires_grad_(False)

        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        # r: how many directions the correction can use (its maximum rank).
        # scaling = alpha / r: a fixed number (not trained) that multiplies
        # the correction. Dividing by r keeps the size of the update more
        # similar when you change r, so other settings need less retuning.
        self.r, self.scaling = r, lora_alpha / r

        # A: (r, in). Each of its r rows is compared (dot product) with the
        # input, so A reduces `in` numbers to r numbers. torch.empty only
        # reserves memory: the values are filled by the init below.
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        # B: (out, r). It turns those r numbers into `out` numbers.
        # B starts at ZERO, so B @ A = 0 and the model behaves exactly as
        # before the first training step.
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, r)
        )  # Zero: starts without changing stuff

        # A must NOT be zero too. The gradients are
        #     dL/dB = (dL/dy) (A x)ᵀ        dL/dA = Bᵀ (dL/dy) xᵀ
        # (times the scaling). With A = 0 and B = 0 both are zero forever:
        # nothing would learn. With random A, B gets a gradient at once, and A
        # gets one as soon as B has moved.
        # This init (the one PEFT uses) draws A uniformly from
        # [-1/sqrt(in), +1/sqrt(in)].
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # Same as PEFT
        # Dropout only on the input of the correction. The frozen path sees
        # the clean x.
        self.dropout = nn.Dropout(lora_dropout)

    def forward(self, x):
        """y = base(x) + scaling · (x Aᵀ) Bᵀ, with x of shape (..., in)."""
        # The brackets matter for the cost, not for the result. Python
        # evaluates @ from left to right:
        #     x @ A.T        (..., r)     in · r   multiplications per token
        #     ... @ B.T      (..., out)   r · out  multiplications per token
        # Building the matrix A.T @ B.T first would cost in · out per token
        # again (plus in · r · out to build it).
        return (
            self.base(x)
            + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scaling
        )

    def merged(self) -> nn.Linear:
        """W' = W + scaling · B @ A: a normal Linear, no extra inference cost.

        The two paths of forward() are added once, into one matrix:
            x Wᵀ + s · x Aᵀ Bᵀ  =  x (W + s · B A)ᵀ
        The result is the same up to rounding (and without dropout).
        """
        # A new plain layer of the same shape. Its random initial weights are
        # replaced right below.
        lin = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
        )
        # (out, r) @ (r, in) = (out, in): the same shape as W, so it can be
        # added. .to(dtype) keeps the precision of the original weight.
        lin.weight.data = self.base.weight.data + self.scaling * (
            self.lora_B @ self.lora_A
        ).to(self.base.weight.dtype)

        # LoRA does not change the bias. clone() so that the two layers do not
        # share memory.
        if self.base.bias is not None:
            lin.bias.data = self.base.bias.data.clone()

        # Note: this is a NEW layer, so its requires_grad is True again. It is
        # meant for export and inference, not to keep training with LoRA.
        return lin


def apply_lora(
    model: nn.Module,
    target_modules=("q_proj", "v_proj"),
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
) -> nn.Module:
    """Freeze the whole model and wrap with LoRA the Linears in target_modules.

    The name must match exactly the last part of the module path: "q_proj"
    matches "model.layers.0.self_attn.q_proj". The default, q_proj and v_proj,
    is the usual choice of PEFT for Llama models. The model is changed in
    place and also returned.
    """
    # First freeze everything: embeddings, norms, output head and all the
    # matrices. After this, only the A and B added below are trainable.
    for p in model.parameters():
        p.requires_grad_(False)
    # A module can only replace its DIRECT children, so we visit every module
    # and look at its children. list(...) takes a snapshot first, because the
    # loop changes the tree that it is walking.
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            # isinstance also prevents wrapping twice: a LoRALinear is not an
            # nn.Linear, and the Linear inside it is called "base".
            if isinstance(child, nn.Linear) and name in target_modules:
                # setattr puts the wrapper under the same name, so the parent
                # calls it exactly as before.
                setattr(module, name, LoRALinear(child, r, lora_alpha, lora_dropout))
    return model


def merge_lora(model: nn.Module) -> nn.Module:
    """Change every LoRALinear into its fused Linear (for export and inference)."""
    # The same tree walk as apply_lora, in the opposite direction. Afterwards
    # the state_dict has the original key names again.
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merged())
    return model


def count_trainable(model: nn.Module) -> tuple[int, int]:
    """(trainable, total) number of parameter values. numel() counts the values.

    A weight shared by two modules (weight tying) is counted only once.
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())
