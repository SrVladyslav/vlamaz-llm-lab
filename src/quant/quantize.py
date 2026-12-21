"""Weight quantization (weight-only), written by hand to understand bitsandbytes/GPTQ/GGUF.

The step-by-step version with figures is the "Quantization" chapter of
study_materials/explanation.pdf.

WHY QUANTIZE
------------
A model is mostly big weight matrices. In bf16 every weight takes 2 bytes, so
8 billion weights need 16 GB. This costs twice:

    memory      the weights must fit on the GPU,
    bandwidth   when generating one token at a time, every weight is read from
                memory once per token. The GPU usually waits for the memory,
                not for the arithmetic (decode is "memory-bound").

Fewer bits per weight reduces both.

THE IDEA
--------
Keep a small integer per weight plus one shared float "scale" per block of
weights, and multiply them back together ("dequantize") when needed:

    s = max|W| / q_max            the size of one integer step
    q = round(W / s)              the integer that is stored
    W ≈ q · s                     what is used

q_max is the largest integer we allow: 127 for int8, 7 for int4.

Worked example, one row with int4 (q_max = 7):

    w      = [ 0.50, -0.20,  0.10,  0.03]
    s      = 0.50 / 7 = 0.0714
    w / s  = [ 7.00, -2.80,  1.40,  0.42]
    q      = [    7,    -3,     1,     0]     stored, 4 bits each
    q · s  = [ 0.500, -0.214,  0.071,  0.000]
    error  = [ 0.000,  0.014,  0.029,  0.030]  never above s / 2 = 0.036

WHY IT WORKS
------------
1.  Rounding moves a value by at most half a step, so every weight is off by
    at most s / 2. More bits -> more steps -> smaller s -> smaller error. One
    extra bit roughly halves the error.
2.  A neuron's output is a sum of many products, y = Σ x_i w_i. The rounding
    errors have both signs and partly cancel. If they are independent and
    uniform in [-s/2, s/2], each has variance s² / 12 and the output error is
    about s · |x| / sqrt(12).
3.  Trained networks tolerate small noise in their weights. How much is an
    empirical question: measure the loss, do not assume.

TWO LAYOUTS
-----------
    int8 per channel   one scale per output row (each row is one output neuron).
    int4 per group     one scale every `group_size` input weights.

The scale is set by the largest value it covers. A single large weight ("an
outlier") makes the step coarse for all its neighbours. int4 has only 15
levels, so it feels this much more than int8: small groups keep an outlier's
damage local. Price: more scales to store, 16 / group_size extra bits per
weight (fp16 scales).

WEIGHT-ONLY
-----------
Only the weights are integers. Activations (the data flowing through) stay in
bf16/fp32, and so does the multiplication. It saves memory and, in real
kernels, bandwidth; it saves no FLOPs.

    Pros: needs no calibration data; simple; activations, which have large
          outliers in LLMs, are not touched.
    Cons: the arithmetic is still floating point.

HOW THE REAL METHODS DIFFER
---------------------------
    LLM.int8      int8 weights AND activations; the few activation columns
                  with outliers are computed in fp16.
    GPTQ          rounds one column at a time and adjusts the weights not yet
                  rounded to compensate, using calibration data.
    AWQ           uses activations to find the important input channels and
                  rescales them before rounding.
    GGUF (Q4_0)   the llama.cpp file format: int4 in groups of 32.
    NF4 (QLoRA)   16 levels that are NOT equally spaced: dense near zero,
                  where most weights are. Left as an exercise.

Here the rounding is the simplest possible one: to the nearest level.

Simplification: int4 is stored in int8 (1 value per byte). Packing 2 per byte
is an exercise; model_size_bytes() already counts 0.5 bytes per 4-bit weight.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def quantize_weight(w: torch.Tensor, bits: int = 8, group_size: int | None = None):
    """Turn a float weight matrix into small integers plus scales.

    "Symmetric" quantization: the integer 0 means exactly 0.0 and the range is
    the same on both sides, [-q_max, q_max]. The alternative ("affine") also
    stores a zero-point to shift the range; it helps when the values are all on
    one side (e.g. after a ReLU). Weights are roughly centred on 0, so the
    shift would add storage and arithmetic for almost nothing.

    Args:
        w (torch.Tensor): Float weights, shape (out, in).
        bits (int): 8 or 4. Not validated: more than 8 does not fit in int8,
            and 1 would give q_max = 0.
        group_size (int | None): Number of neighbouring input weights that
            share one scale. None = the whole row. If `in` is not a multiple of
            it, the last group of each row is shorter.

    Returns:
        (q, scales):
            q       int8 tensor, shape (out, in).
            scales  float tensor, shape (out, n_groups), with
                    n_groups = ceil(in / group_size).
    """
    # Largest positive integer with this many bits. One bit is the sign:
    # 8 bits -> 2^7 - 1 = 127, 4 bits -> 2^3 - 1 = 7.
    q_max = 2 ** (bits - 1) - 1

    out_f, in_f = w.shape
    g = group_size or in_f  # no groups = one group as long as the row

    # Ceiling division: 344 inputs in groups of 128 need 3 groups (128+128+88).
    n_groups = -(-in_f // g)
    pad = n_groups * g - in_f  # how many values the last group is missing

    # F.pad(w, (0, pad)) appends `pad` zeros to the END of the LAST dimension,
    # so every row can be cut into equal pieces. A zero is never the maximum of
    # |w|, so padding does not change any scale. With pad = 0 nothing happens.
    # reshape then views each row as n_groups blocks of g: (out, n_groups, g).
    wg = F.pad(w, (0, pad)).reshape(out_f, n_groups, g)

    # One scale per block: s = max|W| / q_max.
    #   abs()                  size matters, not sign
    #   amax(dim=-1)           largest value inside each block
    #   keepdim=True           shape (out, n_groups, 1), so it broadcasts over
    #                          the g values of its block in the division below
    #   clamp(min=1e-8)        a block of zeros would give s = 0 and 0 / 0 = NaN
    # Using the maximum means nothing is ever cut off (no clipping); the price
    # is that one outlier makes the steps of its whole block larger.
    scales = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / q_max

    #   wg / scales            now measured in steps, within [-q_max, q_max]
    #   round()                nearest integer: the only place information is lost
    #   clamp(...)             safety net against floating-point rounding, so
    #                          that no value can overflow the integer type
    #   to(torch.int8)         1 byte per value instead of 4
    q = torch.round(wg / scales).clamp(-q_max - 1, q_max).to(torch.int8)

    # Undo the block view and drop the padding. contiguous() makes a compact
    # copy when columns were dropped; otherwise the padding would stay in
    # memory behind the view.
    q = q.reshape(out_f, n_groups * g)[:, :in_f].contiguous()
    return q, scales.squeeze(-1)  # scales: (out, n_groups)


def dequantize_weight(
    q: torch.Tensor,
    scales: torch.Tensor,
    dtype=torch.float32,
    group_size: int | None = None,
):
    """Rebuild approximate float weights: W ≈ q · s.

    Args:
        q (torch.Tensor): int8 weights, shape (out, in).
        scales (torch.Tensor): One scale per block, shape (out, n_groups).
        dtype: Float type of the result.
        group_size (int | None): The value used to quantize. It may be omitted
            when `in` is a multiple of it, because it is then in / n_groups.
            With a shorter last group it MUST be given.

    Returns:
        torch.Tensor: Float matrix of shape (out, in).
    """
    out_f, in_f = q.shape
    n_groups = scales.size(1)
    g = group_size or in_f // n_groups
    pad = n_groups * g - in_f
    assert 0 <= pad < g, "group_size does not match the shapes of q and scales"

    # Cut q into the same blocks as before and multiply each block by its scale:
    #   F.pad                 same zero padding as in quantize_weight
    #   to(dtype)             integers cannot be multiplied by fractions
    #   scales.unsqueeze(-1)  (out, n_groups) -> (out, n_groups, 1): broadcasting
    #                         repeats each scale over the g values of its block
    #   reshape + [:, :in_f]  back to a matrix, without the padding
    blocks = F.pad(q, (0, pad)).reshape(out_f, n_groups, g).to(dtype)
    w = blocks * scales.unsqueeze(-1).to(dtype)
    return w.reshape(out_f, n_groups * g)[:, :in_f]


class QuantLinear(nn.Module):
    """Drop-in replacement for nn.Linear with integer weights.

    It stores (qweight, scales) instead of a float matrix and rebuilds the
    float matrix on every forward.

    This is a teaching version: it shows the ACCURACY of quantization and the
    STORAGE it saves, but it is not faster. The temporary float matrix costs
    time and memory while the layer runs. Real kernels (bitsandbytes, llama.cpp,
    GPTQ/AWQ kernels) multiply directly from the packed integers, block by
    block, and only there does the bandwidth saving turn into speed.

    It is for inference only: rounding has zero gradient almost everywhere.
    """

    def __init__(self, linear: nn.Linear, bits: int = 8, group_size: int | None = None):
        super().__init__()
        # Keep the usual nn.Linear attributes, plus what forward needs.
        self.bits, self.in_features, self.out_features = (
            bits,
            linear.in_features,
            linear.out_features,
        )
        self.group_size = group_size

        # .data is the raw tensor without gradient tracking. .float() so that
        # the scales are computed in fp32 even if the model is in bf16.
        q, s = quantize_weight(linear.weight.data.float(), bits, group_size)

        # register_buffer: a tensor that belongs to the module (it moves with
        # .to(device) and is saved in state_dict) but is not trainable. It could
        # not be an nn.Parameter anyway: integers have no gradient.
        self.register_buffer("qweight", q)

        # fp16 scales: 2 bytes instead of 4, and the extra rounding (about
        # 0.05 %) is far smaller than the rounding of the weights. Limit: below
        # about 6e-5 fp16 loses precision, which only matters if the largest
        # weight of a block is tiny.
        self.register_buffer("scales", s.to(torch.float16))

        # The bias is a vector, a negligible share of the memory: keep it in
        # float. clone() makes an independent copy; requires_grad=False freezes it.
        self.bias = (
            None
            if linear.bias is None
            else nn.Parameter(linear.bias.data.clone(), requires_grad=False)
        )

    def forward(self, x):
        # Dequantize to the type of the input, then do a normal float matmul.
        # F.linear computes x @ w.T + bias, exactly what nn.Linear does.
        w = dequantize_weight(self.qweight, self.scales, x.dtype, self.group_size)
        return F.linear(x, w, self.bias)


def quantize_model(
    model: nn.Module,
    bits: int = 8,
    group_size: int | None = None,
    skip: tuple[str, ...] = ("lm_head",),
) -> nn.Module:
    """Replace every nn.Linear of the model by a QuantLinear, in place.

    Only nn.Linear is touched: embeddings and normalization weights stay in
    float. In a MoE model this includes the router, where a small error can
    change which experts are chosen.

    Why is lm_head skipped by default? With weight tying, lm_head and
    embed_tokens are ONE float matrix. Quantizing lm_head would create a second,
    integer copy while the embedding still needs the float one: more memory,
    not less. It also writes the final scores, where errors go straight into
    the predictions.

    Args:
        model (nn.Module): Changed in place. Its state_dict keys change from
            "...weight" to "...qweight" and "...scales".
        bits, group_size: See quantize_weight.
        skip (tuple[str, ...]): A layer is left alone if its full name CONTAINS
            any of these strings.

    Returns:
        nn.Module: The same model, so calls can be chained.
    """
    # named_modules() walks the whole tree ("" is the model itself, then
    # "model", "model.layers.0", ...). list() takes a snapshot first, because we
    # are about to change the tree we would otherwise be iterating over.
    for name, module in list(model.named_modules()):
        # A module can only replace its DIRECT children, so look one level down.
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and not any(s in full for s in skip):
                # setattr puts the new module under the old name, so the
                # parent's forward calls it without knowing anything changed.
                setattr(module, child_name, QuantLinear(child, bits, group_size))
    return model


def model_size_bytes(model: nn.Module) -> int:
    """Memory of the weights, counting 4 bits as half a byte.

    This is the size the model WOULD take with int4 packed two per byte; in this
    file an int4 value really occupies a whole byte.

        bits per quantized weight = bits + 16 / group_size     (fp16 scales)

        int8 per row of 128:  8 + 16/128 = 8.125   about 2x smaller than bf16
        int4 groups of 128:   4 + 16/128 = 4.125   about 3.9x smaller
        int4 groups of 32:    4 + 16/32  = 4.5     about 3.6x smaller

    A shorter last group costs a little more than this.
    """
    total, seen = 0, set()
    # Buffers are not parameters, so the quantized weights and their scales are
    # counted here. numel() = number of elements; a scale is 2 bytes (fp16).
    for m in model.modules():
        if isinstance(m, QuantLinear):
            total += m.qweight.numel() * m.bits // 8 + m.scales.numel() * 2
    # Everything still in float (embeddings, norms, biases, skipped layers).
    # element_size() is the number of bytes of one value: 4 in fp32, 2 in bf16.
    # A tied weight is counted once: parameters() yields shared tensors once,
    # and `seen` guards against it too.
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel() * p.element_size()
    return total
