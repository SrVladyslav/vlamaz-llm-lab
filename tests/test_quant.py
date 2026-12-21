"""quant: int8 per channel and int4 per groups"""

import torch
from conftest import tiny_config

from src.model import LabForCausalLM
from src.quant import model_size_bytes, quantize_model, quantize_weight
from src.quant.quantize import dequantize_weight


def rel_error(w, bits, g=None):
    q, s = quantize_weight(w, bits, g)
    return ((dequantize_weight(q, s) - w).norm() / w.norm()).item()


def test_more_bits_and_smaller_groups_mean_less_error():
    w = torch.randn(64, 128)
    assert (
        rel_error(w, 8) < rel_error(w, 4, 32) < rel_error(w, 4)
    )  # int8 < int4 g32 < int4 per row
    assert rel_error(w, 8) < 0.01


def test_quantized_model_close_to_original_and_smaller():
    m = LabForCausalLM(
        tiny_config(position_embedding_type="rope", mlp_type="gated")
    ).eval()
    x = torch.randint(0, 50, (2, 16))
    ref, size = m(x).logits, model_size_bytes(m)
    quantize_model(m, bits=8)
    out = m(x).logits
    assert ((out - ref).norm() / ref.norm()).item() < 0.02
    assert model_size_bytes(m) < size
