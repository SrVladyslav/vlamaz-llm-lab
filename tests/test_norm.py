import torch
import torch.nn as nn
from src.model.norm import LayerNorm, RMSNorm


def test_layernorm_matches_pytorch():
    x = torch.randn(2, 5, 32)
    torch.testing.assert_close(LayerNorm(32)(x), nn.LayerNorm(32)(x))


def test_rmsnorm_output_has_unit_rms():
    y = RMSNorm(32)(torch.randn(4, 32) * 10)
    torch.testing.assert_close(y.pow(2).mean(-1), torch.ones(4), atol=1e-3, rtol=1e-3)
