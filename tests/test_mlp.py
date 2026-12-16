import torch
import torch.nn as nn
from conftest import tiny_config

from src.model.mlp import LabGatedMLP, LabMLP, LabSparseMoE


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def test_gated_has_same_params_as_mlp():
    """8C/3 with 3 matrices ≈ 4C with 2: the comparison is exact"""
    a = LabMLP(tiny_config(hidden_size=96, mlp_type="mlp"))
    b = LabGatedMLP(tiny_config(hidden_size=96, mlp_type="gated", hidden_act="silu"))
    assert abs(n_params(a) - n_params(b)) / n_params(a) < 0.02


def test_moe_balanced_router_gives_aux_one():
    moe = LabSparseMoE(
        tiny_config(mlp_type="moe", num_local_experts=4, num_experts_per_tok=2)
    )
    nn.init.zeros_(moe.gate.weight)  # router uniforme
    assert moe(torch.randn(2, 8, 32)).shape == (2, 8, 32)
    assert 0.9 < moe.aux_loss.item() < 1.1


def test_moe_single_expert_equals_gated_mlp():
    moe = LabSparseMoE(
        tiny_config(mlp_type="moe", num_local_experts=1, num_experts_per_tok=1)
    )
    x = torch.randn(2, 8, 32)
    torch.testing.assert_close(moe(x), moe.experts[0](x))
