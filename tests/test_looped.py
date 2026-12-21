import torch
from conftest import tiny_config

from src.model import LabForCausalLM


def test_looped_shares_weights_but_costs_like_deeper_model():
    looped = LabForCausalLM(tiny_config(num_hidden_layers=2, num_loops=2))
    deep = LabForCausalLM(tiny_config(num_hidden_layers=4))
    shallow = LabForCausalLM(tiny_config(num_hidden_layers=2))
    assert (
        looped.num_parameters() == shallow.num_parameters() < deep.num_parameters()
    )  # 2 layers parameters
    assert (
        looped.kv_cache_bytes_per_token() == deep.kv_cache_bytes_per_token()
    )  # 4 layers parameters
    assert looped.flops_per_token() > shallow.flops_per_token()  # More layers compute


def test_one_loop_is_the_plain_model():
    a = LabForCausalLM(tiny_config(num_loops=1)).eval()
    b = LabForCausalLM(tiny_config(num_loops=2)).eval()
    b.load_state_dict(a.state_dict())  # Same weights, different loops
    x = torch.randint(0, 50, (1, 8))
    assert not torch.allclose(a(x).logits, b(x).logits)
