import pytest
import torch
from conftest import tiny_config

from src.model.attention import ATTENTION_CLASSES, attend, make_attention

VARIANTS = {
    "mha": {"attn_type": "mha"},
    "gqa": {"attn_type": "mha", "num_key_value_heads": 2},
    "mqa": {"attn_type": "mha", "num_key_value_heads": 1},
    "mla": {"attn_type": "mla"},
}


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("pos", ["learned", "rope", "alibi"])
def test_eager_equals_sdpa(variant, pos):
    """Both implementations calculate the same ecuation."""
    a = make_attention(
        tiny_config(
            attn_implementation="eager",
            position_embedding_type=pos,
            **VARIANTS[variant],
        )
    )
    b = make_attention(
        tiny_config(
            attn_implementation="sdpa", position_embedding_type=pos, **VARIANTS[variant]
        )
    )
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 16, 32)
    torch.testing.assert_close(a(x), b(x), atol=1e-5, rtol=1e-4)


def test_attention_weights_are_causal_averages():
    """
    With V = I, the output are the weights: rows that sum up to 1 and zeros in the future.
    """
    T = 6
    w = attend(
        torch.randn(1, 1, T, 4),
        torch.randn(1, 1, T, 4),
        torch.eye(T).view(1, 1, T, T),
        "eager",
    )[0, 0]
    torch.testing.assert_close(w.sum(-1), torch.ones(T))
    assert torch.all(w.triu(diagonal=1) == 0)


def test_kv_cache_sizes():
    """The existance reason MQA/GQA/MLA: levv KV cache by token than MHA."""
    s = {
        v: make_attention(tiny_config(**kw)).kv_cache_dims_per_token()
        for v, kw in VARIANTS.items()
    }
    assert s["mha"] == 2 * 4 * 8 and s["gqa"] == 2 * 2 * 8 and s["mqa"] == 2 * 1 * 8
    assert s["mla"] < s["mha"]


def test_gqa_with_all_heads_is_mha():
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(make_attention(tiny_config())) == n(
        make_attention(tiny_config(num_key_value_heads=4))
    )


def test_unknown_attention_fails():
    with pytest.raises(ValueError):
        make_attention(tiny_config(attn_type="nope"))
    assert set(ATTENTION_CLASSES) == {"mha", "mla"}
