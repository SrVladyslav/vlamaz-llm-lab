import pytest
import torch
from conftest import tiny_config

from src.infer import sample_next_token, speculative_generate
from src.model import KVCache, LabForCausalLM

ATTNS = {
    "mha": {"attn_type": "mha"},
    "gqa": {"attn_type": "mha", "num_key_value_heads": 2},
    "mqa": {"attn_type": "mha", "num_key_value_heads": 1},
    "mla": {"attn_type": "mla"},
}


@pytest.mark.parametrize("attn", ATTNS)
@pytest.mark.parametrize("pos", ["learned", "sinusoidal", "rope", "alibi"])
@pytest.mark.parametrize("impl", ["eager", "sdpa"])
@pytest.mark.parametrize("loops", [1, 2])
def test_kv_cache_matches_full_forward(attn, pos, impl, loops):
    """Prefill of 5 tokens + decode of one by one == one complete forward, position by position."""
    model = LabForCausalLM(
        tiny_config(
            position_embedding_type=pos,
            attn_implementation=impl,
            num_loops=loops,
            **ATTNS[attn],
        )
    ).eval()
    x = torch.randint(0, 50, (2, 12))
    full = model(x).logits
    cache = KVCache()
    steps = [model(x[:, :5], cache=cache).logits]
    for t in range(5, 12):
        steps.append(model(x[:, t : t + 1], cache=cache).logits)
    torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=1e-4)
    assert cache.seq_len == 12


def test_cache_is_smaller_with_gqa_and_mla():
    sizes = {}
    for name, kw in ATTNS.items():
        m = LabForCausalLM(tiny_config(position_embedding_type="rope", **kw)).eval()
        cache = KVCache()
        m(torch.randint(0, 50, (1, 10)), cache=cache)
        sizes[name] = cache.num_bytes()
        assert (
            cache.num_bytes() == m.kv_cache_bytes_per_token(bytes_per_value=4) * 10
        )  # fp32
    assert sizes["mha"] > sizes["gqa"] > sizes["mqa"] and sizes["mla"] < sizes["mha"]


def test_greedy_generate_same_with_and_without_cache():
    m = LabForCausalLM(tiny_config(position_embedding_type="rope")).eval()
    x = torch.randint(0, 50, (2, 4))
    torch.testing.assert_close(
        m.generate(x, 10, do_sample=False, use_cache=True),
        m.generate(x, 10, do_sample=False, use_cache=False),
    )


def test_top_k_and_top_p_only_sample_allowed_tokens():
    logits = torch.tensor([[5.0, 4.0, 0.0, -1.0]])
    for _ in range(50):
        assert sample_next_token(logits, top_k=2).item() in (0, 1)
        assert (
            sample_next_token(logits, top_p=0.5).item() == 0
        )  # The token 0 already surpasses 0,5


def test_speculative_decoding_equals_target_greedy():
    target = LabForCausalLM(
        tiny_config(position_embedding_type="rope", num_hidden_layers=3)
    ).eval()
    draft = LabForCausalLM(
        tiny_config(position_embedding_type="rope", num_hidden_layers=1)
    ).eval()
    x = torch.randint(0, 50, (1, 4))
    ref = target.generate(x, 12, do_sample=False)
    out, _ = speculative_generate(target, draft, x, 12, num_draft=3)
    torch.testing.assert_close(out, ref)  # Exact output of the goal
    _, same = speculative_generate(target, target, x, 12, num_draft=3)
    assert same["acceptance_rate"] == 1.0  # Perfect test: all perfect
    assert same["target_forwards"] < 12  # less forwards than tokens
