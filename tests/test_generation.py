import pytest
import torch
from conftest import tiny_config

from src.model import LabForCausalLM

CONFIGS = {
    "mha": {},
    "mha_rope": {"position_embedding_type": "rope"},
    "mha_alibi": {"position_embedding_type": "alibi"},
    "gqa": {"num_key_value_heads": 2},
    "mqa": {"num_key_value_heads": 1},
    "mla": {"attn_type": "mla", "position_embedding_type": "rope"},
}


def _model(**kw) -> LabForCausalLM:
    return LabForCausalLM(tiny_config(**kw)).eval()


@pytest.mark.parametrize("name", CONFIGS)
def test_greedy_is_identical_with_and_without_cache(name):
    """The KV cache must change the speed, never the tokens."""
    m = _model(**CONFIGS[name])
    prompt = torch.randint(0, 64, (2, 5))
    a = m.generate(prompt, 20, do_sample=False, use_cache=True)
    b = m.generate(prompt, 20, do_sample=False, use_cache=False)
    assert torch.equal(a, b)


def test_output_shape_and_prompt_preserved():
    m = _model()
    prompt = torch.randint(0, 64, (3, 4))
    out = m.generate(prompt, 10)
    assert out.shape == (3, 14)
    assert torch.equal(out[:, :4], prompt)


def test_top_k_1_equals_greedy():
    m = _model(position_embedding_type="rope")
    prompt = torch.zeros((1, 1), dtype=torch.long)
    greedy = m.generate(prompt, 15, do_sample=False)
    top1 = m.generate(prompt, 15, do_sample=True, top_k=1)
    assert torch.equal(greedy, top1)


def test_sampling_stays_inside_the_vocabulary():
    m = _model()
    out = m.generate(
        torch.zeros((1, 1), dtype=torch.long), 20, temperature=0.8, top_k=5
    )
    assert out.min() >= 0 and out.max() < 64


def test_generating_past_the_context_slides_the_window():
    m = _model()  # max_position_embeddings = 64
    prompt = torch.zeros((1, 1), dtype=torch.long)
    out = m.generate(prompt, 70, do_sample=False)
    assert out.shape == (1, 71)
    # The last token was predicted from the 64 tokens before it, no more.
    window = out[:, -65:-1]
    assert torch.equal(m(window).logits[:, -1].argmax(dim=-1), out[:, -1])
