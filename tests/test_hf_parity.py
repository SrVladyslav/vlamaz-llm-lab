"""Step 11: your blocks == Hugging Face Llama. Uses a TINY Llama with random weights
created in memory: it downloads nothing and runs in CI."""

import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from src.hugging_face_load_test import config_from_hf, from_hf_llama  # noqa: E402


def tiny_llama(n_kv=2, tie=True):
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=100,
            hidden_size=64,
            intermediate_size=160,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=n_kv,
            max_position_embeddings=64,
            rms_norm_eps=1e-5,
            tie_word_embeddings=tie,
        )
    ).eval()


@pytest.mark.parametrize("n_kv", [4, 2, 1])  # MHA, GQA, MQA
@pytest.mark.parametrize("tie", [True, False])
def test_logits_match_hf_llama(n_kv, tie):
    hf = tiny_llama(n_kv, tie)
    ours = from_hf_llama(hf)  # load_state_dict(strict=True) without renaming
    x = torch.randint(0, 100, (2, 20))
    with torch.no_grad():
        torch.testing.assert_close(ours(x).logits, hf(x).logits, atol=1e-4, rtol=1e-4)


def test_generation_with_cache_matches_hf():
    hf = tiny_llama()
    ours = from_hf_llama(hf)
    x = torch.randint(0, 100, (1, 5))
    ref = hf.generate(x, max_new_tokens=10, do_sample=False, pad_token_id=0)
    torch.testing.assert_close(ours.generate(x, 10, do_sample=False), ref)


def test_config_mapping():
    c = config_from_hf(tiny_llama().config)
    assert (c.num_key_value_heads, c.mlp_type, c.norm_type) == (2, "gated", "rmsnorm")
    assert c.position_embedding_type == "rope"
