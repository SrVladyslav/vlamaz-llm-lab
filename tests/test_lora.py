import torch
from conftest import tiny_config

from src.finetune import LoRALinear, apply_lora, count_trainable, merge_lora
from src.model import LabForCausalLM


def test_lora_starts_as_identity_and_trains_few_params():
    m = LabForCausalLM(tiny_config(hidden_size=64)).eval()
    x = torch.randint(0, 50, (2, 10))
    ref = m(x).logits
    apply_lora(m, target_modules=("q_proj", "v_proj"), r=4, lora_alpha=8)
    torch.testing.assert_close(m(x).logits, ref)  # B = 0: nothing changes at the start
    trainable, total = count_trainable(m)
    assert trainable == 2 * 2 * 4 * (64 + 64) and trainable / total < 0.05
    assert all(("lora_" in n) == p.requires_grad for n, p in m.named_parameters())


def test_merge_equals_unmerged():
    lora = LoRALinear(torch.nn.Linear(16, 8), r=2, lora_alpha=4)
    torch.nn.init.normal_(lora.lora_B)  # Simulates as it would be already trained
    x = torch.randn(3, 16)
    torch.testing.assert_close(lora.merged()(x), lora(x), atol=1e-5, rtol=1e-5)


def test_merge_lora_restores_plain_linears():
    m = apply_lora(LabForCausalLM(tiny_config()), r=2)
    merge_lora(m)
    assert not any(isinstance(mod, LoRALinear) for mod in m.modules())
