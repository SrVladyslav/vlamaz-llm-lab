"""Model testing on the combination matrix of the puzzle:

4 attention x 5 position x 2 norms x 2 norma positions x 3 MLP = 240 models.
"""

import glob
import itertools
import math

import pytest
import torch
from conftest import tiny_config

from src.config import Config, ModelConfig, apply_overrides, load_config
from src.model import LabForCausalLM

ATTNS = {
    "mha": {"attn_type": "mha"},
    "gqa": {"attn_type": "mha", "num_key_value_heads": 2},
    "mqa": {"attn_type": "mha", "num_key_value_heads": 1},
    "mla": {"attn_type": "mla"},
}
POS = ["learned", "sinusoidal", "rope", "alibi", "none"]
VOCAB = 50
MATRIX = list(
    itertools.product(
        ATTNS, POS, ["layernorm", "rmsnorm"], ["pre", "post"], ["mlp", "gated", "moe"]
    )
)


def build(
    attn="mha",
    pos="learned",
    norm="layernorm",
    norm_position="pre",
    mlp="mlp",
    vocab_size=VOCAB,
    **kw,
):
    return LabForCausalLM(
        tiny_config(
            position_embedding_type=pos,
            norm_type=norm,
            norm_position=norm_position,
            mlp_type=mlp,
            vocab_size=vocab_size,
            **ATTNS[attn],
            **kw,
        )
    )


@pytest.mark.parametrize("attn,pos,norm,norm_position,mlp", MATRIX)
def test_every_combination_is_causal(attn, pos, norm, norm_position, mlp):
    model = build(attn, pos, norm, norm_position, mlp).eval()
    x = torch.randint(0, VOCAB, (2, 12))
    x2 = x.clone()
    x2[:, 6:] = (x2[:, 6:] + 1) % VOCAB  # cambiamos solo el futuro (t >= 6)
    l1, l2 = model(x).logits, model(x2).logits
    assert l1.shape == (2, 12, VOCAB)
    torch.testing.assert_close(l1[:, :6], l2[:, :6])  # el pasado no se entera
    assert not torch.allclose(l1[:, 6:], l2[:, 6:])


@pytest.mark.parametrize("attn", ATTNS)
@pytest.mark.parametrize("mlp", ["mlp", "gated", "moe"])
def test_initial_loss_is_uniform(attn, mlp):
    """Recién inicializado no sabe nada: loss ≈ ln(vocab)."""
    x = torch.randint(0, VOCAB, (8, 16))
    y = torch.randint(0, VOCAB, (8, 16))  # labels independientes de la entrada
    assert abs(build(attn, mlp=mlp)(x, labels=y).loss.item() - math.log(VOCAB)) < 0.3


PRESETS = {
    "gpt2": {
        "attn": "mha",
        "pos": "learned",
        "norm": "layernorm",
        "mlp": "mlp",
        "attention_bias": True,
    },
    "llama": {
        "attn": "gqa",
        "pos": "rope",
        "norm": "rmsnorm",
        "mlp": "gated",
        "hidden_act": "silu",
    },
    "deepseek": {
        "attn": "mla",
        "pos": "rope",
        "norm": "rmsnorm",
        "mlp": "moe",
        "hidden_act": "silu",
    },
    "bloom": {"attn": "mha", "pos": "alibi", "norm": "layernorm", "mlp": "mlp"},
}


@pytest.mark.parametrize("preset", PRESETS)
def test_overfits_single_batch(preset):
    """If it doesnt memorize ONE batch, then something is broken (mask, optimizer, label)"""

    model = build(**PRESETS[preset])
    opt = model.configure_optimizer(0.0, 3e-3, (0.9, 0.95), "cpu")
    x = torch.randint(0, VOCAB, (4, 16))
    for _ in range(300):
        loss = model(x, labels=x).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.15


def test_param_accounting():
    m = build()
    C, L = 32, 2
    # por capa: atención 4C² + MLP 8C² + 2 LayerNorm con bias (4C); + norma final (2C)
    assert m.num_parameters(exclude_embeddings=True) == L * (12 * C * C + 4 * C) + 2 * C
    assert m.lm_head.weight is m.model.embed_tokens.weight  # weight tying
    moe = build(mlp="moe")
    assert moe.num_active_parameters() < moe.num_parameters()


def test_save_and_load_pretrained(tmp_path):
    """Hugging Face format: config.json + model.safetensors, forward and backward pass without losses."""

    m = build(**PRESETS["llama"]).eval()
    m.save_pretrained(tmp_path)
    assert (tmp_path / "config.json").exists() and (
        tmp_path / "model.safetensors"
    ).exists()
    m2 = LabForCausalLM.from_pretrained(tmp_path).eval()
    x = torch.randint(0, VOCAB, (1, 10))
    torch.testing.assert_close(m(x).logits, m2(x).logits)


def test_config_overrides_and_validation():
    c = apply_overrides(
        Config(),
        [
            "model.attn_type=mla",
            "model.num_key_value_heads=2",
            "train.lr=3e-4",
            "train.compile=true",
        ],
    )
    assert c.model.attn_type == "mla" and c.model.num_key_value_heads == 2
    assert c.train.lr == 3e-4 and c.train.compile is True
    with pytest.raises(ValueError):
        apply_overrides(Config(), ["model.num_layers=3"])  # typo -> error
    with pytest.raises(AssertionError):
        ModelConfig(num_attention_heads=4, num_key_value_heads=3)  # 4 no se divide en 3


@pytest.mark.parametrize("path", sorted(glob.glob("configs/**/*.yaml", recursive=True)))
def test_all_configs_build(path):
    c = load_config(path)
    c.model.vocab_size = c.model.vocab_size or 65
    LabForCausalLM(c.model)
