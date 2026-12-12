import pytest

from src.config import Config, ModelConfig, apply_overrides, load_config


def test_override_key_value_heads():
    cfg = apply_overrides(Config(), ["model.num_key_value_heads=2"])

    assert cfg.model.num_key_value_heads == 2


def test_unknown_field_fails():
    with pytest.raises(ValueError, match="num_layers"):
        Config.from_dict({"model": {"num_layers": 6}})


def test_defaults():
    model = Config().model

    assert model.num_key_value_heads == model.num_attention_heads
    assert model.attn_implementation == "sdpa"
    assert model.head_dim == 32


def test_key_value_heads_follow_attention_heads():
    cfg = apply_overrides(Config(), ["model.num_attention_heads=8"])

    assert cfg.model.num_key_value_heads == 8


def test_explicit_key_value_heads_are_kept():
    base = Config.from_dict({"model": {"num_key_value_heads": 2}})

    cfg = apply_overrides(base, ["model.num_attention_heads=8"])

    assert cfg.model.num_key_value_heads == 2


@pytest.mark.parametrize(
    "values",
    [
        {"hidden_size": 130},  # not divisible by 4 attention heads
        {"num_key_value_heads": 3},  # 4 is not a multiple of 3
    ],
)
def test_invalid_shapes_fail(values):
    with pytest.raises(AssertionError):
        Config.from_dict({"model": values})


@pytest.mark.parametrize(
    "override, section, name, expected",
    [
        ("train.compile=true", "train", "compile", True),
        ("model.attention_bias=false", "model", "attention_bias", False),
        ("model.num_hidden_layers=6", "model", "num_hidden_layers", 6),
        ("train.lr=3e-4", "train", "lr", 3e-4),
        ("model.hidden_act=silu", "model", "hidden_act", "silu"),
    ],
)
def test_override_keeps_field_type(override, section, name, expected):
    cfg = apply_overrides(Config(), [override])
    value = getattr(getattr(cfg, section), name)

    assert value == expected
    assert type(value) is type(expected)


@pytest.mark.parametrize("override", ["nope.seed=1", "train.nope=1", "seed=1"])
def test_bad_override_fails(override):
    with pytest.raises(ValueError, match="Invalid override"):
        apply_overrides(Config(), [override])


def test_load_config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("model:\n  num_hidden_layers: 6\ntrain:\n  seed: 2\n")

    cfg = load_config(path)
    assert cfg.model.num_hidden_layers == 6
    assert cfg.train.seed == 2

    cfg = load_config(path, ["train.seed=7"])
    assert cfg.model.num_hidden_layers == 6
    assert cfg.train.seed == 7


def test_load_empty_config(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("")

    assert load_config(path) == Config()


def test_json_round_trip(tmp_path):
    path = tmp_path / "config.json"
    model = ModelConfig(hidden_size=256, num_key_value_heads=2)

    model.save_json(path)

    assert ModelConfig.from_json(path) == model
