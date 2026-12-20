import pytest
import torch

from src.config import ModelConfig


def tiny_config(**overrides) -> ModelConfig:
    """Small model config so tests can run fast on CPU."""

    values = {
        "vocab_size": 64,
        "max_position_embeddings": 64,
        "num_hidden_layers": 2,
        "hidden_size": 32,  # test_sinusoidal_matches_formula expects C = 32
        "num_attention_heads": 4,
    }
    return ModelConfig(**(values | overrides))


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)  # For deterministic testing
