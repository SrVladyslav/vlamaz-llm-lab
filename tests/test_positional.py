import math

import torch
from conftest import tiny_config

from src.model.positional import (
    RotaryEmbedding,
    SinusoidalPositionalEmbedding,
    alibi_bias,
    alibi_slopes,
)


def test_sinusoidal_matches_formula():
    pe = SinusoidalPositionalEmbedding(tiny_config()).pe
    pos, i, C = 5, 3, 32
    assert math.isclose(
        pe[pos, 2 * i].item(), math.sin(pos / 10000 ** (2 * i / C)), rel_tol=1e-5
    )
    assert math.isclose(
        pe[pos, 2 * i + 1].item(), math.cos(pos / 10000 ** (2 * i / C)), rel_tol=1e-5
    )


def test_rope_preserves_norm():
    """A rotation does not change the vector length"""

    x = torch.randn(1, 1, 32, 8)
    torch.testing.assert_close(RotaryEmbedding(8, 32)(x).norm(dim=-1), x.norm(dim=-1))


def test_rope_is_relative():
    """q in the position m and k in the n: q·k only depends on m-n"""

    rope = RotaryEmbedding(8, 64)
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)

    def score(m, n):
        return (rope(q, offset=m) * rope(k, offset=n)).sum()

    torch.testing.assert_close(score(10, 7), score(40, 37))  # Same distance: 3
    assert not torch.isclose(score(10, 7), score(10, 2))  # Different distance


def test_alibi_slopes_and_bias():
    torch.testing.assert_close(
        alibi_slopes(8), torch.tensor([2.0 ** -(i + 1) for i in range(8)])
    )
    assert len(alibi_slopes(6)) == 6  # Not power of 2
    b = alibi_bias(8, 5)
    assert b.shape == (8, 5, 5) and b[0, 4, 4] == 0 and b[0, 4, 0] == -4 * 0.5
