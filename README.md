# vlamaz-llm-lab

Experiments and benchmarks with LLMs.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13. On Windows and Linux, PyTorch is installed with CUDA 13.2 support.

```sh
uv sync
```

## Usage

```sh
./scripts/test.sh                             # run the tests
./scripts/push.sh "your commit message"       # git add, commit and push
```

On Windows, run these from Git Bash.

## Structure

```
.
├── src/
│   ├── config.py            # model and training configuration
│   └── model/
│       ├── norm.py          # LayerNorm and RMSNorm
│       └── positional.py    # positional encodings
├── tests/
│   ├── conftest.py          # small model config shared by the tests
│   ├── test_config.py
│   ├── test_norm.py
│   └── test_positional.py
├── questions/
│   └── rope.md              # questions and answers about RoPE
├── benchmarks/              # benchmarks (empty for now)
├── scripts/
│   ├── test.sh
│   └── push.sh
├── paths.py                 # project paths
└── pyproject.toml           # dependencies and pytest settings
```

## Model components

**Normalization** ([src/model/norm.py](src/model/norm.py)): `LayerNorm` and `RMSNorm`. `make_norm` picks one from the `norm_type` field.

**Positional encodings** ([src/model/positional.py](src/model/positional.py)):

| Encoding   | Kind     | Code                                        |
|------------|----------|---------------------------------------------|
| Learned    | absolute | `LearnedPositionalEmbedding`                |
| Sinusoidal | absolute | `SinusoidalPositionalEmbedding`             |
| RoPE       | relative | `RotaryEmbedding`, applied to `q` and `k`   |
| ALiBi      | relative | `alibi_bias`, added to the attention scores |

`make_absolute_pos` builds the absolute one selected by `position_embedding_type`, and returns `None` for `rope`, `alibi` and `none`. RoPE and ALiBi are not connected to an attention layer yet, because there is none so far.

## Study notes

- [RoPE: questions and answers](questions/rope.md)

## Configuration

Each run is described by one YAML file with two sections, `model` and `train`. Fields left out keep their defaults, and unknown fields raise an error.

```yaml
model:
  num_hidden_layers: 6
  num_attention_heads: 8
train:
  seed: 2
```

Any field can be overridden without editing the file:

```python
from src.config import load_config

cfg = load_config("my_run.yaml", ["model.hidden_size=256", "train.lr=3e-4"])
```

All fields and their defaults are in [src/config.py](src/config.py).

## Progress

- [x] Configuration from YAML, with overrides
- [x] Tests for the configuration
- [x] Test and push scripts
- [x] LayerNorm and RMSNorm, with tests
- [x] Positional encodings (learned, sinusoidal, RoPE, ALiBi)
- [x] Tests for the sinusoidal, RoPE and ALiBi encodings

## License

[MIT](LICENSE)
