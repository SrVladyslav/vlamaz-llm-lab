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
│   └── config.py        # model and training configuration
├── tests/
│   └── test_config.py   # tests for the configuration
├── benchmarks/          # benchmarks (empty for now)
├── scripts/
│   ├── test.sh
│   └── push.sh
├── paths.py             # project paths
└── pyproject.toml       # dependencies and pytest settings
```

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

## License

[MIT](LICENSE)
