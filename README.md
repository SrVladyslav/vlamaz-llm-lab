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

Build a model and run one forward pass:

```python
import torch
from src.config import ModelConfig
from src.model import LabForCausalLM

model = LabForCausalLM(ModelConfig(vocab_size=65))
ids = torch.randint(0, 65, (2, 16))          # (batch, tokens)
out = model(ids, labels=ids)
print(out.logits.shape, out.loss.item())     # (2, 16, 65), loss close to ln(65) = 4.17
```

## Structure

```
.
├── src/
│   ├── config.py            # model and training configuration
│   ├── model/
│   │   ├── attention.py     # MHA / MQA / GQA and MLA
│   │   ├── cache.py         # KV cache
│   │   ├── decoder_layer.py # one Transformer block
│   │   ├── mlp.py           # dense, gated and mixture-of-experts MLPs
│   │   ├── modeling.py      # the complete model
│   │   ├── norm.py          # LayerNorm and RMSNorm
│   │   └── positional.py    # positional encodings
│   └── infer/
│       └── generation.py    # text generation (greedy or sampling, KV cache)
├── tests/
│   ├── conftest.py          # small model config and fixed seed for the tests
│   ├── test_attention.py
│   ├── test_config.py
│   ├── test_mlp.py
│   ├── test_model.py
│   ├── test_norm.py
│   └── test_positional.py
├── study_materials/
│   ├── PAPERS.md            # key papers behind the model components
│   ├── explanation.pdf      # illustrated explanation of the components
│   └── explanation_src/     # LaTeX and Python sources of the PDF
├── questions/
│   ├── cache.md             # questions and answers about the KV cache
│   ├── mlp.md               # questions and answers about the MLP
│   └── rope.md              # questions and answers about RoPE
├── configs/                 # YAML run files (none yet)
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
| ---------- | -------- | ------------------------------------------- |
| Learned    | absolute | `LearnedPositionalEmbedding`                |
| Sinusoidal | absolute | `SinusoidalPositionalEmbedding`             |
| RoPE       | relative | `RotaryEmbedding`, applied to `q` and `k`   |
| ALiBi      | relative | `alibi_bias`, added to the attention scores |

`make_absolute_pos` builds the absolute one selected by `position_embedding_type`, and returns `None` for `rope`, `alibi` and `none`.

**Attention** ([src/model/attention.py](src/model/attention.py)): `attend` computes scaled dot-product attention, causal or not, with the `eager` or `sdpa` implementation. Two layers are built on it, and `make_attention` picks one from the `attn_type` field. Both work with RoPE, ALiBi and the KV cache.

| Layer            | `attn_type` | Variants                                                |
| ---------------- | ----------- | ------------------------------------------------------- |
| `LabAttention`   | `mha`       | MHA, GQA and MQA, chosen with `num_key_value_heads`     |
| `LabMLAttention` | `mla`       | Multi-head latent attention, as in DeepSeek-V2          |

**KV cache** ([src/model/cache.py](src/model/cache.py)): `KVCache` keeps one dictionary of tensors per layer, `cache_append` adds the tensors of the new tokens to it, and `num_bytes` reports its size.

**MLP** ([src/model/mlp.py](src/model/mlp.py)): `make_mlp` picks one from the `mlp_type` field.

| `mlp_type` | Class          | Description                                 |
| ---------- | -------------- | ------------------------------------------- |
| `mlp`      | `LabMLP`       | Dense, as in GPT-2                          |
| `gated`    | `LabGatedMLP`  | Gated, as in Llama (SwiGLU with `silu`)     |
| `moe`      | `LabSparseMoE` | Sparse mixture of experts, as in Mixtral    |

**Decoder layer** ([src/model/decoder_layer.py](src/model/decoder_layer.py)): `LabDecoderLayer` joins attention and MLP, each with a residual connection, in pre-norm or post-norm order (`norm_position`).

**Model** ([src/model/modeling.py](src/model/modeling.py)): `LabModel` stacks the embeddings, the layers and the final norm, and `LabForCausalLM` adds the output head. It follows the Hugging Face API and parameter names, and includes:

- The next-token loss, plus the router loss with MoE
- Weight tying between embeddings and output head
- Looped layers (`num_loops`)
- Parameter, KV cache and FLOP counts
- An AdamW optimizer
- `save_pretrained` and `from_pretrained` (`config.json` + `model.safetensors`)
- Text generation with greedy or sampled decoding (temperature, top-k) and an optional KV cache

## Study notes

- [Explanation of the components (PDF)](study_materials/explanation.pdf)
- [RoPE: questions and answers](questions/rope.md)
- [KV cache: questions and answers](questions/cache.md)
- [MLP: questions and answers](questions/mlp.md)
- [Key papers](study_materials/PAPERS.md)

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
- [x] KV cache
- [x] Attention layers (MHA / MQA / GQA)
- [x] MLA
- [x] Tests for the attention and the KV cache
- [x] MLP, gated MLP and mixture of experts, with tests
- [x] Decoder layer and complete model, with tests
- [ ] Text generation
- [ ] Data and training loop
- [ ] YAML run files
- [ ] Benchmarks

## A note on comments

This is a learning repo, so much of the code is commented more heavily than usual. The comments help me understand why things work the way they do, and let me refresh the maths when I come back to them. Today's LLMs are a great help in explaining these concepts.

If you need fast, ready-to-use code for your project, check out [Hugging Face Transformers](https://github.com/huggingface/transformers).

## License

[MIT](LICENSE)

<!-- ![CI](https://github.com/sr_vladyslav/llm-lab/actions/workflows/ci.yml/badge.svg) -->
