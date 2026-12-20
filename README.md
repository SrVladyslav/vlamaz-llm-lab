# vlamaz-llm-lab ![CI](https://github.com/SrVladyslav/vlamaz-llm-lab/actions/workflows/ci.yml/badge.svg)

> [!NOTE]
> **Start here: [Inside the model blocks (PDF, 95 pages)](study_materials/explanation.pdf).**
> An illustrated, step-by-step explanation of every block in `src/model`, of four complete models built from them
> (the 2017 Transformer, Gemma 2B, Llama 3 8B and DeepSeek-V2), and of the training, generation and benchmarking
> code. The maths is drawn out with matrices, and every number and listing in it comes from running this repo's code.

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

To generate the data, train and evaluate a model, see [Training and benchmarks](#training-and-benchmarks).

Build a model and run one forward pass:

```python
import torch
from src.config import ModelConfig
from src.model import LabForCausalLM

model = LabForCausalLM(ModelConfig(vocab_size=65))
ids = torch.randint(0, 65, (2, 16))  # (batch, tokens)
out = model(ids, labels=ids)
print(out.logits.shape, out.loss.item())  # (2, 16, 65), loss close to ln(65) = 4.17
```

## Structure

```
.
├── src/
│   ├── config.py            # model and training configuration
│   ├── data.py              # tokenizers, dataset preparation, training and validation windows
│   ├── train.py             # training loop: AdamW, warm-up + cosine, gradient accumulation
│   ├── evaluate.py          # validation loss, perplexity and bits per byte
│   ├── bench.py             # measures a trained run and writes a result JSON
│   ├── compare.py           # groups the results into a "mean ± deviation" table
│   ├── utils.py             # seeds, device, precision, hardware info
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
│   ├── test_generation.py
│   ├── test_mlp.py
│   ├── test_model.py
│   ├── test_norm.py
│   └── test_positional.py
├── study_materials/
│   ├── PAPERS.md            # key papers behind the code
│   ├── explanation.pdf      # illustrated explanation of the code
│   └── explanation_src/     # LaTeX and Python sources of the PDF
├── questions/
│   ├── cache.md             # questions and answers about the KV cache
│   ├── mlp.md               # questions and answers about the MLP
│   └── rope.md              # questions and answers about RoPE
├── configs/
│   ├── presets/             # gpt2, llama, bloom, deepseek: same size, different blocks
│   └── experiments/         # tinystories_llama.yaml: the larger run
├── benchmarks/              # protocol and metrics (README.md)
├── papers/                  # TEMPLATE.md: notes on a paper, with the hypothesis written before the run
├── results/                 # measured results (empty for now)
├── notebooks/
│   └── 01_attention.py
├── scripts/
│   ├── test.sh
│   ├── ci_test.sh           # lint, format check and tests, as in CI
│   └── push.sh
├── .github/workflows/ci.yml # CI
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

| Layer            | `attn_type` | Variants                                            |
| ---------------- | ----------- | --------------------------------------------------- |
| `LabAttention`   | `mha`       | MHA, GQA and MQA, chosen with `num_key_value_heads` |
| `LabMLAttention` | `mla`       | Multi-head latent attention, as in DeepSeek-V2      |

**KV cache** ([src/model/cache.py](src/model/cache.py)): `KVCache` keeps one dictionary of tensors per layer, `cache_append` adds the tensors of the new tokens to it, and `num_bytes` reports its size.

**MLP** ([src/model/mlp.py](src/model/mlp.py)): `make_mlp` picks one from the `mlp_type` field.

| `mlp_type` | Class          | Description                              |
| ---------- | -------------- | ---------------------------------------- |
| `mlp`      | `LabMLP`       | Dense, as in GPT-2                       |
| `gated`    | `LabGatedMLP`  | Gated, as in Llama (SwiGLU with `silu`)  |
| `moe`      | `LabSparseMoE` | Sparse mixture of experts, as in Mixtral |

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

- [Illustrated explanation (PDF)](study_materials/explanation.pdf): the blocks (positions, attention, RoPE, ALiBi, KV cache, MQA/GQA, MLA, normalization, MLP), how they are assembled into a model, four complete models, training, generation and experiments
- [RoPE: questions and answers](questions/rope.md)
- [KV cache: questions and answers](questions/cache.md)
- [MLP: questions and answers](questions/mlp.md)
- [Key papers](study_materials/PAPERS.md)

## Training and benchmarks

The code that trains a model, measures it and compares variants is written, and the PDF explains it (chapters 19 to 21). Run the steps below in order, from the repo root:

```sh
# 1. Data: downloads and tokenizes the dataset into data/<dataset>/ (about 1 MB for Tiny Shakespeare)
uv run python -m src.data shakespeare_char
#    larger run: uv run python -m src.data tinystories --max-train-tokens 300000000

# 2. Train: one YAML file = one run, written to runs/<run_name>/ (best checkpoint, log.jsonl, summary.json)
uv run python -m src.train --config configs/presets/llama.yaml
#    override single values with --set, for example another seed:
uv run python -m src.train --config configs/presets/llama.yaml --set train.seed=2 train.run_name=llama_s2

# 3. Evaluate: re-measures the run on the fixed validation windows, times generation with and
#    without the KV cache, and writes a JSON to benchmarks/results/
uv run python -m src.bench --run runs/llama --group llama

# 4. Compare: colored table with the mean ± deviation over the seeds of each group
#    (add --markdown for a plain markdown table to paste into a paper note)
uv run python -m src.compare
```

- The run name comes from the preset (`run_name: llama`), so step 3 points at `runs/llama`. Presets: `gpt2`, `llama`, `bloom`, `deepseek`.
- Quick smoke run (what CI does, takes seconds on CPU): add `--set train.max_iters=50 train.eval_interval=25 train.eval_batches=5 model.num_hidden_layers=2 train.run_name=ci_smoke` to step 2 and use `runs/ci_smoke` in step 3.
- For several seeds per variant and how to read the results, see [benchmarks/README.md](benchmarks/README.md).

| File                               | What it does                                                                                                                                 |
| ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| [src/data.py](src/data.py)         | Character and GPT-2 tokenizers, preparation of Tiny Shakespeare and TinyStories, random training windows and fixed validation windows        |
| [src/train.py](src/train.py)       | Training loop: AdamW, linear warm-up and cosine decay, gradient accumulation and clipping, mixed precision, best checkpoint, FLOPs and MFU   |
| [src/evaluate.py](src/evaluate.py) | Validation loss, perplexity and bits per byte (comparable across tokenizers)                                                                 |
| [src/bench.py](src/bench.py)       | Re-measures a trained run, times generation with and without the KV cache, and writes one self-contained JSON (config, hardware, git commit) |
| [src/compare.py](src/compare.py)   | Groups the results by experiment and prints a colored table (or markdown with `--markdown`) with the mean and deviation over the seeds                |

**Presets** ([configs/presets](configs/presets)) share the size and the training recipe and only change the blocks, so a difference can be blamed on one block. Parameters are counted without embeddings, with the 65-character vocabulary:

| Preset     | Attention                  | Positions | Norm      | MLP         | Parameters |
| ---------- | -------------------------- | --------- | --------- | ----------- | ---------- |
| `gpt2`     | GQA (4 heads, 2 K/V)       | learned   | LayerNorm | dense, GELU | 727,296    |
| `llama`    | GQA (4 heads, 2 K/V)       | RoPE      | RMSNorm   | gated, SiLU | 726,144    |
| `bloom`    | GQA (4 heads, 2 K/V)       | ALiBi     | LayerNorm | dense, GELU | 723,200    |
| `deepseek` | MLA, 2 layers looped twice | RoPE      | RMSNorm   | gated, SiLU | 375,488    |

**Experiment** ([configs/experiments/tinystories_llama.yaml](configs/experiments/tinystories_llama.yaml)): a small Llama (6 layers, width 384, GQA with 2 K/V heads, RoPE, RMSNorm, SwiGLU) with 9.4M parameters without embeddings (28.7M with the GPT-2 vocabulary), trained on 164M tokens of TinyStories. It is sized for an RTX 3060 with 6 GB.

**Protocol** ([benchmarks/README.md](benchmarks/README.md)): the same dataset, validation windows and token budget for every variant, at least 3 seeds reported as mean ± standard deviation, and one change at a time. A difference smaller than the deviation between seeds is noise, not a result.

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

Ready-made files are in [configs/presets](configs/presets) and [configs/experiments](configs/experiments). All fields and their defaults are in [src/config.py](src/config.py).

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
- [x] Text generation, with tests
- [x] Illustrated PDF: blocks, four models, training, generation and experiments
- [x] YAML run files: four presets and the TinyStories experiment
- [ ] Data and training loop: written, entry points not wired together yet
- [ ] Benchmarks: `bench.py`, `compare.py` and the protocol are written, there are no results yet

## A note on comments

This is a learning repo, so much of the code is commented more heavily than usual. The comments help me understand why things work the way they do, and let me refresh the maths when I come back to them. Today's LLMs are a great help in explaining these concepts.

If you need fast, ready-to-use code for your project, check out [Hugging Face Transformers](https://github.com/huggingface/transformers).

## License

[MIT](LICENSE)

<!-- ![CI](https://github.com/sr_vladyslav/llm-lab/actions/workflows/ci.yml/badge.svg) -->
