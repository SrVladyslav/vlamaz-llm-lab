# vlamaz-llm-lab ![CI](https://github.com/SrVladyslav/vlamaz-llm-lab/actions/workflows/ci.yml/badge.svg)

> [!NOTE]
> **Start here: [Inside the model blocks (PDF, 115 pages)](study_materials/explanation.pdf).**
> An illustrated, step-by-step explanation of every block in `src/model`, of four complete models built from them
> (the 2017 Transformer, Gemma 2B, Llama 3 8B and DeepSeek-V2), and of the training, generation, benchmarking,
> quantization and fine-tuning code. The maths is drawn out with matrices, and every number and listing in it comes
> from running this repo's code.

Experiments and benchmarks with LLMs: the blocks of a Transformer written by hand, and the tools to train them,
measure them, shrink them and adapt them.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13. On Windows and Linux, PyTorch is installed with CUDA 13.2
support.

```sh
uv sync
```

| Command                             | What it does                                                        |
| ----------------------------------- | ------------------------------------------------------------------- |
| `./scripts/test.sh`                 | Runs the tests (extra pytest options are passed on)                 |
| `./scripts/ci_test.sh`              | Lint (fixing what it can), format check and tests                   |
| `./scripts/push.sh "commit message"` | `git add`, commit and push                                         |

On Windows, run the scripts from Git Bash.

## Quick start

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

## What is inside

### Model blocks

Each block is chosen with a field of the configuration, so they can be swapped one at a time.

| Block         | Options (config field)                                                                              | Code                                               |
| ------------- | --------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| Normalization | LayerNorm, RMSNorm (`norm_type`)                                                                    | [norm.py](src/model/norm.py)                       |
| Positions     | Absolute: learned, sinusoidal. Relative: RoPE, ALiBi (`position_embedding_type`)                    | [positional.py](src/model/positional.py)           |
| Attention     | MHA, GQA, MQA (`attn_type: mha` + `num_key_value_heads`), DeepSeek-V2's MLA (`attn_type: mla`)      | [attention.py](src/model/attention.py)             |
| KV cache      | Works with every attention and position option                                                      | [cache.py](src/model/cache.py)                     |
| MLP           | Dense `mlp` (GPT-2), `gated` (Llama), mixture of experts `moe` (Mixtral) (`mlp_type`)               | [mlp.py](src/model/mlp.py)                         |
| Layer         | Pre-norm or post-norm (`norm_position`)                                                             | [decoder_layer.py](src/model/decoder_layer.py)     |
| Model         | Loss, weight tying, looped layers (`num_loops`), parameter / cache / FLOP counts, save and load     | [modeling.py](src/model/modeling.py)               |

The model follows the Hugging Face API and parameter names.

### Using, shrinking and adapting a model

| Tool                 | What it does                                                                              | Code                                                                                                                   |
| -------------------- | ----------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Generation           | Greedy or sampling (temperature, top-k, top-p), with or without the KV cache              | [generation.py](src/infer/generation.py)                                                                               |
| Speculative decoding | A small model guesses, the big one checks. No KV cache yet, so it is not faster           | [speculative.py](src/infer/speculative.py)                                                                             |
| Quantization         | Weight-only int8 and int4, with one scale per row or per group                            | [quantize.py](src/quant/quantize.py)                                                                                   |
| Fine-tuning          | LoRA: freeze the model, train small low-rank matrices, merge them back                    | [lora.py](src/finetune/lora.py)                                                                                        |
| Hugging Face bridge  | Loads a real Llama into these blocks and compares the logits                              | [hugging_face_load_test.py](src/hugging_face_load_test.py), [huggingface_parity.py](scripts/huggingface_parity.py)     |

Quantization and LoRA, on the small Llama stored in `runs/llama`:

```python
from src.finetune import apply_lora, count_trainable, merge_lora
from src.model import LabForCausalLM
from src.quant import model_size_bytes, quantize_model

# Quantization: fewer bits per weight
model = LabForCausalLM.from_pretrained("runs/llama/model").eval()
before = model_size_bytes(model)
quantize_model(model, bits=4, group_size=32)
print(before / model_size_bytes(model))  # about 6.6 times smaller than fp32

# LoRA: train only a few new numbers
model = LabForCausalLM.from_pretrained("runs/llama/model")
apply_lora(model, target_modules=("q_proj", "v_proj"), r=8, lora_alpha=16)
print(count_trainable(model))  # (14336, 748800): trainable, total
# ... train as usual: model.configure_optimizer() takes only the trainable ones ...
merge_lora(model)  # plain nn.Linear layers again, no extra inference cost
```

|      | Quantization (int8 / int4)                                   | LoRA                                                              |
| ---- | ------------------------------------------------------------ | ----------------------------------------------------------------- |
| Goal | Store the model in less memory                               | Teach the model a new task cheaply                                |
| Pros | No data and no training needed; int8 costs almost no quality | Few trainable numbers; the original weights are never modified    |
| Cons | Lossy; here it saves memory, not time                        | Only low-rank changes; rank and target layers have to be chosen   |

To run the Hugging Face comparison (downloads SmolLM2-135M, about 270 MB):

```sh
uv run python scripts/huggingface_parity.py
```

## Training and benchmarks

Run these in order from the repo root. The PDF explains each step (chapters 19 to 21).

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

# 4. Compare: table with the mean ± deviation over the seeds of each group
#    (add --markdown for a plain markdown table)
uv run python -m src.compare
```

For a smoke run (what CI does, seconds on a CPU), add this to step 2 and use `runs/ci_smoke` in step 3:
`--set train.max_iters=50 train.eval_interval=25 train.eval_batches=5 model.num_hidden_layers=2 train.run_name=ci_smoke`

### Presets

The four presets share the size and the training recipe and only change the blocks, so a difference can be blamed on
a block. Files are in [configs/presets](configs/presets).

| Preset     | Attention                  | Positions | Norm      | MLP         |
| ---------- | -------------------------- | --------- | --------- | ----------- |
| `gpt2`     | GQA (4 heads, 2 K/V)       | learned   | LayerNorm | dense, GELU |
| `llama`    | GQA (4 heads, 2 K/V)       | RoPE      | RMSNorm   | gated, SiLU |
| `bloom`    | GQA (4 heads, 2 K/V)       | ALiBi     | LayerNorm | dense, GELU |
| `deepseek` | MLA, 2 layers looped twice | RoPE      | RMSNorm   | gated, SiLU |

### Preliminary results

> [!WARNING]
> **One seed per preset**, on Tiny Shakespeare (characters). The [protocol](benchmarks/README.md) asks for at least
> 3 seeds, so these numbers are not yet a conclusion about which block is better.

| Preset     | Parameters (without embeddings) | Val loss | Bits per byte | KV cache (bytes/token) | Generation, tokens/s (cache / no cache) |
| ---------- | ------------------------------- | -------- | ------------- | ---------------------- | --------------------------------------- |
| `llama`    | 726,144                         | 1.566    | 2.259         | 1024                   | 176 / 193                               |
| `deepseek` | 375,488                         | 1.652    | 2.383         | 384                    | 163 / 174                               |
| `bloom`    | 723,200                         | 1.695    | 2.446         | 1024                   | 233 / 215                               |
| `gpt2`     | 727,296                         | 1.802    | 2.600         | 1024                   | 228 / 212                               |

Trained for 2000 steps (8.2M tokens) on an RTX 3060 Laptop GPU, from the JSON files in
[benchmarks/results](benchmarks/results). With models and contexts this small, the KV cache does not always make
generation faster.

**Larger experiment** ([tinystories_llama.yaml](configs/experiments/tinystories_llama.yaml), not run yet): a small
Llama (6 layers, width 384, GQA with 2 K/V heads, RoPE, RMSNorm, SwiGLU) with 9.4M parameters without embeddings
(28.7M with the GPT-2 vocabulary), trained on 164M tokens of TinyStories. It is sized for an RTX 3060 with 6 GB.

## Configuration

Each run is described by one YAML file with two sections, `model` and `train`. Fields left out keep their defaults,
and unknown fields raise an error. All fields are in [src/config.py](src/config.py).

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

## Repository layout

| Path                              | Contents                                                             |
| --------------------------------- | -------------------------------------------------------------------- |
| `src/config.py`                   | Model and training configuration                                     |
| `src/data.py`                     | Tokenizers, dataset preparation, training and validation windows     |
| `src/train.py`                    | Training loop: AdamW, warm-up + cosine, gradient accumulation        |
| `src/evaluate.py`                 | Validation loss, perplexity and bits per byte                        |
| `src/bench.py`, `src/compare.py`  | Measure a trained run; group the results into a table                |
| `src/utils.py`                    | Seeds, device, precision, hardware info                              |
| `src/model/`                      | The blocks and the complete model                                    |
| `src/infer/`                      | Generation and speculative decoding                                  |
| `src/quant/`                      | Quantization                                                         |
| `src/finetune/`                   | LoRA                                                                 |
| `tests/`                          | Tests, including parity with the Llama of `transformers`             |
| `configs/`                        | Presets and the TinyStories experiment                               |
| `benchmarks/`                     | Protocol, metrics and result JSONs                                   |
| `runs/`, `data/`                  | Trained preset models with their logs; Tiny Shakespeare              |
| `study_materials/`                | The PDF, its LaTeX and Python sources, and the list of papers        |
| `questions/`, `papers/`           | Questions and answers; template for notes on a paper                 |
| `notebooks/`, `scripts/`          | Experiments by hand; test, push and parity scripts                   |
| `.github/workflows/ci.yml`        | CI: lint, tests and an end-to-end smoke run                          |

## Study notes

| Read                                                                  | About                                                                        |
| --------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| [Illustrated explanation (PDF)](study_materials/explanation.pdf)      | Every block, four complete models, training, generation, experiments, quantization and LoRA |
| [RoPE](questions/rope.md), [KV cache](questions/cache.md), [MLP](questions/mlp.md) | Questions and answers                                           |
| [Key papers](study_materials/PAPERS.md)                               | The papers behind the code                                                   |

## Progress

- [x] Configuration from YAML, with overrides
- [x] Model blocks, decoder layer and complete model, with tests
- [x] Text generation and speculative decoding, with tests
- [x] Parity with Hugging Face's Llama
- [x] Data, training loop, `bench.py` and `compare.py`, run end to end in CI
- [x] Quantization (int8 / int4), with tests
- [x] LoRA, with tests
- [x] Illustrated PDF
- [ ] Benchmarks: one seed per preset so far; at least three are needed
- [ ] The TinyStories experiment

## A note on comments

This is a learning repo, so much of the code is commented more heavily than usual. The comments help me understand
why things work the way they do, and let me refresh the maths when I come back to them. Today's LLMs are a great help
in explaining these concepts.

If you need fast, ready-to-use code for your project, check out
[Hugging Face Transformers](https://github.com/huggingface/transformers).

## License

[MIT](LICENSE)
