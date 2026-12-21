# Papers

The key papers behind the attention, normalization, positional encoding, model assembly, training, generation, quantization and fine-tuning code. This is not the full
history of each idea, only what you need to read to follow the code.

## Attention

| Paper | Authors | Year | What it introduced | Used in |
| ----- | ------- | ---- | ------------------ | ------- |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Vaswani et al. | 2017 | The Transformer: scaled dot-product attention, multi-head attention (MHA) and sinusoidal positions | `attend` and `LabAttention` in [attention.py](../src/model/attention.py), `SinusoidalPositionalEmbedding` in [positional.py](../src/model/positional.py) |
| [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) | Shazeer | 2019 | Multi-query attention (MQA): all query heads share one key/value head | `LabAttention` in [attention.py](../src/model/attention.py) |
| [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) | Ainslie et al. | 2023 | Grouped-query attention (GQA): each group of query heads shares one key/value head | `LabAttention` in [attention.py](../src/model/attention.py) |
| [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) | DeepSeek-AI | 2024 | Multi-head latent attention (MLA): keys and values are rebuilt from a small cached vector | `LabMLAttention` in [attention.py](../src/model/attention.py) |

## Normalization

| Paper | Authors | Year | What it introduced | Used in |
| ----- | ------- | ---- | ------------------ | ------- |
| [Layer Normalization](https://arxiv.org/abs/1607.06450) | Ba, Kiros, Hinton | 2016 | LayerNorm: normalizes each token on its own, independently of the batch | `LayerNorm` in [norm.py](../src/model/norm.py) |
| [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) | Zhang, Sennrich | 2019 | RMSNorm: LayerNorm without the mean subtraction and the bias | `RMSNorm` in [norm.py](../src/model/norm.py) |

## Positional encodings

Sinusoidal positions come from *Attention Is All You Need*, listed above.

| Paper | Authors | Year | What it introduced | Used in |
| ----- | ------- | ---- | ------------------ | ------- |
| [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864) | Su et al. | 2021 | RoPE: rotates queries and keys according to their position | `RotaryEmbedding` in [positional.py](../src/model/positional.py) |
| [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409) | Press, Smith, Lewis | 2021 | ALiBi: penalizes attention scores in proportion to the distance | `alibi_slopes` and `alibi_bias` in [positional.py](../src/model/positional.py) |

## Model assembly

| Paper | Authors | Year | What it introduced | Used in |
| ----- | ------- | ---- | ------------------ | ------- |
| [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) | He et al. | 2015 | Residual connections, `x + f(x)`: a path for the gradient that never vanishes | `LabDecoderLayer` in [decoder_layer.py](../src/model/decoder_layer.py) |
| [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) | Xiong et al. | 2020 | Pre-norm trains stably with little warm-up; post-norm needs it | `norm_position` in [decoder_layer.py](../src/model/decoder_layer.py) |
| [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859) | Press, Wolf | 2017 | Weight tying: one matrix for the embeddings and the output head | `tie_word_embeddings` in [modeling.py](../src/model/modeling.py) |
| [Universal Transformers](https://arxiv.org/abs/1807.03819) | Dehghani et al. | 2018 | Applying the same layers several times | `num_loops` in [modeling.py](../src/model/modeling.py) |

## Training and evaluation

| Paper | Authors | Year | What it introduced | Used in |
| ----- | ------- | ---- | ------------------ | ------- |
| [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) | Loshchilov, Hutter | 2017 | AdamW: weight decay applied apart from the Adam step | `configure_optimizer` in [modeling.py](../src/model/modeling.py) |
| [Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour](https://arxiv.org/abs/1706.02677) | Goyal et al. | 2017 | Linear learning-rate warm-up | `lr_at` in [train.py](../src/train.py) |
| [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983) | Loshchilov, Hutter | 2016 | Cosine learning-rate decay (here without the restarts) | `lr_at` in [train.py](../src/train.py) |
| [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063) | Pascanu et al. | 2013 | Gradient clipping by the global norm | `grad_clip` in [train.py](../src/train.py) |
| [Mixed Precision Training](https://arxiv.org/abs/1710.03740) | Micikevicius et al. | 2017 | Matrix products in 16 bits, weights and optimizer in FP32 | `autocast_ctx` in [evaluate.py](../src/evaluate.py) |
| [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) | Kaplan et al. | 2020 | Loss as a power law of the non-embedding parameter count | `params_non_embedding` in [train.py](../src/train.py) |
| [PaLM: Scaling Language Modeling with Pathways](https://arxiv.org/abs/2204.02311) | Chowdhery et al. | 2022 | The FLOPs-per-token formula and the MFU | `flops_per_token` in [modeling.py](../src/model/modeling.py) |
| [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) | Hoffmann et al. | 2022 | About 20 training tokens per parameter for a fixed compute budget | token budget of [tinystories_llama.yaml](../configs/experiments/tinystories_llama.yaml) |

## Quantization

| Paper | Authors | Year | What it introduced | Used in |
| ----- | ------- | ---- | ------------------ | ------- |
| [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877) | Jacob et al. | 2017 | The affine and symmetric mapping between floats and integers | `quantize_weight` in [quantize.py](../src/quant/quantize.py) |
| [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339) | Dettmers et al. | 2022 | int8 for large transformers, with outliers handled apart | `bits=8` in [quantize.py](../src/quant/quantize.py) |
| [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323) | Frantar et al. | 2022 | int4 weights with error-correcting rounding | `group_size` in [quantize.py](../src/quant/quantize.py) |
| [AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978) | Lin et al. | 2023 | Protect the important channels before rounding | comparison only |
| [SmoothQuant](https://arxiv.org/abs/2211.10438) | Xiao et al. | 2022 | Move activation outliers into the weights | comparison only |
| [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) | Dettmers et al. | 2023 | NF4: non-uniform 4-bit levels | comparison only |

## Fine-tuning

| Paper | Authors | Year | What it introduced | Used in |
| ----- | ------- | ---- | ------------------ | ------- |
| [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) | Hu et al. | 2021 | A frozen weight plus a trainable low-rank correction `B @ A` | [lora.py](../src/finetune/lora.py) |
| [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255) | Aghajanyan et al. | 2020 | Fine-tuning needs far fewer degrees of freedom than the model has parameters | background |
| [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751) | Houlsby et al. | 2019 | Adapters: small new layers trained inside a frozen model | comparison only |
| [Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://arxiv.org/abs/2101.00190) | Li, Liang | 2021 | Train only extra vectors that the attention can read | comparison only |
| [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) | Liu et al. | 2024 | LoRA on the direction of the weights, with the length trained apart | comparison only |

## Generation

| Paper | Authors | Year | What it introduced | Used in |
| ----- | ------- | ---- | ------------------ | ------- |
| [Hierarchical Neural Story Generation](https://arxiv.org/abs/1805.04833) | Fan, Lewis, Dauphin | 2018 | Top-k sampling | `generate` in [generation.py](../src/infer/generation.py) |
