# Papers

The key papers behind the attention, normalization and positional encoding code. This is not the full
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
