# MLP: questions and answers

Based on `LabMLP`, `LabGatedMLP` and `LabSparseMoE` in [`src/model/mlp.py`](../src/model/mlp.py) and the tests
in [`tests/test_mlp.py`](../tests/test_mlp.py).

Interview-style questions, from architecture to debugging. Try to answer each one before reading on.
The snippets run from the root of the repository.

- [Architecture](#architecture): 1 to 7
- [Gating and sizing](#gating-and-sizing): 8 to 11
- [Mixture of Experts](#mixture-of-experts): 12 to 19
- [Systems and debugging](#systems-and-debugging): 20 to 24

---

## Architecture

### 1. The MLP never mixes tokens. Why is a Transformer not just attention, then?

The two blocks do different jobs:

| Block     | Mixes           | What it does                                  |
|-----------|-----------------|-----------------------------------------------|
| Attention | Across tokens   | Gathers information from other positions      |
| MLP       | Across channels | Transforms what each token has, nonlinearly   |

For a fixed set of attention weights, attention only takes weighted averages of linear projections of the
tokens. It can move information around, but its ability to compute new nonlinear features from it is limited.
The MLP does that part. Stacking layers alternates "collect" and "process".

### 2. What follows from the MLP being "position-wise"?

`y[b, t]` depends only on `x[b, t]`. So:

- It needs no causal mask and no KV cache. In decoding, it only runs on the new token.
- It can be computed in chunks along `T` to save memory, with the same result.
- `B` and `T` can be merged into one dimension `N`, which is what `LabSparseMoE` does.
- It can be split across devices along `B` or `T` with no communication.

```python
import torch

from src.config import ModelConfig
from src.model.mlp import make_mlp

mlp = make_mlp(ModelConfig(mlp_type="gated"))
x = torch.randn(2, 10, 128)
chunked = torch.cat([mlp(part) for part in x.split(3, dim=1)], dim=1)
torch.testing.assert_close(chunked, mlp(x))
```

The exception in this file is the MoE **auxiliary loss**: it is a statistic over all the tokens of the batch,
so splitting the batch changes how it is computed.

### 3. Without an activation function, what would the MLP be?

A single linear layer: `W_down (W_up x) = (W_down W_up) x`. All the `d_ff` width would be wasted.

Follow-up: **is the gated MLP also linear without an activation?** No. It becomes
`W_down ((W_gate x) ⊙ (W_up x))`, which is **quadratic** in `x`. Doubling the input multiplies the output by 4:

```python
import torch
import torch.nn as nn

from src.config import ModelConfig
from src.model.mlp import make_mlp

mlp = make_mlp(ModelConfig(mlp_type="gated"))
mlp.act_fn = nn.Identity()
x = torch.randn(1, 128)
torch.testing.assert_close(mlp(2 * x), 4 * mlp(x))
```

So the elementwise product is a nonlinearity on its own.

### 4. You shuffle the `d_ff` hidden neurons. Does the model change?

Not if you shuffle them consistently: the same permutation on the rows of `up_proj` and on the columns of
`down_proj` (plus the rows of `gate_proj` in the gated version).

```python
import torch

from src.config import ModelConfig
from src.model.mlp import make_mlp

mlp = make_mlp(ModelConfig(mlp_type="gated"))
x = torch.randn(4, 128)
before = mlp(x)

perm = torch.randperm(mlp.up_proj.out_features)
with torch.no_grad():
    mlp.gate_proj.weight.copy_(mlp.gate_proj.weight[perm])
    mlp.up_proj.weight.copy_(mlp.up_proj.weight[perm])
    mlp.down_proj.weight.copy_(mlp.down_proj.weight[:, perm])

torch.testing.assert_close(mlp(x), before)
```

This works because the activation is elementwise. It matters when merging or averaging two trained models:
neuron 7 of one model does not correspond to neuron 7 of the other.

### 5. Where does a model "store" facts, and what is the key-value view of the MLP?

Write the output of a dense MLP as a sum over hidden neurons:

```
MLP(x) = Σᵢ φ(keyᵢ · x) · valueᵢ
```

`keyᵢ` is row `i` of `up_proj`, and `valueᵢ` is column `i` of `down_proj`. Each neuron asks "how much does
this token match my key?" and adds its value to the residual stream in that proportion (Geva et al., 2021).

It is a useful intuition, not a strict law: single neurons often respond to several unrelated things, and
knowledge is also spread over many neurons and layers.

### 6. Sequential block or parallel block?

```
Sequential (Llama):   h = x + Attn(norm(x))
                      y = h + MLP(norm(h))

Parallel (GPT-J, PaLM):   y = x + Attn(norm(x)) + MLP(norm(x))
```

In the parallel version both branches read the same input. It needs fewer norms and allows fusing matrix
multiplications, which is faster at scale. The price is that the MLP cannot use what attention has just
gathered in the same layer.

`mlp.py` supports both, because the norm and the residual connection live outside it.

### 7. The MLP inner layer is huge. Does it increase the dimension of what it can write?

No. The output is `W_down · h`, so it lies in the column space of `down_proj`, of dimension at most `C`.

The wide layer does not give a bigger output space. It gives more nonlinear features to choose from when
building the `C` output numbers.

---

## Gating and sizing

### 8. What is SwiGLU, and why might gating help?

```
SwiGLU(x) = W_down ( SiLU(W_gate x) ⊙ (W_up x) )
```

One branch computes content, the other a per-channel multiplier that depends on the same token.

- It creates multiplicative interactions between two directions of the input.
- The content branch is linear, so its gradient is only scaled by the gate, not squashed by an activation.

The honest answer in an interview: the evidence is mainly empirical (Shazeer, 2020). The paper itself offers
no theoretical explanation.

Watch out: the gate is **not** limited to `[0, 1]`, since SiLU is unbounded. And with the default
`hidden_act = "gelu"`, this repo builds a GEGLU, not a SwiGLU.

### 9. Why does Llama use `d_ff ≈ 8C/3` and not `4C`?

To keep the same number of parameters with three matrices instead of two:

```
dense:  2 · C · 4C   = 8C²
gated:  3 · C · 8C/3 = 8C²
```

This repo then rounds up to a multiple of 8, because it suits GPU kernels. With `C = 128`: 341 becomes 344.

Follow-up: **the trade-off?** The gated MLP has fewer channels (`8C/3` against `4C`). It wins because each
channel is more expressive, not because the model is bigger.

### 10. Where are the parameters of Llama 2 7B?

`C = 4096`, 32 layers, `d_ff = 11008` (`8C/3` rounded up to a multiple of 256), vocabulary of 32000, and as
many KV heads as query heads.

| Part                          | Formula              | Parameters    |
|-------------------------------|----------------------|---------------|
| Attention, one layer          | 4 · 4096²            | 67,108,864    |
| MLP, one layer                | 3 · 4096 · 11008     | 135,266,304   |
| MLP, 32 layers                |                      | 4,328,521,728 |
| Embeddings + output head      | 2 · 32000 · 4096     | 262,144,000   |
| **Whole model** (with norms)  |                      | 6,738,415,616 |

The MLPs are **64%** of the model, about twice the attention. That is why MoE replaces the MLP and not the
attention.

### 11. What does the MLP cost in compute and memory?

**Compute.** Each weight is used once per token, so multiply-adds per token equal the number of weights:
about `8C²` per layer, or 135M for Llama 2 7B (about 270M FLOPs).

**Memory during training.** The activations of shape `(B, T, d_ff)` are kept for the backward pass. For
`B = 8`, `T = 4096`, `d_ff = 11008` in `bfloat16`, **one** such tensor takes 688 MiB, in **one** layer. The
gated MLP holds several of them. This is why activation checkpointing helps so much.

**Memory during generation.** Almost nothing: no cache, and only one token at a time.

---

## Mixture of Experts

### 12. How can MoE have more parameters and the same compute?

There are `E` experts, but each token uses only `k`. In this repo each expert has `d_ff // k`, so the `k`
active ones add up to one dense gated MLP.

With `C = 128`, `E = 4`, `k = 2`:

| What                   | Parameters |
|------------------------|------------|
| One expert             | 66,048     |
| Active per token       | 132,096    |
| All experts            | 264,192    |
| Router                 | 512        |

Twice the parameters, the same compute. In general, `E/k` times.

Follow-up: **do real models divide `d_ff` by `k`?** Not necessarily. In Mixtral 8x7B each of the 8 experts
is a full-size MLP and `k = 2`: about 47B parameters in total, 13B active.

### 13. Does MoE save memory?

No. Every expert must be loaded, because any token may choose any of them. MoE saves **compute** per token,
not memory. A 47B MoE that "runs like a 13B model" still needs the memory of a 47B model.

It also changes the bottleneck of decoding: with batch size 1, each step reads the weights of different
experts, and memory bandwidth matters more than arithmetic.

### 14. Which router weights get a gradient from the task loss?

With `k ≥ 2`, only those of the **selected** experts. With two of them, `i` and `j`, the renormalised weight is:

```
wᵢ = pᵢ / (pᵢ + pⱼ) = exp(zᵢ) / (exp(zᵢ) + exp(zⱼ))
```

The softmax denominator cancels: it is a softmax over the selected logits only. The logits `z` of the other
experts do not appear at all.

So the task loss can learn "expert `i` was better than expert `j`", but it never learns "you should have
picked another one". The top-k choice itself is not differentiable.

### 15. Spot the bug: `num_experts_per_tok = 1`

With `k = 1`, what is `wᵢ = pᵢ / pᵢ`?

Always **1**. The output no longer depends on the router probabilities, so the router gets **no gradient**
from the task loss (only floating-point noise). Only the auxiliary loss trains it, and that loss only cares about balance. Routing never
learns which expert suits which token.

```python
import torch

from src.config import ModelConfig
from src.model.mlp import make_mlp

moe = make_mlp(ModelConfig(mlp_type="moe", num_experts_per_tok=1))
moe(torch.randn(2, 5, 128)).pow(2).sum().backward()
assert moe.gate.weight.grad.abs().max() < 1e-4        # rounding noise; with k = 2 it is of order 1
```

The fix is to skip the renormalisation when `k = 1`, so the output is `p · expert(x)`, as in the Switch
Transformer. It is not fixed in the repo yet.

### 16. What is router collapse, and how does the balance loss fight it?

A few experts get most tokens, train more, and so get chosen even more. The others stop learning.

```
aux = E · Σₑ fₑ · Pₑ
```

`fₑ` is the fraction of routing decisions that went to expert `e`, and `Pₑ` its mean probability.

With `E = 4`, `k = 2`:

| Situation                     | `f`              | `P`              | `aux` |
|-------------------------------|------------------|------------------|-------|
| Perfect balance               | ¼, ¼, ¼, ¼       | ¼, ¼, ¼, ¼       | 1     |
| Everything to experts 0 and 1 | ½, ½, 0, 0       | ½, ½, 0, 0       | 2     |

`fₑ` comes from counting choices, so it has no gradient. The gradient goes through `Pₑ`, with
`∂aux/∂Pₑ = E · fₑ`: the more loaded an expert, the harder its probability is pushed down.

### 17. What is the maximum of that loss? Can it be below 1?

**Maximum: `E/k`.** A token cannot choose the same expert twice, so `fₑ ≤ 1/k`, and `Σ Pₑ = 1`.

**Below 1: yes.** `f` and `P` are different statistics. Here two tokens barely prefer expert 0 and one
strongly prefers expert 1 (`E = 2`, `k = 1`):

```python
import torch
import torch.nn.functional as F

probs = torch.tensor([[0.55, 0.45], [0.55, 0.45], [0.05, 0.95]])
load = F.one_hot(probs.argmax(-1), 2).float().mean(0)          # [2/3, 1/3]
aux = 2 * (load * probs.mean(0)).sum()                         # P = [0.38, 0.62]
assert 0.92 < aux < 0.93
```

So a value near 1 does not prove that routing is balanced. Look at the load itself (`last_load`).

Also, with `k = E` the loss is always exactly 1 and does nothing.

### 18. Besides an auxiliary loss, how else can experts be balanced or organised?

| Idea                       | How it works                                              | Seen in          |
|----------------------------|-----------------------------------------------------------|------------------|
| Capacity factor            | Each expert takes a fixed number of tokens, extra ones are dropped | GShard, Switch |
| Bias-based balancing       | A per-expert bias, adjusted by load, only affects the choice | DeepSeek-V3    |
| Shared experts             | Some experts process every token, for common knowledge    | DeepSeek-V2, V3  |
| Fine-grained experts       | Many small experts and a larger `k`: more combinations    | DeepSeekMoE      |

This repo only has the auxiliary loss.

### 19. Why loop over experts and not over tokens? How would production code differ?

Each expert then processes all its tokens in one matrix multiplication. A loop over tokens would do thousands
of tiny ones.

The loop over experts is still sequential, and `nonzero` produces shapes that depend on the data, which forces
the GPU to synchronise and is bad for `torch.compile`. Faster options:

- Sort the tokens by expert once and run one grouped (batched) matrix multiplication.
- Fixed capacity per expert, so that the shapes are static.
- **Expert parallelism**: put different experts on different GPUs and exchange tokens with all-to-all
  communication. Load balance then also decides how long the other GPUs wait.

---

## Systems and debugging

### 20. How would you split a huge dense MLP across two GPUs (tensor parallelism)?

As in Megatron-LM:

1. Split `up_proj` along its **output** dimension, so each GPU computes half of the hidden neurons. Megatron
   calls this "column parallel".
2. Apply the activation locally. It is elementwise, so nothing has to be exchanged.
3. Split `down_proj` along its **input** dimension ("row parallel"): each GPU produces a **partial** output of
   size `C`.
4. Add the partial outputs with one all-reduce.

In PyTorch, `nn.Linear` stores the weight as `(out, in)`, so step 1 splits dimension 0 of `up_proj.weight` and
step 3 splits dimension 1 of `down_proj.weight`. Question 4 shows why neurons can be grouped freely.

### 21. Why is the router softmax computed in FP32?

Probabilities of similar experts can be very close, and `bfloat16` has only 2 to 3 significant digits. FP32
keeps the top-k choice and the normalisation more precise, at a negligible cost.

Follow-up: **does `.float()` recover everything?** No. If the router output is already `bfloat16` (for example
under autocast), the precision lost there stays lost.

### 22. Why `nn.ModuleList` and not a Python list for the experts?

A plain list does not register the modules. The experts would be missing from `parameters()` and
`state_dict()`, so the optimizer would never update them, they would not be saved, and `.to(device)` would not
move them. No error is raised at construction.

```python
import torch.nn as nn


class Broken(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = [nn.Linear(4, 4)]


assert len(list(Broken().parameters())) == 0
```

### 23. You set `router_aux_loss_coef`, but routing still collapses. What do you check?

1. **Is the loss added at all?** `LabSparseMoE` only stores `aux_loss`. The training loop must do
   `loss = ce + coef * aux`, and there is no training loop in the repo yet.
2. Is it collected from **every** MoE layer?
3. With `num_loops > 1`, a reused layer keeps only the last value.
4. Is `k = E`? Then the loss is constant.
5. Is `k = 1`? See question 15.
6. Log `last_load` per layer. The loss alone can hide an imbalance (question 17).
7. Only then tune the coefficient: too small allows collapse, too large forces uniform routing and hurts
   specialisation.

### 24. When would you choose `mlp`, `gated` or `moe`?

| Type    | Choose it when                                          | Cost                                      |
|---------|---------------------------------------------------------|-------------------------------------------|
| `mlp`   | You want a simple baseline, or to load GPT-2 style weights (rename and transpose them, with `mlp_bias=True`) | Lower quality per parameter |
| `gated` | Default for a modern dense model                        | Three matrices, more activation memory    |
| `moe`   | You have memory to spare and want more capacity per unit of compute | More memory, balancing, harder to serve |

To compare them fairly, fix what you care about (parameters, compute per token or memory). They cannot all be
equal at once: in this repo the default MoE matches the compute of `gated`, with twice the parameters.
