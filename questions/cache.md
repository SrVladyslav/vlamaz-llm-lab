# KV cache: questions and answers

Based on `KVCache` and `cache_append` in [`src/model/cache.py`](../src/model/cache.py). There is no attention
layer yet to use them, and no tests for them.

## 1. What problem does a KV cache solve?

A model generates text one token at a time. Without a cache, every step runs the whole sequence through the
model again, so attention costs O(T²) per step, with `T` the number of tokens so far.

With a cache, the work already done for the old tokens is kept. Only the new token goes through the model, and
attention costs O(T) per step: one query against `T` keys.

## 2. Why cache `k` and `v`, but not `q`?

The new token needs its own `q`, and the `k` and `v` of **every** token it attends to.

The `q` of an old token was only used to compute the output of that old token. That output is already done, and
with a causal mask it never changes, because old tokens cannot see new ones.

## 3. Does the cache change the output?

No. It only avoids repeating work. The results match a full recompute, apart from floating-point noise, as long
as the positions (question 8) and the mask (question 11) are right.

## 4. Prefill vs. decode: what is the difference?

| Phase   | Input of the forward pass | What happens to the cache          |
|---------|---------------------------|------------------------------------|
| Prefill | The whole prompt          | Filled with all the prompt tokens  |
| Decode  | One new token             | Grows by one token at every step   |

## 5. How does `cache_append` work?

It glues the new tensor to the stored one, saves the result and returns it:

```
cached:  (B, H, T_past, d)
new:     (B, H, T_new,  d)
result:  (B, H, T_past + T_new, d)
```

`dim=-2` is the sequence dimension in `(B, H, T, d)`. All the other dimensions must match.

If `layer_cache` is `None`, caching is off and the input comes back unchanged. The attention code can then call
`cache_append` in both cases, without an `if` of its own.

## 6. Can I see it with numbers?

One layer, 4 heads of 32 dimensions, `float32` (4 bytes per number):

```python
import torch

from src.model.cache import KVCache, cache_append

cache = KVCache()
for t_new in (3, 1):                                # a prompt of 3 tokens, then 1 new token
    for name in ("k", "v"):
        new = torch.randn(1, 4, t_new, 32)          # (B, H, T_new, d)
        full = cache_append(cache.layer(0), name, new, dim=-2)
    print(full.shape, cache.num_bytes())
```

| Step    | Shape of `k` and of `v` | `num_bytes()` |
|---------|-------------------------|---------------|
| Prefill | (1, 4, 3, 32)           | 3072          |
| Decode  | (1, 4, 4, 32)           | 4096          |

## 7. Why one dictionary per layer, and why `setdefault`?

Each layer has its own weights, so it produces its own `k` and `v`. A dictionary also lets each kind of
attention store what it needs, under its own names.

`layer(idx)` uses `setdefault`, which **stores** the empty dictionary the first time. With `get(idx, {})`, the
caller would get a temporary dictionary, `cache_append` would write into it, and the tensors would be lost.

## 8. What is `seq_len` for, and who updates it?

It is the number of tokens already processed, which is also the position of the next one. It is the `offset`
that the positional encodings take (see [RoPE, question 12](rope.md#12-how-is-it-implemented)).

Nothing in `cache.py` changes it. The caller has to add the number of new tokens **once per forward pass**,
after all the layers have run. Adding it inside each layer would give the later layers the wrong positions.

## 9. How much memory does it use?

```
bytes = 2 · L · B · H_kv · T · head_dim · bytes_per_number
```

The `2` is for `k` and `v`, `L` is the number of layers and `H_kv` the number of key/value heads.

With the `ModelConfig` defaults (`L = 4`, `head_dim = 32`), `B = 1`, `T = 256` and `float32`:

| `num_key_value_heads` | Kind | Cache size |
|-----------------------|------|------------|
| 4                     | MHA  | 1 MiB      |
| 2                     | GQA  | 512 KiB    |
| 1                     | MQA  | 256 KiB    |

It grows linearly with `T` and `B`. With `float16` or `bfloat16` it is half as big.

## 10. How do GQA, MQA and MLA change what is cached?

- **GQA / MQA**: several query heads share one key/value head. The cache should keep only the `H_kv` heads, and
  repeat them to match the query heads **after** reading from it. Repeating first would lose the memory saving.
- **MLA** (DeepSeek-V2): instead of `k` and `v` for every head, it keeps a small compressed vector and a few
  extra key dimensions for RoPE. With the config defaults that is 32 + 16 = 48 numbers per token and layer,
  against 256 for MHA. It is not implemented here yet.

## 11. What happens with the causal mask?

With a cache there are more keys than queries: `T_new` queries against `T_past + T_new` keys.

`is_causal=True` in PyTorch's `scaled_dot_product_attention` assumes that the first query is at the same
position as the first key. That is false as soon as something is cached.

- **One new token**: no mask is needed. It is the last one, so it may see everything.
- **Several new tokens**: build the mask with the diagonal moved by `T_past`:

```python
mask = torch.ones(T_new, T_past + T_new, dtype=torch.bool).tril(diagonal=T_past)   # True = may attend
```

## 12. What is the cost of `torch.cat`?

Every call allocates a new tensor and copies all the old values into it. The copy gets longer at every step.

The alternative is a **static cache**: allocate room for the maximum length once, and write each new token into
its slot. It avoids the copies and keeps the shapes fixed, which compilers like, but it reserves the memory from
the start. This project uses the simpler growing version, like `DynamicCache` in Hugging Face Transformers.

## 13. Is the cache used during training?

No. In training, the whole sequence goes through the model in a single forward pass, so there is nothing to
reuse.
