# RoPE: questions and answers

Based on `RotaryEmbedding` in [`src/model/positional.py`](../src/model/positional.py) and the tests in
[`tests/test_positional.py`](../tests/test_positional.py).

## 1. Why does attention need positional information?

Attention on its own has no notion of word order. Without positions, "the dog bites a man" and
"a man bites the dog" give each word the same information to work with.

## 2. What is RoPE, in one sentence?

RoPE (Rotary Position Embedding) rotates the query `q` and the key `k` by an angle proportional to their
position, so that their dot product depends on the relative position and not on the absolute one.

## 3. Why does `q·k` depend only on `m − n`?

Picture `q` and `k` as two arrows. `q` is rotated according to its position `m`, and `k` according to its
position `n`. The dot product depends on the angle between the two arrows. If you add 30 to both `m` and `n`,
both arrows turn by the same extra amount, so the angle between them does not change.

Writing `R(a)` for "rotate by angle `a`" and `θ` for the frequency of a pair of dimensions:

```
(R(mθ)·q) · (R(nθ)·k) = qᵀ R(mθ)ᵀ R(nθ) k
                      = qᵀ R((n − m)θ) k
```

The step that matters is `R(a)ᵀ = R(−a)`: the transpose of a rotation is the rotation in the opposite
direction. After that, `m` and `n` only appear as `n − m`.

With more than 2 dimensions, the vector is split into pairs, each with its own `θ`. The property holds for
every pair, so it also holds for their sum.

## 4. What does `test_rope_is_relative` check?

```python
rope = RotaryEmbedding(8, 64)                                   # 8 dimensions, 64 positions
q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)         # one q and one k: (B, H, T, d)

def score(m, n):
    return (rope(q, offset=m) * rope(k, offset=n)).sum()        # q at position m, k at position n

torch.testing.assert_close(score(10, 7), score(40, 37))         # same distance, same score
assert not torch.isclose(score(10, 7), score(10, 2))            # different distance, different score
```

`offset` says which position the first token is at. Here each tensor has a single token, so `offset` is
simply its position.

## 5. Why is the second assert needed?

The first assert alone is not enough. A RoPE that did nothing would give the same score for every pair of
positions, and it would pass. The second assert proves that position actually changes the score.

## 6. Can I see it with numbers?

Take a single pair of dimensions, `q = k = (1, 0)` and `θ = 1`. The score is then `cos(m − n)`.

| `m`, `n` | distance | score |
|----------|----------|-------|
| 10, 7    | 3        | −0.99 |
| 40, 37   | 3        | −0.99 |
| 10, 2    | 8        | −0.15 |

## 7. Does closer always mean a higher score?

No. In the table above, distance 8 scores higher than distance 3. RoPE makes the relative position visible
to attention, but it does not force nearby tokens to win.

ALiBi does something different: it subtracts `slope · distance` from the scores, so for the same content
score, a farther token is always penalized more.

## 8. Does the score depend only on the distance?

No. It also depends on the content of `q` and `k`. What disappears is the **absolute** position.

The distance also has a sign: `m − n = 3` and `m − n = −3` generally give different scores.

## 9. Why rotate `q` and `k`, but not `v`?

Position is needed to decide **how much** each token attends to each other token, and that is computed from
`q·k`. `v` is the content that gets mixed afterwards. Rotating `v` would leave a rotation that depends on the
absolute position inside the attention output.

## 10. Does RoPE work on sequences longer than the ones seen in training?

It is not guaranteed. The formula is defined for any position, but the model has never seen the larger
relative distances. Extending the context usually needs extra techniques, such as rescaling the frequencies.

Note also that this implementation only precomputes angles for `max_len` positions.

## 11. Why does a rotation preserve the norm?

A rotation changes the direction of a vector, not its length. For each pair:

```
(a·cos − b·sin)² + (a·sin + b·cos)² = a² + b²
```

because `cos² + sin² = 1`. This is what `test_rope_preserves_norm` checks. So RoPE adds position without
making `q` or `k` larger or smaller.

## 12. How is it implemented?

Without building any rotation matrix:

```python
x * cos + self.rotate_half(x) * sin
```

- `rotate_half` turns `[x1, x2]` into `[-x2, x1]`, where `x1` and `x2` are the two halves of the vector.
- Dimension `i` is paired with dimension `i + d/2`. With `d = 8`, the pairs are (0,4), (1,5), (2,6), (3,7).
- Pair `i` has frequency `θᵢ = 10000^(−2i/d)`. With `d = 8`: 1, 0.1, 0.01 and 0.001. Some pairs rotate fast
  and others slowly, which encodes position at different scales.
- `cos` and `sin` are precomputed and stored as buffers. RoPE has no trainable parameters.
- With a KV cache, `offset` tells the module the real position of the new tokens.
