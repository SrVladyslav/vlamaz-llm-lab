"""Autoregressive text generation.

The model predicts ONE next token at a time. To generate n tokens we repeat:

    1. run the model on the tokens so far,
    2. take the logits of the LAST position (they score the next token),
    3. choose a token from them,
    4. append it and go back to 1.

With the KV cache (use_cache=True) step 1 only processes the NEW token, because
the keys and values of the previous ones are already stored (see model/cache.py).
Without it, the whole sequence is processed again at every step.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..model.cache import KVCache


def generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_k: int | None = None,
    use_cache: bool = True,
) -> torch.Tensor:
    """Generate `max_new_tokens` tokens after the prompt `input_ids`.

    The caller is responsible for `model.eval()` (so dropout is off) and for
    `torch.no_grad()` (LabForCausalLM.generate already applies it).

    How the next token is chosen:

        do_sample=False: greedy, the token with the highest logit. Fully
            deterministic, so with and without cache the output is identical.
        do_sample=True: a random draw from softmax(logits / temperature).
            temperature < 1 sharpens the distribution (less random), > 1
            flattens it. top_k keeps only the k most likely tokens before the
            draw, so very unlikely tokens are never picked (Fan et al., 2018,
            arXiv:1805.04833).

    Args:
        model: A LabForCausalLM.
        input_ids (torch.Tensor): Prompt token ids of shape (B, T0).
        max_new_tokens (int): How many tokens to append.
        do_sample (bool): Sample (True) or take the argmax (False).
        temperature (float): Logit divisor when sampling. Must be > 0.
        top_k (int | None): Sample only among the k best tokens. None = all.
        use_cache (bool): Reuse the keys/values of the previous tokens.

    Returns:
        torch.Tensor: Shape (B, T0 + max_new_tokens), prompt included.

    Raises:
        ValueError: If the prompt plus the new tokens exceed the model's
            max_position_embeddings (raised by the model itself).
    """
    ids = input_ids
    cache = KVCache() if use_cache else None

    for step in range(max_new_tokens):
        # With a cache, the prompt goes in once (step 0) and afterwards only
        # the last token: the rest is already stored. Without it, everything
        # is recomputed from scratch.
        model_input = ids[:, -1:] if (use_cache and step > 0) else ids

        # logits: (B, T, V). Only the last position predicts the next token.
        # float() so that softmax/argmax are computed in FP32 under autocast.
        logits = model(model_input, cache=cache).logits[:, -1].float()

        if do_sample:
            logits = logits / temperature
            if top_k is not None:
                # Everything below the k-th best logit is removed.
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # (B, 1)
        else:
            next_id = logits.argmax(dim=-1, keepdim=True)  # (B, 1)

        ids = torch.cat([ids, next_id], dim=1)

    return ids
