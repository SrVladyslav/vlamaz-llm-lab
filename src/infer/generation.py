"""Autoregressive text generation with a KV cache.

The argument names follow Hugging Face's `generate`.

THE LOOP
--------
The model predicts ONE next token at a time. To generate n tokens we repeat:

    1. run the model on the tokens,
    2. take the logits of the LAST position (one raw score per vocabulary
       token, saying how good it is as the next one),
    3. choose a token from those scores,
    4. append it and go back to 1.

It is "autoregressive" because every output becomes part of the next input.

THE KV CACHE
------------
Attention compares the query of a token with the keys of all previous tokens
and mixes their values. The causal mask stops a token from seeing later ones,
so the key and value of an old token never change when new tokens arrive. They
can be computed once and stored (see model/cache.py).

    without cache: every step reprocesses all T tokens   -> O(T^2) attention
    with cache:    every step processes only the new one -> O(T)   attention

The cache makes generation faster, but costs memory that grows with every token.

TWO PHASES
----------
    prefill  the whole prompt in one forward pass; it fills the cache.
             Many tokens are processed in parallel, so the speed is limited by
             how fast the hardware computes (compute-bound).

    decode   one token per forward pass; only the q/k/v of the new token are
             computed. Each step does little math but still has to read all the
             weights and the whole cache, so the speed is limited by how fast
             memory can be read (memory-bound).

CHOOSING THE TOKEN
------------------
    logits -> temperature -> top-k -> top-p -> softmax -> random draw

or, with do_sample=False, simply the highest logit (greedy).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..model.cache import KVCache


def sample_next_token(
    logits,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
):
    """Choose the next token of every sequence from its logits.

    The model does not output words, it outputs scores. This function is the
    "decoding strategy" that turns those scores into one token. It changes the
    style of the text a lot without touching the model weights.

    Args:
        logits (torch.Tensor): Scores of the last position, shape (B, V), with
            B sequences and V tokens in the vocabulary.
        do_sample (bool): Draw at random (True) or take the best (False). With
            False, temperature, top_k and top_p are ignored.
        temperature (float): How random the draw is. 1.0 = unchanged.
        top_k (int | None): Keep only the k most likely tokens. None = all.
        top_p (float | None): Keep only the most likely tokens that together
            cover this much probability. None = all.

    Returns:
        torch.Tensor: The chosen token ids, shape (B, 1).
    """
    # GREEDY: always the highest score. The same prompt always gives the same
    # text, which is useful for tests and benchmarks, but it tends to fall into
    # repetitive loops. keepdim keeps the shape (B, 1), ready to be appended.
    if not do_sample:
        return logits.argmax(dim=-1, keepdim=True)

    # TEMPERATURE: divide the logits BEFORE the softmax. This stretches or
    # shrinks the differences between them, without changing their order.
    # Example with logits [2, 1, 0]:
    #
    #     temperature 0.5 -> probabilities [0.87, 0.12, 0.02]  more predictable
    #     temperature 1.0 -> probabilities [0.67, 0.24, 0.09]  the model as is
    #     temperature 2.0 -> probabilities [0.51, 0.31, 0.19]  more surprising
    #
    # max(..., 1e-6) avoids a division by zero: temperature=0 then behaves like
    # greedy, because the best token takes practically all the probability.
    logits = logits / max(temperature, 1e-6)

    # TOP-K (Fan et al., 2018, arXiv:1805.04833): keep the k best tokens.
    # Why: the vocabulary has a long tail of very unlikely tokens. Each one is
    # improbable, but there are so many that together they get drawn now and
    # then, and one bad token can derail the rest of the text.
    if top_k is not None:
        # topk returns the k largest values sorted from high to low, so the
        # last column is the k-th one: our threshold, one per sequence (B, 1).
        # min() covers a k larger than the vocabulary.
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
        # A logit of -inf becomes probability exactly 0 after the softmax, so
        # that token can never be drawn. Tokens tied with the k-th one stay.
        logits = logits.masked_fill(logits < kth, float("-inf"))

    # TOP-P or "nucleus" sampling (Holtzman et al., 2019, arXiv:1904.09751):
    # keep the smallest set of top tokens whose probabilities add up to top_p.
    # Why, if we have top-k: k is fixed, but the model's confidence is not.
    # When one token is almost certain, top-p keeps just that one; when many
    # are plausible, it keeps many.
    if top_p is not None:
        # Sort from most to least likely, remembering in idx where each token
        # was in the vocabulary.
        sorted_logits, idx = logits.sort(dim=-1, descending=True)
        # Running total of the probability: cum[i] = p[0] + ... + p[i].
        cum = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        # cum - p = probability of all the tokens BEFORE this one. A token is
        # removed only if the ones before it already cover more than top_p. So
        # the token that crosses the threshold is kept, and the first token
        # (nothing before it) always survives. Example, top_p = 0.7:
        #
        #     probability      0.50   0.30   0.15   0.05
        #     mass before      0.00   0.50   0.80   0.95
        #     result           keep   keep   remove remove
        remove = cum - F.softmax(sorted_logits, dim=-1) > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        # Undo the sort: scatter writes each value back into its original
        # vocabulary position, so that position = token id again.
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)

    # SAMPLE: the softmax turns the surviving logits into probabilities that
    # add up to 1 (renormalized after the cuts), and multinomial draws one
    # token per sequence according to them. Call torch.manual_seed() first to
    # get reproducible draws.
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)


# no_grad: we are not training, so PyTorch does not need to remember how the
# results were computed. This saves a lot of memory and some time.
@torch.no_grad()
def generate(
    model,
    input_ids,
    max_new_tokens: int,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    use_cache: bool = True,
    eos_token_id: int | None = None,
):
    """Generate up to `max_new_tokens` tokens after the prompt `input_ids`.

    Args:
        model: A LabForCausalLM.
        input_ids (torch.Tensor): Prompt token ids of shape (B, T0).
        max_new_tokens (int): Maximum number of tokens to append.
        do_sample, temperature, top_k, top_p: How each token is chosen, see
            sample_next_token.
        use_cache (bool): Reuse the keys/values of the previous tokens. It is
            switched off if the result could be longer than the model's context.
        eos_token_id (int | None): "End of sequence" token. Generation stops
            early when every sequence of the batch produces it in the same
            step. None = never stop early.

    Returns:
        torch.Tensor: Shape (B, T0 + n) with n <= max_new_tokens, prompt
            included.
    """
    # Evaluation mode switches dropout off: at inference we want the whole
    # network, not a random part of it. The model STAYS in eval mode after this
    # function, so call model.train() again if you generate during training.
    model.eval()

    # The context window: the longest sequence the model can handle, because
    # its position information is built for this many positions.
    max_len = model.config.max_position_embeddings

    # The cache only grows: it cannot forget the oldest token to make room. If
    # the output may exceed the window, we give up the cache for the whole run
    # and slide a window over the text instead (slower, but it keeps going).
    # The test is slightly strict: the last token is never fed back to the
    # model, so one token more would still fit.
    if use_cache and input_ids.size(1) + max_new_tokens > max_len:
        use_cache = False

    # A new, empty cache for this call. The model fills it in place.
    cache = KVCache() if use_cache else None

    ids = input_ids  # everything so far: prompt + generated tokens
    step_input = ids  # what the model reads next. PREFILL: the whole prompt

    for _ in range(max_new_tokens):
        if cache is None:
            # Without a cache the model remembers nothing between steps, so it
            # must read the text again: at most the last max_len tokens. Older
            # tokens fall out of the window and the model no longer sees them.
            step_input = ids[:, -max_len:]

        # logits: (B, T, V), a prediction of the next token at EVERY position.
        # Position t predicts token t+1, so only the last position predicts a
        # token we do not have yet: we keep that one, giving (B, V).
        logits = model(step_input, cache=cache).logits[:, -1, :]

        nxt = sample_next_token(logits, do_sample, temperature, top_k, top_p)

        # Append along the time dimension: (B, T) + (B, 1) -> (B, T + 1).
        ids = torch.cat([ids, nxt], dim=1)

        # DECODE: with a cache, the next forward needs only the new token. The
        # model knows its position from the number of tokens in the cache.
        step_input = nxt

        # Stop early only if ALL sequences emit EOS in this same step. This is
        # a simplification: a sequence that finished earlier keeps generating.
        # Hugging Face tracks each sequence and pads the finished ones.
        if eos_token_id is not None and (nxt == eos_token_id).all():
            break

    return ids
