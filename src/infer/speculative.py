"""Speculative decoding, greedy version.

Papers: Leviathan et al., 2023 (arXiv:2211.17192) and Chen et al., 2023
(arXiv:2302.01318).

THE PROBLEM
-----------
Normal generation (generation.py) needs one forward pass of the model for every
new token. During decode the bottleneck is not doing the math, it is reading the
model's weights from memory: each forward reads ALL of them to produce a single
token. A forward that predicts several positions at once reads them only once
and costs almost the same.

THE IDEA
--------
The catch: to predict token t+2 we need token t+1, which we do not have yet. So
we guess it, with two models:

    DRAFT   a small, cheap model. It guesses the next `num_draft` tokens.
    TARGET  the big model, whose output we want. It checks all the guesses in
            ONE forward pass.

We keep the guesses while they match what the target would have chosen. At the
first disagreement we take the target's token and throw away the rest.

One round with num_draft = 4, after the text "The cat":

    draft proposes           sat    on     a      mat
    target would choose      sat    on     the    mat    .
    result                   keep   keep   "the"  discarded

    added to the text: sat on the      (3 tokens with 1 target forward)

"mat" is discarded even though it matches: the target chose it after reading
"a", and that text no longer exists.

THE GUARANTEE
-------------
The output is the SAME as greedy decoding with the target alone (apart from
tiny floating point differences that could flip a near tie). The draft only
changes the SPEED, never the text:

    good draft   many guesses accepted, up to num_draft + 1 tokens per forward
    bad draft    1 token per target forward, like normal generation, and the
                 time spent in the draft is wasted

Both models must share the same vocabulary (same tokenizer).

SIMPLIFIED FOR STUDY
--------------------
- No KV cache in either model: every forward reprocesses the whole sequence, so
  do not expect a real speed-up here. Count the target forwards instead. With a
  cache we would also have to remove the entries of the rejected tokens, which
  KVCache cannot do yet.
- Greedy only. To sample exactly from the target's distribution, the papers use
  rejection sampling: a guess is accepted with a probability that depends on
  how likely both models found it.
- Batch size 1: each sequence of a batch would accept a different number of
  tokens, so their lengths would no longer match.
"""

from __future__ import annotations

import torch


# no_grad: inference only, so no memory is spent on gradients.
@torch.no_grad()
def speculative_generate(
    target, draft, input_ids, max_new_tokens: int, num_draft: int = 4
):
    """Generate greedily with `target`, using `draft` to guess ahead.

    Args:
        target: The big LabForCausalLM. It decides every token of the output.
        draft: A small LabForCausalLM that proposes tokens.
        input_ids (torch.Tensor): Prompt token ids of shape (1, T0).
        max_new_tokens (int): How many tokens to append.
        num_draft (int): Guesses per round. More guesses can save more target
            forwards, but the later ones are rejected more often, because all
            the earlier ones must be right first.

    Returns:
        tuple:
            ids (torch.Tensor): Shape (1, T0 + max_new_tokens), prompt
                included.
            stats (dict):
                target_forwards: forward passes of the big model.
                acceptance_rate: fraction of the guesses that were kept.
                tokens_per_target_forward: new tokens per target forward.
                    Normal generation gives 1; here the maximum is
                    num_draft + 1.

    Raises:
        AssertionError: If the batch size is not 1.
        ValueError: If a forward is longer than a model's context window
            (raised by the model). The guesses need room too, so keep
            T0 + max_new_tokens + num_draft within max_position_embeddings.
    """
    assert input_ids.size(0) == 1, "study version: batch size 1 only"
    # Dropout off. It would make both models random, and the guarantee of
    # matching greedy decoding would be lost.
    target.eval()
    draft.eval()

    ids = input_ids  # the accepted text: prompt + confirmed tokens
    target_calls = accepted = proposed = 0  # counters for the stats

    # One iteration = one round: propose, verify, accept.
    while ids.size(1) - input_ids.size(1) < max_new_tokens:
        # 1) PROPOSE. The draft generates num_draft tokens greedily, one by
        # one. This is affordable because the draft is small. It is greedy to
        # imitate what the target does, which maximizes the matches.
        draft_ids = ids
        for _ in range(num_draft):
            # logits[:, -1] = scores for the token after the last one.
            nxt = draft(draft_ids).logits[:, -1].argmax(-1, keepdim=True)
            draft_ids = torch.cat([draft_ids, nxt], dim=1)
        # Only the new guesses, without the text we already had.
        proposal = draft_ids[:, ids.size(1) :]  # (1, num_draft)

        # 2) VERIFY. One target forward over text + guesses. It returns a
        # prediction at EVERY position: (1, T + num_draft, V).
        logits = target(draft_ids).logits
        target_calls += 1

        # The logits at position i predict token i+1. So the prediction for the
        # first guess is at the last position of the old text, ids.size(1) - 1.
        # From there on we get num_draft + 1 choices: one to compare with each
        # guess, and an extra one for the token after the last guess.
        # The causal mask is what makes this valid: each prediction only sees
        # the tokens before it, so a wrong guess does not affect the choices
        # made before it.
        choice = logits[:, ids.size(1) - 1 :, :].argmax(-1)  # (1, num_draft + 1)

        # 3) ACCEPT the longest prefix where draft and target agree. It must be
        # a prefix: choice[i] is only valid if every guess before i was right.
        n_ok = 0
        while n_ok < num_draft and proposal[0, n_ok] == choice[0, n_ok]:
            n_ok += 1

        # Append the accepted guesses plus the target's own token at the first
        # disagreement, or the extra one if all matched. That token is correct
        # for sure, so every round adds at least 1 token and the loop ends.
        ids = torch.cat([ids, proposal[:, :n_ok], choice[:, n_ok : n_ok + 1]], dim=1)
        accepted += n_ok
        proposed += num_draft

    # A round adds several tokens at once, so it can go past the limit: cut.
    ids = ids[:, : input_ids.size(1) + max_new_tokens]

    # max(..., 1) avoids a division by zero when max_new_tokens = 0.
    stats = {
        "target_forwards": target_calls,
        "acceptance_rate": accepted / max(proposed, 1),
        "tokens_per_target_forward": (ids.size(1) - input_ids.size(1))
        / max(target_calls, 1),
    }
    return ids, stats
