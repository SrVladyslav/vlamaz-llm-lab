"""Th evaluation is shared between train.py and bench.py"""

from __future__ import annotations

import contextlib
import math

import torch


def autocast_ctx(device: str, dtype: torch.dtype):
    # Mixt precision: matmuls in bf16 (fast, less memory). Weights and optimizer in fp32-

    if device == "cuda" and dtype in (torch.bfloat16, torch.float16):
        return torch.autocast(device_type="cuda", dtype=dtype)

    return contextlib.nullcontext()


@torch.no_grad()
def evaluate_loss(model, batches, device: str, ctx, bytes_per_token: float) -> dict:
    model.eval()  # Without dropout from the MoE
    total = 0.0
    for ids in batches:
        ids = ids.to(device)
        with ctx:
            total += model(ids, labels=ids).loss.item()

    model.train()
    loss = total / len(batches)
    return {
        "val_loss": loss,  # nats per token
        "val_ppl": math.exp(loss),  # Perplexity,
        "val_bpb": loss
        / math.log(2)
        / bytes_per_token,  # bits per byte: comparable among tokenizers
    }
