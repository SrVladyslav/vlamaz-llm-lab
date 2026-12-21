"""Step 11: compare your LabForCausalLM with a REAL Llama from Hugging Face (SmolLM2-135M, ~270 MB).

    pip install -e ".[dev]"                           # includes transformers
    python scripts/hf_parity.py                       # SmolLM2-135M by default
    python scripts/hf_parity.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0

Trains nothing: downloads weights, loads them into your model WITHOUT renaming keys and compares
logits and generated text (greedy, your KV cache against the one in transformers).
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.hugging_face_load_test import from_hf_llama


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    # ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--prompt", default="The capital of Spain is")
    ap.add_argument(
        "--max-positions", type=int, default=2048, help="trims the RoPE buffers"
    )
    ap.add_argument("--new-tokens", type=int, default=20)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    ours = from_hf_llama(hf, max_position_embeddings=args.max_positions)
    n_hf = sum(
        p.numel() for p in hf.parameters()
    )  # HF doesn't count tied weights twice either
    print(
        f"params HF: {n_hf / 1e6:.1f}M | yours:{ours.num_parameters() / 1e6:.1f}M | "
        f"KV cache: {ours.kv_cache_bytes_per_token()} B/token (bf16)"
    )

    ids = tok(args.prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        diff = (ours(ids).logits - hf(ids).logits).abs().max().item()
    print(f"max logit difference: {diff:.2e}  (target: < 1e-3)")

    a = hf.generate(
        ids,
        max_new_tokens=args.new_tokens,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
    b = ours.generate(ids, args.new_tokens, do_sample=False)
    print("HF   :", tok.decode(a[0]))
    print("Our:", tok.decode(b[0]))
    print("Identical:", torch.equal(a, b))


if __name__ == "__main__":
    main()
