"""Evaluates a trained run and writes a JSON into benchmarks/results/.

    python -m src.bench --run runs/llama --group llama

The JSON is self-contained (config, hardware, commit): any number in the README can be
traced back to the run that produced it. They are never edited by hand: run the bench again.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import torch

from src.config import Config
from src.data import TokenData, load_tokenizer
from src.evaluate import autocast_ctx, evaluate_loss
from src.model import LabForCausalLM
from src.utils import git_commit, hardware_info, pick_device, pick_dtype, set_seed


@torch.no_grad()
def tokens_per_second(model, device, ctx, n_tokens: int, use_cache: bool) -> float:
    """
    Generation speed: how many new tokens per second the model produces.

    Why is `use_cache` measured both ways? Generating is autoregressive: to
    produce token n+1 the attention needs the keys and values of tokens 1..n.
        - use_cache=False: they are recomputed from scratch at every step, so
          the work per step grows with the length of the text and the total
          cost grows roughly with n^2.
        - use_cache=True (KV cache): the keys and values of the previous tokens
          are stored and only the NEW token is processed at each step. It is
          much faster, at the price of the memory that
          `kv_cache_bytes_per_token` reports.
    Comparing both numbers shows what the cache (and, for example, GQA or MLA,
    which shrink it) is really worth.

    Greedy decoding (`do_sample=False`) is used so that both runs generate the
    exact same tokens: the only difference between them is the speed.

    Args:
        model: The model, already in eval mode.
        device (str): "cuda", "cpu"...
        ctx: Autocast context (mixed precision), as in training.
        n_tokens (int): How many tokens to generate.
        use_cache (bool): Reuse the keys/values of the previous tokens or not.

    Returns:
        float: Generated tokens per second.
    """
    # A prompt of one single token (id 0): we only want to time the
    # generation, so the prompt is kept as small as possible.
    prompt = torch.zeros((1, 1), dtype=torch.long, device=device)
    # CUDA runs asynchronously: the CPU only queues the work. We synchronize
    # before starting the clock (so pending work is not counted) and after the
    # generation (so we wait until the GPU has really finished).
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with ctx:
        model.generate(prompt, n_tokens, do_sample=False, use_cache=use_cache)
    if device == "cuda":
        torch.cuda.synchronize()
    return n_tokens / (time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run", required=True, help="carpeta del run (contiene model/ y summary.json)"
    )
    ap.add_argument(
        "--group",
        default=None,
        help="grupo del experimento (las semillas se promedian)",
    )
    ap.add_argument("--eval-batches", type=int, default=None)
    ap.add_argument("--gen-tokens", type=int, default=100)
    ap.add_argument("--out-dir", default="benchmarks/results")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    # ---- load the trained run ----
    run = Path(args.run)
    device = pick_device(args.device)
    # train.py saved the BEST checkpoint (lowest validation loss) in run/model.
    # .eval() switches off training-only behaviour (e.g. dropout).
    model = LabForCausalLM.from_pretrained(run / "model", device=device).eval()
    summary = json.loads((run / "summary.json").read_text())
    # The config is rebuilt from what train.py stored, so the bench uses the
    # same dataset, batch size and eval seed as the training run. It is
    # removed from `summary` because it is written again at the end of the
    # result; the same goes for the hardware, which is measured again below
    # because the bench may run on a different machine than the training.
    cfg = Config.from_dict(summary.pop("config"))
    summary.pop("hardware", None)
    tc, mc = cfg.train, model.config
    # Same numeric precision as in training.
    ctx = autocast_ctx(device, pick_dtype(tc.dtype, device))
    # A fixed seed: the text sample generated below is reproducible.
    set_seed(0)
    if device == "cuda":
        # So that `peak_mem_gb` measures only this benchmark.
        torch.cuda.reset_peak_memory_stats()

    # ---- quality: validation loss ----
    data = TokenData(tc.data_dir, tc.dataset)
    n_eval = args.eval_batches or tc.eval_batches
    # Same fixed validation tokens (same eval_seed) as during training, so the
    # numbers are directly comparable with the ones in log.jsonl.
    batches = data.fixed_val_batches(
        n_eval, tc.batch_size, mc.max_position_embeddings, tc.eval_seed
    )
    # Returns val_loss (nats/token), val_ppl and val_bpb (bits per byte), see
    # evaluate.py and the eval block of train.py for the formulas.
    quality = evaluate_loss(model, batches, device, ctx, data.meta["bytes_per_token"])

    # ---- a text sample, to read with your own eyes ----
    # The prompt (1 token) plus the generated tokens must fit in the context
    # window of the model (max_position_embeddings), hence the "- 1".
    n_gen = min(args.gen_tokens, mc.max_position_embeddings - 1)
    with ctx:
        # Unlike the speed test, here we SAMPLE (random choice of the next
        # token) so the text is varied instead of repetitive:
        #   temperature=0.8: the logits are divided by 0.8 before the softmax,
        #       which sharpens the distribution (less random than 1.0).
        #   top_k=50: only the 50 most likely tokens can be chosen, so very
        #       unlikely (nonsense) tokens are never picked (Fan et al., 2018,
        #       arXiv:1805.04833).
        sample = model.generate(
            torch.zeros((1, 1), dtype=torch.long, device=device),
            n_gen,
            temperature=0.8,
            top_k=50,
        )[
            0, 1:
        ].tolist()  # [0] = the only sequence of the batch; [1:] drops the prompt token

    # ---- build the result ----
    now = datetime.now(UTC)
    result = {
        "run_name": tc.run_name,
        # Runs of the same experiment that only differ in the seed share a
        # group, so their results can be averaged.
        "group": args.group or tc.run_name,
        "timestamp": now.isoformat(timespec="seconds"),
        # The exact version of the code, to be able to reproduce the number.
        "git_commit": git_commit(),
        "dataset": tc.dataset,
        # The architecture choices that distinguish one model from another
        # (attention type, positions, normalization, MLP...), to compare them.
        "arch": {
            k: getattr(mc, k)
            for k in (
                "attn_type",
                "num_key_value_heads",
                "position_embedding_type",
                "norm_type",
                "norm_position",
                "mlp_type",
                "num_loops",
            )
        },
        "params": model.num_parameters(),
        "params_non_embedding": model.num_parameters(exclude_embeddings=True),
        # With a Mixture of Experts only some experts run per token.
        "params_active": model.num_active_parameters(),
        "kv_cache_bytes_per_token": model.kv_cache_bytes_per_token(),
        "eval_batches": n_eval,
        **quality,
        # Speed with and without the KV cache (see `tokens_per_second`).
        "gen_tokens_per_s": round(
            tokens_per_second(model, device, ctx, n_gen, use_cache=True), 1
        ),
        "gen_tokens_per_s_no_cache": round(
            tokens_per_second(model, device, ctx, n_gen, use_cache=False), 1
        ),
        "peak_mem_gb": (
            round(torch.cuda.max_memory_allocated() / 1e9, 3)
            if device == "cuda"
            else None
        ),
        # What is left of the training summary (times, throughput, MFU...).
        "train": summary,
        "hardware": hardware_info(device),
        # Token ids -> text, with the tokenizer used to prepare the dataset.
        "sample": load_tokenizer(data.meta).decode(sample),
        "config": cfg.to_dict(),
    }
    # ---- write it ----
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # The timestamp in the file name means that running the bench again never
    # overwrites an old result: you keep the whole history.
    path = out / f"{tc.run_name}_{now.strftime('%Y%m%dT%H%M%S')}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    # Short summary on the screen; the full result is in the JSON file.
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "run_name",
                    "val_loss",
                    "val_bpb",
                    "gen_tokens_per_s",
                    "gen_tokens_per_s_no_cache",
                )
            },
            indent=2,
        )
    )
    print(f"-> {path}")


if __name__ == "__main__":
    main()
