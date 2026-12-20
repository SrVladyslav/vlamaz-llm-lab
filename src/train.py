"""
Trains a model from a YAML file.

    python -m src.train --config configs/presets/llama.yaml
    python -m src.train --config configs/presets/llama.yaml --set train.seed=2 train.run_name=llama_s2

Write runs/<run_name>/
    model/config.json + model/model.safetensors (Best checkpoint, HF format: save_pretrained)
    log.jsonl                                   (One line per eval)
    summary.json                                (times, throughput, memory, complete config)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from src.config import load_config
from src.data import TokenData
from src.evaluate import autocast_ctx, evaluate_loss
from src.model import LabForCausalLM
from src.utils import hardware_info, pick_device, pick_dtype, set_seed


def lr_at(it: int, tc) -> float:
    """
    Learning rate at optimizer step `it`: linear warmup, then cosine decay
    down to `min_lr`.

    Why not a constant learning rate?
        - At the start the weights are random and Adam's running estimates of
          the gradient moments (see `configure_optimizer` in
          src/model/modeling.py) are still based on very few samples. A big
          step taken with those noisy estimates can throw the model into a bad
          region it never recovers from. So we START SMALL and ramp up (warmup).
        - At the end, a large lr keeps bouncing around the bottom of the loss
          valley. A small lr lets the weights settle, which usually gives a
          lower final loss. So we DECAY towards a small value.

    Where it comes from:
        - Linear warmup: Goyal et al., 2017, "Accurate, Large Minibatch SGD"
          (arXiv:1706.02677).
        - Cosine decay: Loshchilov & Hutter, 2016, "SGDR: Stochastic Gradient
          Descent with Warm Restarts" (arXiv:1608.03983). We use only one
          half-cosine, i.e. no restarts.
        - Warmup + cosine to a floor of ~10% of the peak lr is the common
          recipe of GPT-3, Chinchilla and Llama, and the shape of the
          `get_lr` function in Karpathy's nanoGPT, which this one follows.

    The math, with  lr = peak lr,  W = warmup_iters,  M = max_iters:

        Phase 1, warmup (it < W):

            lr(it) = lr * (it + 1) / W

            A straight line from lr/W up to lr. The "+ 1" means step 0 already
            uses a small NON-zero lr (otherwise the first update would do
            nothing) and the last warmup step, it = W - 1, reaches exactly lr.

        Phase 2, cosine decay (it >= W):

            progress = (it - W) / (M - W)                       in [0, 1]
            lr(it)   = min_lr + 0.5 * (1 + cos(pi * progress)) * (lr - min_lr)

            Reading the formula from the inside out:
              - cos(pi * progress) goes from cos(0) = 1 to cos(pi) = -1.
              - So (1 + cos(...)) goes from 2 down to 0, and multiplying by 0.5
                gives a "coefficient" that goes from 1 down to 0.
              - That coefficient scales the gap (lr - min_lr): at the start of
                the phase we get min_lr + (lr - min_lr) = lr, at the end we
                get min_lr + 0 = min_lr.
              - The slope of the cosine is zero at both ends, so the lr leaves
                the peak gently, drops fastest in the middle, and lands softly
                on min_lr (a straight line would have a sharp corner at each
                end).

        Example with lr = 3e-4, min_lr = 3e-5:
            progress = 0.0 -> coefficient 1.0 -> lr = 3.00e-4
            progress = 0.5 -> coefficient 0.5 -> lr = 3e-5 + 0.5 * 2.7e-4 = 1.65e-4
            progress = 1.0 -> coefficient 0.0 -> lr = 3.00e-5

    Args:
        it (int): Current optimizer step, starting at 0.
        tc: The `train` section of the config (needs lr, min_lr, warmup_iters
            and max_iters).

    Returns:
        float: The learning rate to use for this step.
    """
    # Phase 1: linear warmup (see the formula above).
    if it < tc.warmup_iters:
        return tc.lr * (it + 1) / tc.warmup_iters
    # Fraction of the decay phase already done. `max(1, ...)` avoids dividing
    # by zero if warmup_iters == max_iters, and `min(1.0, ...)` is a safety
    # clamp so that asking for a step past max_iters keeps returning min_lr
    # instead of letting the cosine climb back up.
    progress = min(1.0, (it - tc.warmup_iters) / max(1, tc.max_iters - tc.warmup_iters))
    # Phase 2: half cosine from lr down to min_lr (see the formula above).
    return tc.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (tc.lr - tc.min_lr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument(
        "--set",
        nargs="*",
        default=[],
        help="overrides, p. ej. model.num_hidden_layers=6",
    )
    args = ap.parse_args()

    # ---- setup: config, seed, device, precision ----
    # Every run is described by one YAML file. `--set a.b=c` overrides single
    # values, so you can run experiments (seeds, sizes...) without new files.
    cfg = load_config(args.config, args.set)
    tc, mc = cfg.train, cfg.model
    # Fixes the random number generators (weight init, dropout...) so that the
    # same config gives the same result.
    set_seed(tc.seed)
    device = pick_device(tc.device)
    dtype = pick_dtype(tc.dtype, device)
    # Mixed precision (Micikevicius et al., 2017, arXiv:1710.03740): inside
    # `ctx` the matmuls run in bf16/fp16 (fast, half the memory for the
    # activations), while the weights and the optimizer state stay in fp32 so
    # the small updates are not lost to rounding.
    ctx = autocast_ctx(device, dtype)
    if device == "cuda":
        # TF32 (NVIDIA Ampere and newer): fp32 matmuls are computed with a
        # 10-bit mantissa instead of 23 bits. Much faster, with a precision
        # that is enough for training. The cudnn flag does the same for
        # convolutions (not used by a transformer, harmless).
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Start counting the peak memory from zero, so that `peak_mem_gb` in
        # the summary only measures this run.
        torch.cuda.reset_peak_memory_stats()

    # ---- data ----
    data = TokenData(tc.data_dir, tc.dataset)
    # vocab_size = 0 in the config means "take it from the dataset": the
    # tokenizer used to prepare the data decides how many tokens exist.
    if mc.vocab_size == 0:
        mc.vocab_size = data.meta["vocab_size"]
    # T is the context length: how many tokens the model sees per sequence.
    T = mc.max_position_embeddings
    # The validation batches are built ONCE with a fixed seed. Every eval then
    # uses exactly the same tokens, so differences between evals (and between
    # runs) come from the model and not from a lucky/unlucky validation sample.
    val_batches = data.fixed_val_batches(
        tc.eval_batches, tc.batch_size, T, tc.eval_seed
    )

    # ---- model and optimizer ----
    model = LabForCausalLM(mc).to(device)
    # Two counts: with and without the embedding table. Scaling-law papers
    # (Kaplan et al., 2020, arXiv:2001.08361) use the NON-embedding count,
    # because the embedding lookup does no matmul work and it can dominate the
    # parameters of a small model with a big vocabulary.
    n_params, n_ne = (
        model.num_parameters(),
        model.num_parameters(exclude_embeddings=True),
    )
    print(
        f"params: {n_params / 1e6:.2f}M total, {n_ne / 1e6:.2f}M without embeddings | device={device} dtype={dtype}"
    )
    # AdamW with weight decay only on the matrices (see `configure_optimizer`
    # in src/model/modeling.py for the why).
    opt = model.configure_optimizer(
        tc.weight_decay, tc.lr, (tc.beta1, tc.beta2), device
    )
    # torch.compile traces the model into an optimized graph (fused kernels,
    # less memory traffic). `train_model` shares the SAME weights as `model`:
    # we train through the compiled one, but evaluate and save with the plain
    # one. The compilation happens on the first call, which is why step 0 is
    # slow and is excluded from the timing below.
    train_model = torch.compile(model) if tc.compile else model

    # ---- logging ----
    run_dir = Path(tc.out_dir) / tc.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "log.jsonl", "w")  # noqa: SIM115  (closed after the loop)
    wandb = None
    if tc.wandb_project:  # optional: pip install wandb
        import wandb

        wandb.init(project=tc.wandb_project, name=tc.run_name, config=cfg.to_dict())
    # Tokens consumed by ONE optimizer step: the sequences of every
    # micro-batch (batch_size), times the number of micro-batches accumulated
    # (grad_accum), times the tokens of each sequence (T).
    tokens_per_step = tc.batch_size * tc.grad_accum * T
    # A private random generator just for picking training batches (seeded, so
    # the batch order is reproducible), independent from the global RNG that
    # other things (e.g. dropout) consume.
    g = torch.Generator().manual_seed(tc.seed)

    # `best` is the lowest validation loss so far; `train_time` only adds up
    # the time of training steps (never evaluation or logging).
    best, train_time, t_start = float("inf"), 0.0, time.time()
    # One extra iteration (max_iters + 1 in total): the last one only evaluates
    # (and breaks before training), so the final model is also measured.
    for it in range(tc.max_iters + 1):
        # ---- evaluation (does not count in train_time) ----
        if it % tc.eval_interval == 0 or it == tc.max_iters:
            m = evaluate_loss(
                model, val_batches, device, ctx, data.meta["bytes_per_token"]
            )
            rec = {
                "iter": it,
                "tokens": it * tokens_per_step,
                "train_time_s": round(train_time, 2),
                # val_loss: cross-entropy in nats per token.
                # val_ppl:  perplexity = exp(loss).
                # val_bpb:  bits per byte = loss / ln(2) / bytes_per_token.
                #           Dividing by ln(2) turns nats into bits, and by the
                #           average bytes per token turns "per token" into "per
                #           byte". Unlike val_loss it does not depend on the
                #           tokenizer, so models with different vocabularies
                #           can be compared fairly.
                **m,
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if wandb:
                wandb.log(rec, step=it)
            print(
                f"iter {it:5d} | val_loss {m['val_loss']:.4f} | val_bpb {m['val_bpb']:.4f}"
            )
            # Keep only the best checkpoint (lowest validation loss), not the
            # last one: late in training the model can start to overfit.
            if m["val_loss"] < best:
                best = m["val_loss"]
                model.save_pretrained(run_dir / "model")
        if it == tc.max_iters:
            break

        # ---- one optimizer step ----
        t0 = time.time()
        # Apply the learning rate schedule: AdamW reads the lr from each
        # parameter group, so we overwrite it before every step.
        for group in opt.param_groups:
            group["lr"] = lr_at(it, tc)
        for _ in range(tc.grad_accum):
            # Gradient accumulation: effective batch = batch_size × grad_accum without more VRAM.
            # We run several small micro-batches and only call opt.step() once
            # at the end; .backward() ADDS each gradient to the previous one.
            ids = data.get_batch("train", tc.batch_size, T, generator=g).to(
                device, non_blocking=True
            )
            with ctx:
                # Next-token prediction: the labels are the inputs themselves;
                # the model shifts them by one position internally and
                # computes the cross-entropy loss.
                loss = train_model(ids, labels=ids).loss
            # Dividing by grad_accum makes the SUM of the accumulated gradients
            # equal the gradient of the MEAN loss over the whole effective
            # batch, as if it had been processed in a single pass.
            (loss / tc.grad_accum).backward()
        if tc.grad_clip > 0:
            # Clips the global gradient norm: if ||g|| > grad_clip, ALL the
            # gradients are multiplied by grad_clip / ||g|| (the direction is
            # kept, only the length shrinks). Pascanu et al., 2013,
            # arXiv:1211.5063.
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), tc.grad_clip
            )  # avoids spikes: one odd batch cannot throw the weights far away
        opt.step()
        # set_to_none=True frees the gradient tensors instead of filling them
        # with zeros: less memory and one less memory write.
        opt.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.synchronize()  # CUDA is asynchronous: without this the measured time lies
        dt = time.time() - t0
        if it > 0:  # the first step includes compilation and warm-up
            train_time += dt
        # Print the training loss 5 times per eval interval. Note that `loss`
        # is the one of the LAST micro-batch only (before the division by
        # grad_accum), so it is a noisy estimate, not the average of the step.
        if it % max(1, tc.eval_interval // 5) == 0:
            print(
                f"iter {it:5d} | loss {loss.item():.4f} | {tokens_per_step / dt:,.0f} tok/s | lr {lr_at(it, tc):.2e}"
            )

    log.close()

    # ---- final summary ----
    timed_steps = max(tc.max_iters - 1, 0)  # step 0 is not timed
    # Throughput: tokens processed in the timed steps / time spent on them.
    tok_s = timed_steps * tokens_per_step / train_time if train_time > 0 else 0.0
    summary = {
        "run_name": tc.run_name,
        "params": n_params,
        "params_non_embedding": n_ne,
        # With a Mixture of Experts only some experts run per token, so the
        # parameters "used" by a token are fewer than the total.
        "params_active": model.num_active_parameters(),
        # Memory the attention cache needs per generated token at inference.
        "kv_cache_bytes_per_token": model.kv_cache_bytes_per_token(),
        "train_tokens": tc.max_iters * tokens_per_step,
        # Total training compute: FLOPs per token (see `flops_per_token` in
        # src/model/modeling.py, formula of PaLM, arXiv:2204.02311) times the
        # number of tokens trained on.
        "train_flops": model.flops_per_token() * tc.max_iters * tokens_per_step,
        "train_time_s": round(train_time, 2),
        "wall_time_s": round(time.time() - t_start, 2),
        "train_tokens_per_s": round(tok_s, 1),
        # MFU (Model FLOPs Utilization, PaLM paper): fraction of the theoretical peak of your GPU that you are using
        #   MFU = (FLOPs per token × tokens per second) / peak FLOP/s
        # tc.gpu_peak_tflops is in TFLOP/s, hence the 1e12. A well tuned
        # training run usually reaches 30-50%; a low value means the GPU is
        # waiting (data loading, small batches, memory-bound operations).
        "mfu": (
            model.flops_per_token() * tok_s / (tc.gpu_peak_tflops * 1e12)
            if tc.gpu_peak_tflops
            else None
        ),
        "best_val_loss": best,
        "peak_mem_gb": (
            round(torch.cuda.max_memory_allocated() / 1e9, 3)
            if device == "cuda"
            else None
        ),
        "hardware": hardware_info(device),
        "config": cfg.to_dict(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"END: best val_loss {best:.4f}, {tok_s:,.0f} tok/s -> {run_dir}")


if __name__ == "__main__":
    main()
