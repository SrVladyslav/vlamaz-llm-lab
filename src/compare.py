"""Gathers benchmarks/results/*.json into a markdown table (mean ± deviation per group).

    python scripts/compare.py
    python scripts/compare.py --dataset tinystories

The runs of the same `group` (same config with seeds 1, 2, 3) are averaged.
A difference smaller than the deviation between seeds is not a result.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def fmt(values, digits=4):
    """
    Format a list of measurements of the same quantity as "mean ± deviation".

    Why report a deviation? Training is random (weight init, batch order), so
    two runs of the SAME config give slightly different numbers. The spread
    between seeds is the noise level of the experiment: if two architectures
    differ by less than that spread, you cannot tell which one is better.
    That is the point of the last sentence of the module docstring.

    The math:
        mean  = (x_1 + ... + x_n) / n
        stdev = sqrt( sum((x_i - mean)^2) / (n - 1) )

    `statistics.stdev` is the SAMPLE standard deviation: it divides by n - 1
    (Bessel's correction) instead of n. With only a handful of seeds, dividing
    by n would underestimate the real spread. It needs n >= 2, which is why a
    single value is printed alone, without "±".

    Args:
        values (list[float]): One measurement per run of the group.
        digits (int): Decimals to print (4 for losses, 0 for tokens/s).

    Returns:
        str: "mean ± stdev", or just the value if there is only one run.
    """
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return (
        f"{statistics.mean(values):.{digits}f} ± {statistics.stdev(values):.{digits}f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="benchmarks/results")
    ap.add_argument("--dataset", default=None)
    args = ap.parse_args()

    # ---- load and group the results ----
    # group name -> list of result dicts (one per seed). Results are only
    # comparable when they come from the same dataset, hence the filter.
    groups = defaultdict(list)
    for p in sorted(Path(args.results_dir).glob("*.json")):
        r = json.loads(p.read_text())
        if args.dataset and r.get("dataset") != args.dataset:
            continue
        groups[r["group"]].append(r)
    if not groups:
        print("Aún no hay resultados. Ejecuta scripts/bench.py primero.")
        return

    # ---- order: best model first ----
    # Tuples are sorted by their first element, the mean validation loss (lower
    # is better). `name` and `rs` only come along; if two means were equal,
    # Python would compare the names next, which is harmless.
    rows = sorted(
        (statistics.mean(r["val_loss"] for r in rs), name, rs)
        for name, rs in groups.items()
    )
    # ---- print the markdown table ----
    header = [
        "group",
        "runs",
        "params (sin emb.)",  # non-embedding parameters, see train.py
        "KV cache B/token",  # bytes of KV cache per token, lower = cheaper inference
        "val_loss",  # nats per token (depends on the tokenizer)
        "val_bpb",  # bits per byte (comparable between tokenizers)
        "train tok/s",  # training throughput
        "gen tok/s (cache / sin)",  # generation speed with / without KV cache
    ]
    print("| " + " | ".join(header) + " |")
    # Markdown separator row: one " --- |" per column.
    print("|" + " --- |" * len(header))
    for _, name, rs in rows:
        # Training throughput comes from the `train` summary stored by train.py.
        # Old results may lack it, so those runs are skipped instead of failing.
        tps = [
            r["train"]["train_tokens_per_s"]
            for r in rs
            if r.get("train", {}).get("train_tokens_per_s")
        ]
        cells = [
            name,
            str(len(rs)),
            # The architecture is the same for all the seeds of a group, so the
            # parameter count and the KV cache size are taken from the first
            # run (no mean needed). Parameters are shown in millions.
            f"{rs[0]['params_non_embedding'] / 1e6:.2f}M",
            str(rs[0]["kv_cache_bytes_per_token"]),
            # Quality and speed do change with the seed: mean ± deviation.
            fmt([r["val_loss"] for r in rs]),
            fmt([r["val_bpb"] for r in rs]),
            fmt(tps, 0) if tps else "-",
            f"{fmt([r['gen_tokens_per_s'] for r in rs], 0)} / {fmt([r['gen_tokens_per_s_no_cache'] for r in rs], 0)}",
        ]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
