"""Gathers benchmarks/results/*.json into a table (mean ± deviation per group).

    python -m src.compare
    python -m src.compare --dataset tinystories
    python -m src.compare --markdown          # plain markdown, to paste into papers/

By default the table is colored with `rich` (best value of each column in green).
When the output is not a terminal (a pipe, a file, CI) the colors are dropped.

The runs of the same `group` (same config with seeds 1, 2, 3) are averaged.
A difference smaller than the deviation between seeds is not a result.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text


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


def load_groups(results_dir, dataset=None):
    """
    Read every result JSON and group the runs (seeds) of the same experiment.

    Results are only comparable when they come from the same dataset, hence
    the optional filter.

    Returns:
        dict[str, list[dict]]: group name -> one result dict per seed.
    """
    groups = defaultdict(list)
    for p in sorted(Path(results_dir).glob("*.json")):
        r = json.loads(p.read_text())
        if dataset and r.get("dataset") != dataset:
            continue
        groups[r["group"]].append(r)
    return groups


def build_rows(groups):
    """
    Turn each group into a flat row of lists of measurements, best model first.

    The architecture is the same for all the seeds of a group, so the parameter
    count and the KV cache size are taken from the first run (no mean needed).
    Quality and speed do change with the seed, so they stay as lists and are
    printed later as "mean ± deviation".

    Sorting is by mean validation loss (lower is better).
    """
    rows = []
    for name, rs in groups.items():
        rows.append(
            {
                "group": name,
                "runs": len(rs),
                "params": rs[0]["params_non_embedding"],
                "kv": rs[0]["kv_cache_bytes_per_token"],
                "val_loss": [r["val_loss"] for r in rs],
                "val_bpb": [r["val_bpb"] for r in rs],
                # Old results may lack the `train` summary: skip those runs
                # instead of failing.
                "train_tps": [
                    r["train"]["train_tokens_per_s"]
                    for r in rs
                    if r.get("train", {}).get("train_tokens_per_s")
                ],
                "gen_tps": [r["gen_tokens_per_s"] for r in rs],
                "gen_tps_nc": [r["gen_tokens_per_s_no_cache"] for r in rs],
            }
        )
    rows.sort(key=lambda row: (statistics.mean(row["val_loss"]), row["group"]))
    return rows


def render_markdown(rows):
    """Plain markdown table (the original output), as a string."""
    header = [
        "group",
        "runs",
        "params (w/out emb.)",  # non-embedding parameters, see train.py
        "KV cache B/token",  # bytes of KV cache per token, lower = cheaper inference
        "val_loss",  # nats per token (depends on the tokenizer)
        "val_bpb",  # bits per byte (comparable between tokenizers)
        "train tok/s",  # training throughput
        "gen tok/s (cache / no cache)",  # generation speed with / without KV cache
    ]
    lines = [
        "| " + " | ".join(header) + " |",
        # Markdown separator row: one " --- |" per column.
        "|" + " --- |" * len(header),
    ]
    for row in rows:
        cells = [
            row["group"],
            str(row["runs"]),
            f"{row['params'] / 1e6:.2f}M",
            str(row["kv"]),
            fmt(row["val_loss"]),
            fmt(row["val_bpb"]),
            fmt(row["train_tps"], 0) if row["train_tps"] else "-",
            f"{fmt(row['gen_tps'], 0)} / {fmt(row['gen_tps_nc'], 0)}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _mean(values):
    return statistics.mean(values) if values else None


def _stdev(values):
    return statistics.stdev(values) if len(values) > 1 else None


def _best_index(values, lower_is_better):
    """Index of the best value in a column, or None if it is not meaningful."""
    present = [(v, i) for i, v in enumerate(values) if v is not None]
    if len(present) < 2:
        return None
    pick = min if lower_is_better else max
    return pick(present)[1]


def _cell(values, digits, best):
    """Rich cell "mean ± deviation": mean in the main color, deviation dimmed."""
    if not values:
        return Text("-", style="dim")
    text = Text(
        f"{statistics.mean(values):.{digits}f}", style="bold green" if best else ""
    )
    sd = _stdev(values)
    if sd is not None:
        text.append(f" ± {sd:.{digits}f}", style="dim")
    return text


def render_rich(rows, console, title):
    """
    Print the results as a colored table.

    The best value of each column is bold green (lowest for loss, bits per
    byte, parameters and KV cache; highest for throughput). If the two best
    models differ by less than the deviation between seeds, a yellow note says
    so: that difference is noise, not a result.
    """
    table = Table(
        title=title,
        caption="mean ± sample stdev over seeds · [bold green]green[/] = best in column",
        box=box.ROUNDED,
        header_style="bold cyan",
        title_style="bold",
        caption_style="dim",
    )
    table.add_column("#", justify="right", style="dim")
    table.add_column("group", style="bold cyan")
    table.add_column("runs", justify="right", no_wrap=True)
    table.add_column("params\n(w/out emb.)", justify="right")
    table.add_column("KV cache\nB/token", justify="right")
    table.add_column("val_loss\n(nats/token)", justify="right")
    table.add_column("val_bpb\n(bits/byte)", justify="right")
    table.add_column("train\ntok/s", justify="right")
    table.add_column("gen tok/s\nwith cache", justify="right")
    table.add_column("gen tok/s\nno cache", justify="right")
    table.add_column("cache\nspeedup", justify="right")

    means = {
        key: [_mean(r[key]) for r in rows]
        for key in ("val_loss", "val_bpb", "train_tps", "gen_tps", "gen_tps_nc")
    }
    speedups = [
        g / n if g is not None and n else None
        for g, n in zip(means["gen_tps"], means["gen_tps_nc"])
    ]
    best = {
        "params": _best_index([r["params"] for r in rows], True),
        "kv": _best_index([r["kv"] for r in rows], True),
        "val_loss": _best_index(means["val_loss"], True),
        "val_bpb": _best_index(means["val_bpb"], True),
        "train_tps": _best_index(means["train_tps"], False),
        "gen_tps": _best_index(means["gen_tps"], False),
        "gen_tps_nc": _best_index(means["gen_tps_nc"], False),
        "speedup": _best_index(speedups, False),
    }

    def plain(value, i, key):
        return Text(value, style="bold green" if best[key] == i else "")

    for i, row in enumerate(rows):
        table.add_row(
            str(i + 1),
            row["group"],
            str(row["runs"]),
            plain(f"{row['params'] / 1e6:.2f}M", i, "params"),
            plain(str(row["kv"]), i, "kv"),
            _cell(row["val_loss"], 4, best["val_loss"] == i),
            _cell(row["val_bpb"], 4, best["val_bpb"] == i),
            _cell(row["train_tps"], 0, best["train_tps"] == i),
            _cell(row["gen_tps"], 0, best["gen_tps"] == i),
            _cell(row["gen_tps_nc"], 0, best["gen_tps_nc"] == i),
            plain(f"{speedups[i]:.1f}×" if speedups[i] else "-", i, "speedup"),
        )
    console.print(table)

    # Noise check between the two best models (needs a deviation for both).
    if len(rows) >= 2:
        first, second = rows[0], rows[1]
        sds = [_stdev(first["val_loss"]), _stdev(second["val_loss"])]
        if None not in sds:
            gap = means["val_loss"][1] - means["val_loss"][0]
            if gap < max(sds):
                console.print(
                    f"[yellow]Note: {first['group']} vs {second['group']}: val_loss gap "
                    f"{gap:.4f} is smaller than the seed deviation {max(sds):.4f}, "
                    f"so it is within noise.[/]"
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="benchmarks/results")
    ap.add_argument("--dataset", default=None)
    ap.add_argument(
        "--markdown", action="store_true", help="plain markdown table, no colors"
    )
    args = ap.parse_args()

    groups = load_groups(args.results_dir, args.dataset)
    # Off a terminal (pipe, CI log) rich would fall back to 80 columns and cut the
    # table, so give it a width that fits every column.
    console = Console(width=None if sys.stdout.isatty() else 140)
    if not groups:
        console.print(
            "[yellow]There are no results yet.[/] Run `python -m src.bench` first."
        )
        return

    rows = build_rows(groups)
    if args.markdown:
        print(render_markdown(rows))
    else:
        render_rich(
            rows, console, f"Benchmark results · {args.dataset or 'all datasets'}"
        )


if __name__ == "__main__":
    main()
