"""Tests for src/compare.py: grouping, ordering and the two output formats."""

import json

from rich.console import Console

from src.compare import build_rows, fmt, load_groups, render_markdown, render_rich


def _result(group, seed, val_loss):
    return {
        "group": group,
        "dataset": "toy",
        "params_non_embedding": 1_500_000,
        "kv_cache_bytes_per_token": 1024,
        "val_loss": val_loss,
        "val_bpb": val_loss / 0.69,
        "train": {"train_tokens_per_s": 1000.0 + seed},
        "gen_tokens_per_s": 200.0,
        "gen_tokens_per_s_no_cache": 50.0,
    }


def _write(tmp_path, group, losses):
    for seed, loss in enumerate(losses, start=1):
        (tmp_path / f"{group}_{seed}.json").write_text(
            json.dumps(_result(group, seed, loss))
        )


def test_fmt_single_value_has_no_deviation():
    assert fmt([1.5], 2) == "1.50"


def test_fmt_mean_and_sample_stdev():
    # mean 2, sample stdev 1 (divides by n - 1)
    assert fmt([1.0, 2.0, 3.0], 2) == "2.00 ± 1.00"


def test_rows_are_sorted_best_first(tmp_path):
    _write(tmp_path, "worse", [2.0, 2.1])
    _write(tmp_path, "better", [1.0, 1.1])
    rows = build_rows(load_groups(tmp_path))
    assert [r["group"] for r in rows] == ["better", "worse"]


def test_dataset_filter(tmp_path):
    _write(tmp_path, "a", [1.0])
    assert load_groups(tmp_path, "other") == {}


def test_markdown_has_one_row_per_group(tmp_path):
    _write(tmp_path, "a", [1.0, 1.1])
    _write(tmp_path, "b", [2.0, 2.1])
    lines = render_markdown(build_rows(load_groups(tmp_path))).splitlines()
    assert len(lines) == 4  # header, separator, two groups
    assert lines[2].startswith("| a |")
    assert {line.count("|") for line in lines} == {9}  # 8 columns


def test_rich_table_flags_noise(tmp_path):
    # The gap between the two groups (0.05) is smaller than the seed deviation.
    _write(tmp_path, "a", [1.0, 1.4])
    _write(tmp_path, "b", [1.05, 1.45])
    console = Console(record=True, width=200)
    render_rich(build_rows(load_groups(tmp_path)), console, "t")
    out = console.export_text()
    assert "within noise" in out
    assert "a" in out and "b" in out
