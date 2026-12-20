"""Utils: precision, hardware metadata, seeeds and devices"""

from __future__ import annotations

import random
import subprocess

import numpy as np
import torch


def set_seed(seed: int) -> None:
    # Fixes all the random sources: without this to same processes would be not the same
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"  # Oh fuck, really? You're already done bruh :(


def pick_dtype(dtype: str, device: str) -> torch.dtype:
    if dtype != "auto":
        return getattr(torch, dtype)

    if device == "cuda" and torch.cuda.is_bf16_supported():
        return (
            torch.bfloat16
        )  # RTX 3060 (Ampere) supports bf16: GradScaler is not needed
    return torch.float16 if device == "cuda" else torch.float32


def hardware_info(device: str) -> dict:
    info = {"device": device, "torch": torch.__version__}
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        info.update(
            gpu=p.name,
            gpu_mem_gb=round(p.total_memory / 1e9, 2),
            cuda=torch.version.cuda,
        )
    return info


def git_commit() -> str | None:
    # Save the commit in each result gives us an opportunity to know the seed code in every moment
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()

    except (subprocess.CalledProcessError, OSError):
        return None
