"""Runtime choices shared by future scripts and notebooks."""

import random

import numpy as np
import torch


def seed_everything(seed: int) -> torch.Generator:
    """Seed Python, NumPy and PyTorch, returning a separate loader generator."""
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    """Use each PyTorch worker's assigned seed for Python and NumPy."""
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def select_device(request: str = "auto") -> torch.device:
    """Prefer CUDA in auto mode and fail on an unavailable explicit request."""
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    if request not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported device: {request}")
    if request == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(request)


def use_amp(device: torch.device, mode: str | bool = "auto") -> bool:
    """Enable mixed precision only on supported CUDA devices."""
    if mode not in ("auto", True, False):
        raise ValueError("AMP must be auto, true or false")
    return bool(mode and device.type == "cuda" and torch.cuda.is_available()
                and torch.amp.autocast_mode.is_autocast_available("cuda"))
