"""Device selection and conservative CPU thread configuration."""

from __future__ import annotations

import torch


def select_device(prefer_gpu: bool = True, cpu_threads: int | None = 4) -> torch.device:
    """Select CUDA if available and preferred, otherwise CPU with bounded threads."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    if cpu_threads is not None and cpu_threads > 0:
        torch.set_num_threads(int(cpu_threads))
    return torch.device("cpu")
