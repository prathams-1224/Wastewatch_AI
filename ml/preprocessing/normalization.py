"""Model-specific RGB normalization and streaming training-set channel statistics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_normalization_config(
    model_name: str,
    config_path: str | Path = "configs/preprocessing.yaml",
) -> dict[str, Any]:
    """Load encoder-specific normalization parameters from configs/preprocessing.yaml."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    norm_cfg = cfg["normalization"]
    if model_name not in norm_cfg:
        raise KeyError(f"Unknown model normalization config: {model_name}")
    return norm_cfg[model_name]


def normalize_rgb_image(
    rgb_uint8: np.ndarray,
    mean: list[float] | tuple[float, ...],
    std: list[float] | tuple[float, ...],
) -> np.ndarray:
    """Normalize an HxWx3 uint8 RGB image to float32 using ImageNet or dataset channel stats."""
    x = rgb_uint8.astype(np.float32) / 255.0
    m = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    s = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    return (x - m) / s
