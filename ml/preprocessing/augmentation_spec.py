"""Reproducible synchronized image-mask augmentation utilities (training only)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def apply_synchronized_augmentation(
    image: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    ignore_index: int = 255,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Apply deterministic/seeded geometric + photometric transforms without altering semantic class IDs."""
    img = image.copy()
    msk = mask.copy()
    ops: list[str] = []

    if rng.random() < 0.5:
        img = np.ascontiguousarray(img[:, ::-1, :])
        msk = np.ascontiguousarray(msk[:, ::-1])
        ops.append("hflip")

    if rng.random() < 0.5:
        img = np.ascontiguousarray(img[::-1, :, :])
        msk = np.ascontiguousarray(msk[::-1, :])
        ops.append("vflip")

    if rng.random() < 0.5:
        k = int(rng.integers(1, 4))
        img = np.ascontiguousarray(np.rot90(img, k=k, axes=(0, 1)))
        msk = np.ascontiguousarray(np.rot90(msk, k=k, axes=(0, 1)))
        ops.append(f"rot{90 * k}")

    # Photometric transforms apply ONLY to RGB imagery, never to semantic mask
    if rng.random() < 0.4:
        alpha = float(rng.uniform(0.88, 1.12))
        beta = float(rng.uniform(-12.0, 12.0))
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        ops.append("brightness_contrast")

    if rng.random() < 0.3:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.int16)
        hsv[:, :, 0] = (hsv[:, :, 0] + int(rng.integers(-5, 6))) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] + int(rng.integers(-10, 11)), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] + int(rng.integers(-10, 11)), 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        ops.append("hsv_jitter")

    return img, msk, ops
