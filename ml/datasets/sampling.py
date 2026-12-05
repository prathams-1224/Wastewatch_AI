"""Reproducible foreground-aware sampling strategies for training sets only."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_sample_weights(
    train_df: pd.DataFrame,
    foreground_target_ratio: float | None = None,
    max_group_oversample_factor: float = 3.0,
) -> np.ndarray:
    """Compute per-sample sampling probabilities for natural or foreground-balanced batches."""
    n = len(train_df)
    if n == 0:
        return np.array([], dtype=np.float64)
    if foreground_target_ratio is None:
        return np.full(n, 1.0 / n, dtype=np.float64)

    fg_mask = train_df["has_foreground"].to_numpy(dtype=bool)
    n_fg = int(fg_mask.sum())
    n_bg = int((~fg_mask).sum())
    if n_fg == 0 or n_bg == 0:
        return np.full(n, 1.0 / n, dtype=np.float64)

    # Base class-level weights to hit target foreground_target_ratio
    w_fg = foreground_target_ratio / n_fg
    w_bg = (1.0 - foreground_target_ratio) / n_bg
    weights = np.where(fg_mask, w_fg, w_bg).astype(np.float64)

    # Cap excessive oversampling of small groups
    max_w = (1.0 / n) * max_group_oversample_factor
    weights = np.minimum(weights, max_w)
    weights /= weights.sum()
    return weights


def compare_sampling_strategies(
    train_df: pd.DataFrame,
    batch_size: int = 16,
    n_batches: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate expected batch compositions across Natural, 40/60, and 50/50 strategies."""
    strategies = {
        "natural": None,
        "fg_40_bg_60": 0.40,
        "fg_50_bg_50": 0.50,
    }
    results: dict[str, Any] = {}
    for name, ratio in strategies.items():
        probs = compute_sample_weights(train_df, foreground_target_ratio=ratio)
        rng = np.random.default_rng(seed)
        draws = rng.choice(len(train_df), size=batch_size * n_batches, replace=True, p=probs)
        sub = train_df.iloc[draws]
        results[name] = {
            "simulated_draws": int(len(sub)),
            "expected_foreground_fraction": round(float(sub["has_foreground"].mean()), 4),
            "expected_waste_fraction": round(float(sub["has_waste"].mean()), 4),
            "expected_leachate_fraction": round(float(sub["has_leachate"].mean()), 4),
            "expected_background_only_fraction": round(float((~sub["has_foreground"]).mean()), 4),
            "unique_samples_drawn": int(sub["sample_id"].nunique()),
        }
    return results
