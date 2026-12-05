"""Deterministic foreground-aware PyTorch Sampler for training manifests."""

from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from torch.utils.data import Sampler

from ml.datasets.sampling import compute_sample_weights


class WastePNOASampler(Sampler[int]):
    """Deterministic sampler supporting natural, 40:60, and 50:50 foreground/background ratios."""

    def __init__(
        self,
        train_df: pd.DataFrame,
        strategy: str = "fg_40_bg_60",
        max_group_oversample_factor: float = 3.0,
        samples_per_epoch: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.n = len(train_df)
        self.strategy = strategy
        self.samples_per_epoch = int(samples_per_epoch) if samples_per_epoch is not None else self.n
        self.seed = int(seed)
        self.epoch = 0

        ratio_map = {
            "natural": None,
            "fg_40_bg_60": 0.40,
            "fg_50_bg_50": 0.50,
        }
        if strategy not in ratio_map:
            raise ValueError(f"Unsupported sampling strategy: {strategy}")

        self.weights = compute_sample_weights(
            train_df,
            foreground_target_ratio=ratio_map[strategy],
            max_group_oversample_factor=max_group_oversample_factor,
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + self.epoch)
        if self.strategy == "natural" and self.samples_per_epoch == self.n:
            indices = rng.permutation(self.n).tolist()
        else:
            indices = rng.choice(
                self.n, size=self.samples_per_epoch, replace=True, p=self.weights
            ).tolist()
        return iter(indices)

    def __len__(self) -> int:
        return self.samples_per_epoch
