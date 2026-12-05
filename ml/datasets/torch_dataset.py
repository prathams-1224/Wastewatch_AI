"""PyTorch Dataset wrapper around Phase 3 image_mask_loader, augmentation, and normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ml.datasets.image_mask_loader import load_image_and_mask
from ml.preprocessing.augmentation_spec import apply_synchronized_augmentation
from ml.preprocessing.normalization import normalize_rgb_image


class WastePNOATorchDataset(Dataset):
    """On-demand PyTorch Dataset for WastePNOA semantic segmentation."""

    def __init__(
        self,
        manifest_path: str | Path | pd.DataFrame,
        workspace_root: str | Path = ".",
        mean: tuple[float, ...] | list[float] = (0.485, 0.456, 0.406),
        std: tuple[float, ...] | list[float] = (0.229, 0.224, 0.225),
        augment: bool = False,
        seed: int = 42,
        target_size: tuple[int, int] | None = None,
        max_samples: int | None = None,
        expected_shape: tuple[int, int] | None = (512, 512),
    ) -> None:
        self.workspace_root = Path(workspace_root)
        if isinstance(manifest_path, pd.DataFrame):
            df = manifest_path.copy()
        else:
            p = Path(manifest_path)
            if not p.is_absolute():
                p = self.workspace_root / p
            df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)

        if max_samples is not None:
            df = df.head(max_samples).copy()
        self.df = df.reset_index(drop=True)
        self.mean = list(mean)
        self.std = list(std)
        self.augment = augment
        self.seed = int(seed)
        self.target_size = target_size
        self.expected_shape = expected_shape

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        loaded = load_image_and_mask(
            image_path=row["image_path"],
            semantic_mask_path=row["semantic_mask_path"] if pd.notna(row["semantic_mask_path"]) else "",
            annotation_status=row["annotation_status"],
            workspace_root=self.workspace_root,
            expected_shape=self.expected_shape,
        )
        img = loaded["image"]
        mask = loaded["mask"]

        if self.augment:
            rng = np.random.default_rng(self.seed + idx)
            img, mask, _ = apply_synchronized_augmentation(img, mask, rng)

        norm_img = normalize_rgb_image(img, self.mean, self.std)  # HxWx3 float32
        img_t = torch.from_numpy(np.ascontiguousarray(np.transpose(norm_img, (2, 0, 1)))).float()
        mask_t = torch.from_numpy(np.ascontiguousarray(mask)).long()

        if self.target_size is not None and tuple(mask_t.shape) != tuple(self.target_size):
            th, tw = self.target_size
            img_t = F.interpolate(img_t.unsqueeze(0), size=(th, tw), mode="bilinear", align_corners=False).squeeze(0)
            mask_t = F.interpolate(mask_t.unsqueeze(0).unsqueeze(0).float(), size=(th, tw), mode="nearest").squeeze(0).squeeze(0).long()

        return {
            "image": img_t,
            "mask": mask_t,
            "sample_id": str(row["sample_id"]),
            "leakage_group_id": str(row["leakage_group_id"]),
            "acquisition_year": int(row["acquisition_year"]),
        }
