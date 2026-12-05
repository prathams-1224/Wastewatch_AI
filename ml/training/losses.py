"""Semantic segmentation loss functions with ignore=255 and empty-batch safety."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class ForegroundDiceLoss(nn.Module):
    """Soft Dice loss computed only over present foreground classes {1, 2}, ignoring 255."""

    def __init__(
        self,
        foreground_classes: tuple[int, ...] = (1, 2),
        ignore_index: int = 255,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.foreground_classes = foreground_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = targets != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0

        probs = torch.softmax(logits, dim=1)
        class_losses: list[torch.Tensor] = []

        for c in self.foreground_classes:
            gt_c = ((targets == c) & valid).float()
            # Absent-class policy: skip classes with 0 GT pixels in this batch
            # so empty masks are never rewarded with artificial perfect foreground Dice.
            if gt_c.sum() == 0:
                continue
            pred_c = probs[:, c] * valid.float()
            inter = (pred_c * gt_c).sum()
            denom = pred_c.sum() + gt_c.sum()
            dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
            class_losses.append(1.0 - dice)

        if not class_losses:
            return logits.sum() * 0.0
        return torch.stack(class_losses).mean()


class CompositeCEAndDiceLoss(nn.Module):
    """Weighted combination of CrossEntropyLoss (with ignore_index) and ForegroundDiceLoss."""

    def __init__(
        self,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        class_weights: torch.Tensor | None = None,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.ignore_index = ignore_index
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = ForegroundDiceLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = targets != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0
        ce_val = self.ce(logits, targets)
        dice_val = self.dice(logits, targets)
        return self.ce_weight * ce_val + self.dice_weight * dice_val


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with ignore_index support."""

    def __init__(self, gamma: float = 2.0, ignore_index: int = 255) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        valid = targets != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0
        ce = F.cross_entropy(logits, targets, ignore_index=self.ignore_index, reduction="none")
        ce_valid = ce[valid]
        pt = torch.exp(-ce_valid)
        return (((1.0 - pt) ** self.gamma) * ce_valid).mean()


class SafeCrossEntropyLoss(nn.Module):
    """CrossEntropyLoss that returns finite 0.0 on all-ignored batches."""

    def __init__(self, weight: torch.Tensor | None = None, ignore_index: int = 255) -> None:
        super().__init__()
        self.ignore_index = ignore_index
        self.ce = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not (targets != self.ignore_index).any():
            return logits.sum() * 0.0
        return self.ce(logits, targets)


def build_loss(loss_cfg: dict[str, Any], class_weights: list[float] | None = None) -> nn.Module:
    """Factory for Phase 4A loss functions."""
    name = loss_cfg["name"]
    ignore_index = int(loss_cfg.get("ignore_index", 255))
    w_tensor = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None

    if name == "ce_baseline":
        return SafeCrossEntropyLoss(ignore_index=ignore_index)
    if name == "ce_class_weighted":
        return SafeCrossEntropyLoss(weight=w_tensor, ignore_index=ignore_index)
    if name == "ce_plus_foreground_dice":
        return CompositeCEAndDiceLoss(
            ce_weight=float(loss_cfg.get("ce_weight", 0.5)),
            dice_weight=float(loss_cfg.get("dice_weight", 0.5)),
            class_weights=w_tensor,
            ignore_index=ignore_index,
        )
    if name == "focal_ablation":
        return FocalLoss(gamma=float(loss_cfg.get("gamma", 2.0)), ignore_index=ignore_index)
    raise ValueError(f"Unsupported loss: {name}")
