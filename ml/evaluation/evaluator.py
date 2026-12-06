"""Model evaluation engine aggregating dataset-level confusion matrices."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.evaluation.segmentation_metrics import (
    compute_metrics_from_confusion_matrix,
    update_confusion_matrix,
)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int = 3,
    ignore_index: int = 255,
    max_batches: int | None = None,
    criterion: nn.Module | None = None,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Evaluate a segmentation model via valid-pixel confusion matrix aggregation."""
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    ignored_pixels = 0
    bg_only_samples = 0
    bg_only_fp_pixels = 0
    val_loss_sum = 0.0
    val_batches = 0
    amp_enabled = bool(use_amp and device.type == "cuda")

    group_cms: dict[str, np.ndarray] = defaultdict(lambda: np.zeros((num_classes, num_classes), dtype=np.int64))
    year_cms: dict[int, np.ndarray] = defaultdict(lambda: np.zeros((num_classes, num_classes), dtype=np.int64))

    for b_idx, batch in enumerate(dataloader):
        if max_batches is not None and b_idx >= max_batches:
            break
        images = batch["image"].to(device, non_blocking=device.type == "cuda")
        mask_tensors = batch["mask"].to(device, non_blocking=device.type == "cuda") if criterion is not None else None
        masks = batch["mask"].cpu().numpy()
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(images)
            if criterion is not None and mask_tensors is not None:
                loss = criterion(logits, mask_tensors)
                val_loss_sum += float(loss.item())
                val_batches += 1
        preds = torch.argmax(logits, dim=1).cpu().numpy()

        groups = batch.get("leakage_group_id", ["unknown"] * len(masks))
        years = batch.get("acquisition_year", [-1] * len(masks))

        for i in range(len(masks)):
            yt = masks[i]
            yp = preds[i]
            ignored_pixels += int((yt == ignore_index).sum())
            cm = update_confusion_matrix(cm, yt, yp, num_classes=num_classes, ignore_index=ignore_index)

            valid = yt != ignore_index
            if valid.any() and not ((yt == 1) | (yt == 2)).any():
                bg_only_samples += 1
                bg_only_fp_pixels += int(((yp > 0) & valid).sum())

            g_key = str(groups[i])
            y_key = int(years[i])
            group_cms[g_key] = update_confusion_matrix(group_cms[g_key], yt, yp, num_classes=num_classes, ignore_index=ignore_index)
            year_cms[y_key] = update_confusion_matrix(year_cms[y_key], yt, yp, num_classes=num_classes, ignore_index=ignore_index)

    metrics = compute_metrics_from_confusion_matrix(cm)
    if criterion is not None:
        metrics["val_loss"] = round(val_loss_sum / max(1, val_batches), 6)
    metrics["ignored_pixels"] = int(ignored_pixels)
    metrics["background_only_samples"] = int(bg_only_samples)
    metrics["background_only_fp_pixels"] = int(bg_only_fp_pixels)
    metrics["per_group_foreground_miou"] = {
        k: compute_metrics_from_confusion_matrix(v)["foreground_miou"] for k, v in group_cms.items()
    }
    metrics["per_year_foreground_miou"] = {
        str(k): compute_metrics_from_confusion_matrix(v)["foreground_miou"] for k, v in sorted(year_cms.items())
    }
    return metrics
