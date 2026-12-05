"""Framework-independent semantic segmentation metric utilities."""

from __future__ import annotations

from typing import Any

import numpy as np


def update_confusion_matrix(
    cm: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 3,
    ignore_index: int = 255,
) -> np.ndarray:
    """Accumulate confusion matrix over valid pixels (excluding ignore_index)."""
    valid = (y_true != ignore_index) & (y_true >= 0) & (y_true < num_classes)
    yt = y_true[valid].astype(np.int64)
    yp = y_pred[valid].astype(np.int64)
    idx = yt * num_classes + yp
    counts = np.bincount(idx, minlength=num_classes * num_classes)
    return cm + counts.reshape(num_classes, num_classes)


def compute_metrics_from_confusion_matrix(
    cm: np.ndarray,
    class_names: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Compute IoU, Dice/F1, precision, recall, and accuracy from a dataset-level confusion matrix.

    Returns None for undefined metrics (e.g. precision when TP + FP == 0) rather than fabricating 0 or 1.
    """
    names = class_names or {0: "background", 1: "leachate", 2: "waste"}
    num_classes = cm.shape[0]
    total = int(cm.sum())
    correct = int(np.trace(cm))
    overall_acc = (correct / total) if total > 0 else None

    per_class: dict[str, Any] = {}
    ious: list[float] = []
    fg_ious: list[float] = []

    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        support = tp + fn

        iou = (tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else None
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else None
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else None
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else None

        if iou is not None:
            ious.append(iou)
            if c > 0:
                fg_ious.append(iou)

        cname = names.get(c, f"class_{c}")
        per_class[cname] = {
            "support_pixels": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "iou": iou,
            "f1_dice": f1,
            "precision": prec,
            "recall": rec,
        }

    fg_miou = float(np.mean(fg_ious)) if fg_ious else None
    all_miou = float(np.mean(ious)) if ious else None

    return {
        "overall_pixel_accuracy": overall_acc,
        "all_class_miou": all_miou,
        "foreground_miou": fg_miou,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
