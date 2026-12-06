"""Geographic, temporal, resolution, and object-scale metric aggregation utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.evaluation.segmentation_metrics import compute_metrics_from_confusion_matrix


def assign_pixel_spacing_bin(spacing_m: float) -> str:
    if spacing_m <= 0.22:
        return "fine_<=0.22m"
    if spacing_m <= 0.28:
        return "medium_0.22_0.28m"
    return "coarse_>0.28m"


def assign_foreground_coverage_bin(fg_fraction: float) -> str:
    if fg_fraction <= 0.0:
        return "background_only_0pct"
    if fg_fraction <= 0.02:
        return "sparse_0_2pct"
    if fg_fraction <= 0.10:
        return "moderate_2_10pct"
    return "dense_>10pct"


def assign_component_size_bin(max_component_px: int) -> str:
    if max_component_px <= 0:
        return "background_only"
    if max_component_px < 500:
        return "small_<500px"
    if max_component_px <= 5000:
        return "medium_500_5000px"
    return "large_>5000px"


def aggregate_confusion_matrices(
    df: pd.DataFrame,
    cm_col: str,
    group_col: str,
    num_classes: int = 3,
) -> list[dict[str, Any]]:
    """Aggregate per-image 3x3 confusion matrices by group_col and compute exact dataset-level metrics."""
    rows: list[dict[str, Any]] = []
    for gval, sub in df.groupby(group_col, sort=True):
        cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        for mat in sub[cm_col]:
            cm += np.asarray(mat, dtype=np.int64).reshape(num_classes, num_classes)
        metrics = compute_metrics_from_confusion_matrix(cm)
        per_cls = metrics["per_class"]
        rows.append(
            {
                "group_type": group_col,
                "group_value": str(gval),
                "num_images": int(len(sub)),
                "foreground_images": int(sub["has_foreground"].sum()),
                "waste_images": int(sub["has_waste"].sum()),
                "leachate_images": int(sub["has_leachate"].sum()),
                "valid_pixels": int(cm.sum()),
                "overall_pixel_accuracy": metrics["overall_pixel_accuracy"],
                "all_class_miou": metrics["all_class_miou"],
                "foreground_miou": metrics["foreground_miou"],
                "background_iou": per_cls["background"]["iou"],
                "leachate_iou": per_cls["leachate"]["iou"],
                "leachate_f1": per_cls["leachate"]["f1_dice"],
                "leachate_precision": per_cls["leachate"]["precision"],
                "leachate_recall": per_cls["leachate"]["recall"],
                "waste_iou": per_cls["waste"]["iou"],
                "waste_f1": per_cls["waste"]["f1_dice"],
                "waste_precision": per_cls["waste"]["precision"],
                "waste_recall": per_cls["waste"]["recall"],
            }
        )
    return rows
