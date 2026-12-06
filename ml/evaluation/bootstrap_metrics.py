"""Cluster-level paired bootstrap confidence intervals grouped by leakage_group_id."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ml.evaluation.segmentation_metrics import compute_metrics_from_confusion_matrix


def _extract_key_metrics(cm: np.ndarray, extended: bool = False) -> dict[str, float | None]:
    m = compute_metrics_from_confusion_matrix(cm)
    pc = m["per_class"]
    out: dict[str, float | None] = {
        "waste_iou": pc["waste"]["iou"],
        "waste_f1": pc["waste"]["f1_dice"],
        "leachate_iou": pc["leachate"]["iou"],
        "foreground_miou": m["foreground_miou"],
    }
    if extended:
        out.update(
            {
                "waste_precision": pc["waste"]["precision"],
                "waste_recall": pc["waste"]["recall"],
                "leachate_f1": pc["leachate"]["f1_dice"],
                "leachate_precision": pc["leachate"]["precision"],
                "leachate_recall": pc["leachate"]["recall"],
                "all_class_miou": m["all_class_miou"],
                "overall_pixel_accuracy": m["overall_pixel_accuracy"],
            }
        )
    return out


def _group_confusion_stack(
    per_image_df: pd.DataFrame, cm_col: str, group_col: str
) -> tuple[list[str], np.ndarray]:
    group_ids = sorted(per_image_df[group_col].astype(str).unique().tolist())
    if not group_ids:
        raise ValueError("No geographic groups available for bootstrap.")
    group_cms: dict[str, np.ndarray] = {}
    for gid, sub in per_image_df.groupby(per_image_df[group_col].astype(str), sort=True):
        cm = np.zeros((3, 3), dtype=np.int64)
        for mat in sub[cm_col]:
            cm += np.asarray(mat, dtype=np.int64).reshape(3, 3)
        group_cms[gid] = cm
    return group_ids, np.stack([group_cms[g] for g in group_ids], axis=0)


def single_model_group_bootstrap(
    per_image_df: pd.DataFrame,
    cm_col: str = "seg_cm",
    group_col: str = "leakage_group_id",
    n_replicates: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 95% cluster bootstrap CIs for one model by resampling leakage_group_id."""
    group_ids, cm_stack = _group_confusion_stack(per_image_df, cm_col, group_col)
    n_groups = len(group_ids)
    metric_names = (
        "foreground_miou",
        "all_class_miou",
        "overall_pixel_accuracy",
        "waste_iou",
        "waste_f1",
        "waste_precision",
        "waste_recall",
        "leachate_iou",
        "leachate_f1",
        "leachate_precision",
        "leachate_recall",
    )
    dists: dict[str, list[float]] = {k: [] for k in metric_names}
    rng = np.random.default_rng(int(seed))
    for _ in range(int(n_replicates)):
        idx = rng.integers(0, n_groups, size=n_groups)
        weights = np.bincount(idx, minlength=n_groups).astype(np.int64)
        cm = np.tensordot(weights, cm_stack, axes=(0, 0))
        metrics = _extract_key_metrics(cm, extended=True)
        for k in metric_names:
            val = metrics[k]
            if val is not None:
                dists[k].append(float(val))
    return {
        "resampling_unit": group_col,
        "num_independent_groups": n_groups,
        "n_replicates": int(n_replicates),
        "seed": int(seed),
        "metrics": {k: _summarize_samples(dists[k]) for k in metric_names},
    }


def _summarize_samples(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"mean": None, "ci_95_low": None, "ci_95_high": None, "valid_replicates": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "ci_95_low": float(np.percentile(arr, 2.5)),
        "ci_95_high": float(np.percentile(arr, 97.5)),
        "valid_replicates": int(arr.size),
    }


def paired_group_bootstrap(
    per_image_df: pd.DataFrame,
    seg_cm_col: str = "seg_cm",
    unet_cm_col: str = "unet_cm",
    group_col: str = "leakage_group_id",
    n_replicates: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 95% cluster bootstrap CIs by resampling geographic leakage groups with replacement."""
    group_ids, seg_stack = _group_confusion_stack(per_image_df, seg_cm_col, group_col)
    _, unet_stack = _group_confusion_stack(per_image_df, unet_cm_col, group_col)
    n_groups = len(group_ids)

    metric_names = ("waste_iou", "waste_f1", "leachate_iou", "foreground_miou")
    seg_dists: dict[str, list[float]] = {k: [] for k in metric_names}
    unet_dists: dict[str, list[float]] = {k: [] for k in metric_names}
    diff_dists: dict[str, list[float]] = {k: [] for k in metric_names}

    rng = np.random.default_rng(int(seed))
    for _ in range(int(n_replicates)):
        idx = rng.integers(0, n_groups, size=n_groups)
        weights = np.bincount(idx, minlength=n_groups).astype(np.int64)
        s_cm = np.tensordot(weights, seg_stack, axes=(0, 0))
        u_cm = np.tensordot(weights, unet_stack, axes=(0, 0))
        sm = _extract_key_metrics(s_cm)
        um = _extract_key_metrics(u_cm)
        for k in metric_names:
            sv = sm[k]
            uv = um[k]
            if sv is not None:
                seg_dists[k].append(float(sv))
            if uv is not None:
                unet_dists[k].append(float(uv))
            if sv is not None and uv is not None:
                diff_dists[k].append(float(sv - uv))

    paired_diff_summary = {}
    for k in metric_names:
        s_sum = _summarize_samples(diff_dists[k])
        pos_frac = (
            float(np.mean(np.asarray(diff_dists[k], dtype=np.float64) > 0.0))
            if diff_dists[k]
            else None
        )
        paired_diff_summary[k] = {
            **s_sum,
            "prob_segformer_gt_unet": pos_frac,
            "excludes_zero": bool(
                s_sum["ci_95_low"] is not None
                and s_sum["ci_95_high"] is not None
                and (s_sum["ci_95_low"] > 0.0 or s_sum["ci_95_high"] < 0.0)
            ),
        }

    return {
        "resampling_unit": group_col,
        "num_independent_groups": n_groups,
        "n_replicates": int(n_replicates),
        "seed": int(seed),
        "segformer_b0": {k: _summarize_samples(seg_dists[k]) for k in metric_names},
        "unet_resnet34": {k: _summarize_samples(unet_dists[k]) for k in metric_names},
        "paired_difference_segformer_minus_unet": paired_diff_summary,
    }
