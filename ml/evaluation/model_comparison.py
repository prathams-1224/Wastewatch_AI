"""Model comparison, false-positive/false-negative error analysis, and visualization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def compute_bg_only_and_error_stats(
    per_image_df: pd.DataFrame,
    prefix: str,
) -> dict[str, Any]:
    """Compute background-only waste false positives and missed annotated waste distributions."""
    bg_only = per_image_df[~per_image_df["has_foreground"]]
    pred_w_col = f"{prefix}_pred_waste_px"
    pred_l_col = f"{prefix}_pred_leachate_px"
    pred_w_area_col = f"{prefix}_pred_waste_area_m2"
    w_fn_col = f"{prefix}_waste_fn_px"
    w_to_l_col = f"{prefix}_waste_as_leachate_px"
    l_to_w_col = f"{prefix}_leachate_as_waste_px"

    bg_with_w = bg_only[bg_only[pred_w_col] > 0]
    bg_with_l = bg_only[bg_only[pred_l_col] > 0]

    waste_gt = per_image_df[per_image_df["has_waste"]]
    missed_waste_areas = (
        waste_gt[w_fn_col].to_numpy(dtype=np.float64)
        * waste_gt["pixel_area_m2"].to_numpy(dtype=np.float64)
    )
    completely_missed_waste_imgs = int((waste_gt[f"{prefix}_waste_tp_px"] == 0).sum())

    return {
        "scope_note": "Measurements within the annotated WastePNOA spatial_test split only, not city-wide deployment.",
        "background_only_image_count": int(len(bg_only)),
        "bg_only_images_with_pred_waste": int(len(bg_with_w)),
        "pct_bg_only_images_with_pred_waste": round(100.0 * len(bg_with_w) / max(1, len(bg_only)), 4),
        "bg_only_images_with_pred_leachate": int(len(bg_with_l)),
        "fp_waste_pixels_total_bg_only": int(bg_only[pred_w_col].sum()),
        "fp_waste_pixels_per_bg_only_image": round(float(bg_only[pred_w_col].mean()), 4),
        "fp_waste_area_m2_bg_only_patch_sum_non_dedup": round(float(bg_only[pred_w_area_col].sum()), 2),
        "fp_waste_area_m2_per_bg_only_image_mean": round(float(bg_only[pred_w_area_col].mean()), 4),
        "waste_gt_image_count": int(len(waste_gt)),
        "waste_gt_images_zero_tp": completely_missed_waste_imgs,
        "missed_waste_area_m2_distribution": {
            "mean": round(float(np.mean(missed_waste_areas)), 2) if missed_waste_areas.size else 0.0,
            "median": round(float(np.median(missed_waste_areas)), 2) if missed_waste_areas.size else 0.0,
            "p75": round(float(np.percentile(missed_waste_areas, 75)), 2) if missed_waste_areas.size else 0.0,
            "p90": round(float(np.percentile(missed_waste_areas, 90)), 2) if missed_waste_areas.size else 0.0,
            "max": round(float(np.max(missed_waste_areas)), 2) if missed_waste_areas.size else 0.0,
        },
        "class_confusion_pixels": {
            "gt_waste_predicted_as_leachate": int(per_image_df[w_to_l_col].sum()),
            "gt_leachate_predicted_as_waste": int(per_image_df[l_to_w_col].sum()),
        },
    }


def summarize_rgb_cues_for_error_patches(
    df_subset: pd.DataFrame,
    workspace_root: Path,
    max_samples: int = 24,
) -> dict[str, Any]:
    """Measure objective image RGB brightness, saturation, and edge gradient cues on error patches."""
    import cv2
    import rasterio
    from ml.datasets.image_mask_loader import _extract_rgb_and_valid

    brightness_vals: list[float] = []
    saturation_vals: list[float] = []
    green_dom_vals: list[float] = []
    edge_density_vals: list[float] = []

    for row in df_subset.head(max_samples).itertuples(index=False):
        with rasterio.open(workspace_root / row.image_path) as src:
            rgb, valid = _extract_rgb_and_valid(src)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 80, 160)
        if valid.any():
            r_m = rgb[:, :, 0][valid].astype(np.float32)
            g_m = rgb[:, :, 1][valid].astype(np.float32)
            b_m = rgb[:, :, 2][valid].astype(np.float32)
            brightness_vals.append(float(hsv[:, :, 2][valid].mean()))
            saturation_vals.append(float(hsv[:, :, 1][valid].mean()))
            green_dom_vals.append(float((g_m > (r_m + b_m) * 0.5).mean()))
            edge_density_vals.append(float((edges[valid] > 0).mean()))

    return {
        "samples_measured": len(brightness_vals),
        "mean_hsv_value_0_255": round(float(np.mean(brightness_vals)), 2) if brightness_vals else None,
        "mean_hsv_saturation_0_255": round(float(np.mean(saturation_vals)), 2) if saturation_vals else None,
        "mean_vegetation_green_fraction": round(float(np.mean(green_dom_vals)), 4) if green_dom_vals else None,
        "mean_canny_edge_fraction": round(float(np.mean(edge_density_vals)), 4) if edge_density_vals else None,
    }


def build_comparison_rows(
    baseline_metrics: dict[str, Any],
    seg_metrics: dict[str, Any],
    unet_metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    """Create unified comparison rows for All-Background Baseline, U-Net ResNet34, and SegFormer-B0."""
    rows: list[dict[str, Any]] = []
    for name, m in (
        ("all_background_baseline", baseline_metrics),
        ("unet_resnet34", unet_metrics),
        ("segformer_b0", seg_metrics),
    ):
        pc = m["per_class"]
        bg = pc["background"]
        le = pc["leachate"]
        wa = pc["waste"]
        cm = np.asarray(m["confusion_matrix"], dtype=np.int64)
        bg_total = int(cm[0].sum())
        bg_fp_to_fg = int(cm[0, 1] + cm[0, 2])
        rows.append(
            {
                "model": name,
                "foreground_miou": m["foreground_miou"],
                "all_class_miou": m["all_class_miou"],
                "overall_pixel_accuracy": m["overall_pixel_accuracy"],
                "background_fpr": (bg_fp_to_fg / bg_total) if bg_total > 0 else None,
                "background_iou": bg["iou"],
                "leachate_iou": le["iou"],
                "leachate_f1": le["f1_dice"],
                "leachate_precision": le["precision"],
                "leachate_recall": le["recall"],
                "waste_iou": wa["iou"],
                "waste_f1": wa["f1_dice"],
                "waste_precision": wa["precision"],
                "waste_recall": wa["recall"],
                "waste_tp_pixels": wa["tp"],
                "waste_fp_pixels": wa["fp"],
                "waste_fn_pixels": wa["fn"],
                "leachate_tp_pixels": le["tp"],
                "leachate_fp_pixels": le["fp"],
                "leachate_fn_pixels": le["fn"],
            }
        )
    return rows
