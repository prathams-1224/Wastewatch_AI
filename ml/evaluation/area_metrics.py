"""Geodesic physical area estimation and patch-level area error metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import box

from geospatial.indexing.raster_metadata import compute_geodesic_area_m2


def compute_patch_pixel_area_m2(row: Any) -> float:
    """Compute exact WGS84 geodesic area per pixel (m^2/px) for a raster footprint.

    Never computes area directly in square degrees.
    """
    poly = box(float(row.lon_min), float(row.lat_min), float(row.lon_max), float(row.lat_max))
    total_area_m2 = compute_geodesic_area_m2(poly)
    total_pixels = int(row.image_width) * int(row.image_height)
    return float(total_area_m2 / total_pixels) if total_pixels > 0 else 0.0


def compute_image_area_errors(
    ref_waste_px: int,
    pred_waste_px: int,
    ref_leachate_px: int,
    pred_leachate_px: int,
    pixel_area_m2: float,
) -> dict[str, Any]:
    """Compute reference, predicted, signed, absolute, and relative physical area errors for one image."""
    ref_w_m2 = float(ref_waste_px * pixel_area_m2)
    pred_w_m2 = float(pred_waste_px * pixel_area_m2)
    w_signed = pred_w_m2 - ref_w_m2
    w_abs = abs(w_signed)
    w_rel = (w_signed / ref_w_m2) if ref_w_m2 > 0.0 else None

    ref_l_m2 = float(ref_leachate_px * pixel_area_m2)
    pred_l_m2 = float(pred_leachate_px * pixel_area_m2)
    l_signed = pred_l_m2 - ref_l_m2
    l_abs = abs(l_signed)
    l_rel = (l_signed / ref_l_m2) if ref_l_m2 > 0.0 else None

    return {
        "pixel_area_m2": float(pixel_area_m2),
        "ref_waste_area_m2": ref_w_m2,
        "pred_waste_area_m2": pred_w_m2,
        "waste_signed_error_m2": w_signed,
        "waste_abs_error_m2": w_abs,
        "waste_rel_error": w_rel,
        "ref_leachate_area_m2": ref_l_m2,
        "pred_leachate_area_m2": pred_l_m2,
        "leachate_signed_error_m2": l_signed,
        "leachate_abs_error_m2": l_abs,
        "leachate_rel_error": l_rel,
    }


def summarize_patch_area_errors(df: pd.DataFrame, prefix: str) -> dict[str, Any]:
    """Summarize patch-level physical area errors for a single model.

    Note: Patch-level areas are NOT summed as unique geographic coverage because tiles can overlap.
    """
    summary: dict[str, Any] = {
        "evaluation_unit": "patch_level_not_deduplicated_for_overlap",
        "num_patches": int(len(df)),
    }
    for cls_name in ("waste", "leachate"):
        ref_col = f"ref_{cls_name}_area_m2"
        pred_col = f"{prefix}_pred_{cls_name}_area_m2"
        signed_col = f"{prefix}_{cls_name}_signed_error_m2"
        abs_col = f"{prefix}_{cls_name}_abs_error_m2"
        rel_col = f"{prefix}_{cls_name}_rel_error"

        signed = df[signed_col].to_numpy(dtype=np.float64)
        abs_err = df[abs_col].to_numpy(dtype=np.float64)
        nonzero_mask = df[ref_col].to_numpy(dtype=np.float64) > 0.0
        rel_vals = df.loc[nonzero_mask, rel_col].dropna().to_numpy(dtype=np.float64)
        abs_rel_vals = np.abs(rel_vals) if rel_vals.size > 0 else np.array([], dtype=np.float64)

        summary[cls_name] = {
            "nonzero_ref_patches": int(nonzero_mask.sum()),
            "mean_ref_area_m2": float(np.mean(df[ref_col])),
            "mean_pred_area_m2": float(np.mean(df[pred_col])),
            "mean_signed_error_m2": float(np.mean(signed)),
            "mae_m2": float(np.mean(abs_err)),
            "rmse_m2": float(math.sqrt(float(np.mean(signed ** 2)))),
            "median_abs_error_m2": float(np.median(abs_err)),
            "p90_abs_error_m2": float(np.percentile(abs_err, 90)),
            "nonzero_ref_mae_m2": float(np.mean(abs_err[nonzero_mask])) if nonzero_mask.any() else None,
            "nonzero_ref_mean_rel_error": float(np.mean(rel_vals)) if rel_vals.size > 0 else None,
            "nonzero_ref_median_abs_rel_error": float(np.median(abs_rel_vals)) if abs_rel_vals.size > 0 else None,
        }
    return summary
