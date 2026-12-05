"""Image registration quality pilot using ORB feature matching and RANSAC translation/affine estimation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw


def estimate_pair_displacement(
    earlier_tif: Path,
    later_tif: Path,
    max_features: int = 1500,
    ransac_thresh_px: float = 3.0,
    min_inliers: int = 12,
) -> dict[str, Any]:
    """Estimate residual positional displacement between two aligned historical RGB images using ORB + RANSAC."""
    with rasterio.open(earlier_tif) as src_a:
        arr_a = src_a.read([1, 2, 3])
    with rasterio.open(later_tif) as src_b:
        arr_b = src_b.read([1, 2, 3])

    gray_a = cv2.cvtColor(np.transpose(arr_a, (1, 2, 0)), cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(np.transpose(arr_b, (1, 2, 0)), cv2.COLOR_RGB2GRAY)

    orb = cv2.ORB_create(nfeatures=max_features)
    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)

    if des_a is None or des_b is None or len(kp_a) < 4 or len(kp_b) < 4:
        return {
            "method": "ORB+RANSAC_AffinePartial2D",
            "total_matches": 0,
            "inlier_matches": 0,
            "dx_px": None,
            "dy_px": None,
            "displacement_px": None,
            "reliable": False,
            "failure_reason": "insufficient_keypoints",
        }

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des_a, des_b), key=lambda m: m.distance)
    if len(matches) < 4:
        return {
            "method": "ORB+RANSAC_AffinePartial2D",
            "total_matches": len(matches),
            "inlier_matches": 0,
            "dx_px": None,
            "dy_px": None,
            "displacement_px": None,
            "reliable": False,
            "failure_reason": "insufficient_matches",
        }

    pts_a = np.float32([kp_a[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    mat, inliers = cv2.estimateAffinePartial2D(
        pts_a, pts_b, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh_px
    )
    if mat is None or inliers is None:
        return {
            "method": "ORB+RANSAC_AffinePartial2D",
            "total_matches": len(matches),
            "inlier_matches": 0,
            "dx_px": None,
            "dy_px": None,
            "displacement_px": None,
            "reliable": False,
            "failure_reason": "ransac_failed",
        }

    inlier_count = int(inliers.sum())
    dx_px = float(mat[0, 2])
    dy_px = float(mat[1, 2])
    disp_px = float(np.hypot(dx_px, dy_px))
    reliable = inlier_count >= min_inliers and disp_px < 50.0

    return {
        "method": "ORB+RANSAC_AffinePartial2D",
        "total_matches": int(len(matches)),
        "inlier_matches": inlier_count,
        "dx_px": round(dx_px, 3),
        "dy_px": round(dy_px, 3),
        "displacement_px": round(disp_px, 3),
        "reliable": bool(reliable),
        "failure_reason": None if reliable else "low_inliers_or_excessive_shift",
    }


def _save_registration_panel(
    earlier_tif: Path,
    later_tif: Path,
    title: str,
    out_path: Path,
) -> None:
    with rasterio.open(earlier_tif) as src_a:
        rgb_a = np.transpose(src_a.read([1, 2, 3]), (1, 2, 0)).astype(np.uint8)
    with rasterio.open(later_tif) as src_b:
        rgb_b = np.transpose(src_b.read([1, 2, 3]), (1, 2, 0)).astype(np.uint8)

    h, w, _ = rgb_a.shape
    blend = (0.5 * rgb_a + 0.5 * rgb_b).astype(np.uint8)
    header_h = 34
    canvas = Image.new("RGB", (w * 3, h + header_h), (245, 245, 245))
    canvas.paste(Image.fromarray(rgb_a), (0, header_h))
    canvas.paste(Image.fromarray(rgb_b), (w, header_h))
    canvas.paste(Image.fromarray(blend), (w * 2, header_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill=(20, 20, 20))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_registration_pilot(
    pair_df: pd.DataFrame,
    workspace_root: Path,
    review_dir: Path,
    sample_size: int = 36,
    seed: int = 42,
) -> pd.DataFrame:
    """Select ~36 deterministic representative pairs and evaluate registration quality."""
    eligible = pair_df[pair_df["pair_classification"] == "exact_grid_aligned"].copy()
    if eligible.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    # Stratify by year combination
    sampled_parts = []
    year_combos = sorted(eligible.groupby(["earlier_year", "later_year"]).groups.keys())
    per_combo = max(1, sample_size // max(1, len(year_combos)))
    for y1, y2 in year_combos:
        sub = eligible[(eligible["earlier_year"] == y1) & (eligible["later_year"] == y2)]
        take = min(len(sub), per_combo)
        idx = rng.choice(len(sub), size=take, replace=False)
        sampled_parts.append(sub.iloc[sorted(idx)])

    sampled = pd.concat(sampled_parts, ignore_index=True).drop_duplicates("pair_id")
    if len(sampled) < sample_size and len(eligible) > len(sampled):
        rem = eligible[~eligible["pair_id"].isin(sampled["pair_id"])]
        need = min(sample_size - len(sampled), len(rem))
        idx = rng.choice(len(rem), size=need, replace=False)
        sampled = pd.concat([sampled, rem.iloc[sorted(idx)]], ignore_index=True)

    results = []
    for row in sampled.head(sample_size).itertuples(index=False):
        ea_p = workspace_root / row.earlier_rel_path
        la_p = workspace_root / row.later_rel_path
        est = estimate_pair_displacement(ea_p, la_p)
        px_m = float(row.earlier_pixel_spacing_x_m)
        disp_m = round(est["displacement_px"] * px_m, 3) if est["displacement_px"] is not None else None
        needs_review = (not est["reliable"]) or (est["displacement_px"] is not None and est["displacement_px"] > 4.0)

        results.append(
            {
                "pair_id": row.pair_id,
                "earlier_year": int(row.earlier_year),
                "later_year": int(row.later_year),
                "physical_site_id": row.physical_site_id,
                "pixel_spacing_m": round(px_m, 4),
                **est,
                "displacement_m": disp_m,
                "human_review_required": bool(needs_review),
            }
        )
        panel_title = (
            f"{row.pair_id} ({row.earlier_year}->{row.later_year}) | "
            f"inliers={est['inlier_matches']} | disp={est['displacement_px']}px ({disp_m}m)"
        )
        _save_registration_panel(ea_p, la_p, panel_title, review_dir / f"{row.pair_id}_reg.png")

    return pd.DataFrame(results)
