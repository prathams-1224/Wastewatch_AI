"""Common valid pixel masks, reference waste/leachate change analysis, and visualization."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw
from rasterio.enums import Resampling
from rasterio.warp import reproject

from ml.datasets.wastepnoa import decode_png_array


def read_aligned_pair_arrays(
    earlier_tif: Path,
    later_tif: Path,
    earlier_label: Path | None,
    later_label: Path | None,
    requires_resampling: bool = False,
) -> dict[str, Any]:
    """Read RGB, validity masks, and semantic masks on a common grid (resampling later->earlier if needed)."""
    with rasterio.open(earlier_tif) as src_a:
        arr_a = src_a.read()
        t_a, crs_a, w_a, h_a = src_a.transform, src_a.crs, src_a.width, src_a.height
        has_alpha_a = src_a.count >= 4

    with rasterio.open(later_tif) as src_b:
        arr_b = src_b.read()
        t_b, crs_b = src_b.transform, src_b.crs
        has_alpha_b = src_b.count >= 4

    rgb_a = np.transpose(arr_a[:3], (1, 2, 0)).astype(np.uint8)
    valid_a = np.ones((h_a, w_a), dtype=bool)
    if has_alpha_a:
        valid_a &= arr_a[3] > 0

    if earlier_label is not None and earlier_label.is_file():
        ok_a, m_a, _ = decode_png_array(earlier_label)
        mask_a = m_a.astype(np.uint8) if (ok_a and m_a is not None) else np.zeros((h_a, w_a), dtype=np.uint8)
    else:
        mask_a = np.zeros((h_a, w_a), dtype=np.uint8)

    valid_b_src = np.ones((arr_b.shape[1], arr_b.shape[2]), dtype=bool)
    if has_alpha_b:
        valid_b_src &= arr_b[3] > 0

    if later_label is not None and later_label.is_file():
        ok_b, m_b, _ = decode_png_array(later_label)
        mask_b_src = m_b.astype(np.uint8) if (ok_b and m_b is not None) else np.zeros((arr_b.shape[1], arr_b.shape[2]), dtype=np.uint8)
    else:
        mask_b_src = np.zeros((arr_b.shape[1], arr_b.shape[2]), dtype=np.uint8)

    if requires_resampling or arr_b.shape[1:] != (h_a, w_a):
        rgb_b_bands = np.zeros((3, h_a, w_a), dtype=np.uint8)
        for b in range(3):
            reproject(
                source=arr_b[b],
                destination=rgb_b_bands[b],
                src_transform=t_b,
                src_crs=crs_b,
                dst_transform=t_a,
                dst_crs=crs_a,
                resampling=Resampling.bilinear,
            )
        rgb_b = np.transpose(rgb_b_bands, (1, 2, 0))

        valid_b_u8 = np.zeros((h_a, w_a), dtype=np.uint8)
        reproject(
            source=valid_b_src.astype(np.uint8),
            destination=valid_b_u8,
            src_transform=t_b,
            src_crs=crs_b,
            dst_transform=t_a,
            dst_crs=crs_a,
            resampling=Resampling.nearest,
            src_nodata=0,
            dst_nodata=0,
        )
        valid_b = valid_b_u8 > 0

        mask_b = np.zeros((h_a, w_a), dtype=np.uint8)
        reproject(
            source=mask_b_src,
            destination=mask_b,
            src_transform=t_b,
            src_crs=crs_b,
            dst_transform=t_a,
            dst_crs=crs_a,
            resampling=Resampling.nearest,
        )
    else:
        rgb_b = np.transpose(arr_b[:3], (1, 2, 0)).astype(np.uint8)
        valid_b = valid_b_src
        mask_b = mask_b_src

    common_valid = valid_a & valid_b
    return {
        "rgb_a": rgb_a,
        "rgb_b": rgb_b,
        "mask_a": mask_a,
        "mask_b": mask_b,
        "common_valid": common_valid,
    }


def compute_class_change_metrics(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    common_valid: np.ndarray,
    class_id: int,
    pixel_area_m2: float,
    interval_years: int,
    prefix_label: str,
) -> dict[str, Any]:
    """Compute new, persistent, removed, and net change metrics with conservation checks."""
    a_cls = (mask_a == class_id) & common_valid
    b_cls = (mask_b == class_id) & common_valid

    persistent_px = int((a_cls & b_cls).sum())
    new_px = int((~a_cls & b_cls).sum())
    removed_px = int((a_cls & ~b_cls).sum())
    no_cls_px = int((~a_cls & ~b_cls & common_valid).sum())
    invalid_px = int((~common_valid).sum())
    valid_px = int(common_valid.sum())

    earlier_px = persistent_px + removed_px
    later_px = persistent_px + new_px
    net_px = new_px - removed_px

    earlier_area = earlier_px * pixel_area_m2
    later_area = later_px * pixel_area_m2
    new_area = new_px * pixel_area_m2
    persistent_area = persistent_px * pixel_area_m2
    removed_area = removed_px * pixel_area_m2
    net_area = net_px * pixel_area_m2
    common_area = valid_px * pixel_area_m2

    # Conservation identities
    id1_ok = abs(earlier_area - (persistent_area + removed_area)) < 1e-6
    id2_ok = abs(later_area - (persistent_area + new_area)) < 1e-6
    id3_ok = abs(net_area - (new_area - removed_area)) < 1e-6

    return {
        f"{prefix_label}_valid_pixels": valid_px,
        f"{prefix_label}_invalid_pixels": invalid_px,
        f"{prefix_label}_common_valid_area_m2": round(common_area, 4),
        f"{prefix_label}_earlier_area_m2": round(earlier_area, 4),
        f"{prefix_label}_later_area_m2": round(later_area, 4),
        f"{prefix_label}_new_area_m2": round(new_area, 4),
        f"{prefix_label}_persistent_area_m2": round(persistent_area, 4),
        f"{prefix_label}_removed_area_m2": round(removed_area, 4),
        f"{prefix_label}_net_change_m2": round(net_area, 4),
        f"{prefix_label}_no_class_pixels": no_cls_px,
        f"{prefix_label}_earlier_pct": round(100.0 * earlier_px / valid_px, 4) if valid_px else 0.0,
        f"{prefix_label}_later_pct": round(100.0 * later_px / valid_px, 4) if valid_px else 0.0,
        f"{prefix_label}_annualized_net_change_m2_yr": round(net_area / interval_years, 4) if interval_years > 0 else None,
        f"{prefix_label}_conservation_ok": bool(id1_ok and id2_ok and id3_ok),
    }


def _overlay_mask(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    color = np.zeros_like(rgb)
    color[mask == 1] = [0, 140, 255]
    color[mask == 2] = [255, 65, 54]
    fg = (mask > 0)[:, :, None]
    return np.where(fg, (0.55 * rgb + 0.45 * color).astype(np.uint8), rgb)


def _render_change_map(mask_a: np.ndarray, mask_b: np.ndarray, common_valid: np.ndarray, class_id: int = 2) -> np.ndarray:
    """Consistent change colors: Red=new, Yellow=persistent, Blue=removed, Grey=no waste, Black=invalid."""
    h, w = mask_a.shape
    vis = np.full((h, w, 3), 180, dtype=np.uint8)  # Grey: no waste
    a_cls = mask_a == class_id
    b_cls = mask_b == class_id
    vis[~a_cls & b_cls] = [220, 40, 40]     # Red: newly visible
    vis[a_cls & b_cls] = [245, 210, 40]     # Yellow: persistent
    vis[a_cls & ~b_cls] = [40, 100, 230]    # Blue: no longer visible
    vis[~common_valid] = [0, 0, 0]          # Black: invalid
    return vis


def save_change_comparison_panel(
    arrays: dict[str, Any],
    title_lines: list[str],
    out_path: Path,
) -> None:
    """Save 6-panel native-resolution historical comparison (RGB A, RGB B, Overlay A, Overlay B, Change Map, Valid Mask)."""
    rgb_a, rgb_b = arrays["rgb_a"], arrays["rgb_b"]
    mask_a, mask_b = arrays["mask_a"], arrays["mask_b"]
    common_valid = arrays["common_valid"]
    h, w, _ = rgb_a.shape

    ov_a = _overlay_mask(rgb_a, mask_a)
    ov_b = _overlay_mask(rgb_b, mask_b)
    chg = _render_change_map(mask_a, mask_b, common_valid, class_id=2)
    val_vis = np.where(common_valid[:, :, None], np.uint8(230), np.uint8(20))
    val_rgb = np.repeat(val_vis, 3, axis=2)

    header_h = 56
    canvas = Image.new("RGB", (w * 3, h * 2 + header_h), (245, 245, 245))
    canvas.paste(Image.fromarray(rgb_a), (0, header_h))
    canvas.paste(Image.fromarray(rgb_b), (w, header_h))
    canvas.paste(Image.fromarray(chg), (w * 2, header_h))
    canvas.paste(Image.fromarray(ov_a), (0, header_h + h))
    canvas.paste(Image.fromarray(ov_b), (w, header_h + h))
    canvas.paste(Image.fromarray(val_rgb), (w * 2, header_h + h))

    draw = ImageDraw.Draw(canvas)
    y_pos = 6
    for line in title_lines[:3]:
        draw.text((8, y_pos), line, fill=(20, 20, 20))
        y_pos += 16

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_reference_change_analysis(
    pair_df: pd.DataFrame,
    workspace_root: Path,
    comparisons_dir: Path,
) -> tuple[pd.DataFrame, list[str]]:
    """Compute annotation-derived reference waste & leachate changes for all eligible temporal pairs."""
    eligible = pair_df[
        pair_df["pair_classification"].isin(["exact_grid_aligned", "overlapping_requires_resampling"])
        & pair_df["earlier_audit_status"].isin(["valid_foreground_annotation", "valid_background_only"])
        & pair_df["later_audit_status"].isin(["valid_foreground_annotation", "valid_background_only"])
    ].copy()

    rows = []
    for row in eligible.itertuples(index=False):
        ea_tif = workspace_root / row.earlier_rel_path
        la_tif = workspace_root / row.later_rel_path
        ea_lbl = (
            (workspace_root / row.earlier_label_rel_path)
            if isinstance(row.earlier_label_rel_path, str) and row.earlier_label_rel_path
            else None
        )
        la_lbl = (
            (workspace_root / row.later_label_rel_path)
            if isinstance(row.later_label_rel_path, str) and row.later_label_rel_path
            else None
        )
        req_resamp = row.pair_classification == "overlapping_requires_resampling"

        # Fast path: both background-only and no transparent pixels? Still read masks if foreground, or fast compute if both bg
        if (
            not req_resamp
            and row.earlier_audit_status == "valid_background_only"
            and row.later_audit_status == "valid_background_only"
            and row.earlier_waste_pixels == 0
            and row.later_waste_pixels == 0
        ):
            # Approximate pixel area from intersection_area_m2 / (512*512)
            px_area = float(row.intersection_area_m2) / (512.0 * 512.0)
            w_metrics = compute_class_change_metrics(
                np.zeros((512, 512), dtype=np.uint8),
                np.zeros((512, 512), dtype=np.uint8),
                np.ones((512, 512), dtype=bool),
                2,
                px_area,
                int(row.observation_interval_years),
                "waste",
            )
            l_metrics = compute_class_change_metrics(
                np.zeros((512, 512), dtype=np.uint8),
                np.zeros((512, 512), dtype=np.uint8),
                np.ones((512, 512), dtype=bool),
                1,
                px_area,
                int(row.observation_interval_years),
                "leachate",
            )
        else:
            arrays = read_aligned_pair_arrays(ea_tif, la_tif, ea_lbl, la_lbl, requires_resampling=req_resamp)
            h, w = arrays["mask_a"].shape
            px_area = float(row.intersection_area_m2) / float(h * w)
            w_metrics = compute_class_change_metrics(
                arrays["mask_a"],
                arrays["mask_b"],
                arrays["common_valid"],
                2,
                px_area,
                int(row.observation_interval_years),
                "waste",
            )
            l_metrics = compute_class_change_metrics(
                arrays["mask_a"],
                arrays["mask_b"],
                arrays["common_valid"],
                1,
                px_area,
                int(row.observation_interval_years),
                "leachate",
            )

        rows.append(
            {
                "pair_id": row.pair_id,
                "earlier_year": int(row.earlier_year),
                "later_year": int(row.later_year),
                "observation_interval_years": int(row.observation_interval_years),
                "physical_site_id": row.physical_site_id,
                "leakage_group_id": row.leakage_group_id,
                "measurement_type": "annotation_derived_reference_change",
                **w_metrics,
                **l_metrics,
            }
        )

    chg_df = pd.DataFrame(rows)
    if chg_df.empty:
        return chg_df, []

    # Generate >= 18 representative comparison panels across categories
    merged = chg_df.merge(
        eligible[["pair_id", "earlier_rel_path", "later_rel_path", "earlier_label_rel_path", "later_label_rel_path", "pair_classification"]],
        on="pair_id",
        how="left",
    )
    selected: list[tuple[str, Any]] = []
    seen_ids: set[str] = set()

    def _pick(sub: pd.DataFrame, cat: str, limit: int) -> None:
        for r in sub.head(limit).itertuples(index=False):
            if r.pair_id not in seen_ids:
                seen_ids.add(r.pair_id)
                selected.append((cat, r))

    _pick(merged[(merged["waste_earlier_area_m2"] > 0) & (merged["waste_net_change_m2"] > 50)].sort_values("waste_net_change_m2", ascending=False), "waste_expansion", 4)
    _pick(merged[(merged["waste_later_area_m2"] > 0) & (merged["waste_net_change_m2"] < -50)].sort_values("waste_net_change_m2", ascending=True), "waste_reduction", 4)
    _pick(merged[(merged["waste_persistent_area_m2"] > 100) & (merged["waste_new_area_m2"] < 20) & (merged["waste_removed_area_m2"] < 20)].sort_values("waste_persistent_area_m2", ascending=False), "persistent_waste", 4)
    _pick(merged[(merged["waste_earlier_area_m2"] == 0) & (merged["waste_later_area_m2"] > 50)].sort_values("waste_new_area_m2", ascending=False), "waste_appearance", 4)
    _pick(merged[(merged["waste_earlier_area_m2"] > 50) & (merged["waste_later_area_m2"] == 0)].sort_values("waste_removed_area_m2", ascending=False), "waste_disappearance", 4)
    _pick(merged[(merged["waste_earlier_area_m2"] == 0) & (merged["waste_later_area_m2"] == 0) & (merged["leachate_earlier_area_m2"] == 0)], "no_foreground_change", 3)

    panel_paths: list[str] = []
    for cat, r in selected:
        ea_tif = workspace_root / r.earlier_rel_path
        la_tif = workspace_root / r.later_rel_path
        ea_lbl = (workspace_root / r.earlier_label_rel_path) if isinstance(r.earlier_label_rel_path, str) and r.earlier_label_rel_path else None
        la_lbl = (workspace_root / r.later_label_rel_path) if isinstance(r.later_label_rel_path, str) and r.later_label_rel_path else None
        arrays = read_aligned_pair_arrays(ea_tif, la_tif, ea_lbl, la_lbl, requires_resampling=(r.pair_classification == "overlapping_requires_resampling"))
        lines = [
            f"[{cat}] {r.pair_id} ({r.earlier_year}->{r.later_year}) | Site: {r.physical_site_id}",
            f"Common area: {r.waste_common_valid_area_m2:.1f} m2 | Earlier waste: {r.waste_earlier_area_m2:.1f} m2 -> Later: {r.waste_later_area_m2:.1f} m2",
            f"New(Red): {r.waste_new_area_m2:.1f} m2 | Persistent(Yellow): {r.waste_persistent_area_m2:.1f} m2 | Removed(Blue): {r.waste_removed_area_m2:.1f} m2",
        ]
        out_p = comparisons_dir / f"{cat}_{r.pair_id}.png"
        save_change_comparison_panel(arrays, lines, out_p)
        panel_paths.append(out_p.relative_to(workspace_root).as_posix())

    return chg_df, panel_paths
