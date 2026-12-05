"""Preliminary bounded site mosaic pilot with deterministic overlap handling and conflict tracking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyproj
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject

from geospatial.temporal.reference_change import _render_change_map, compute_class_change_metrics
from ml.datasets.wastepnoa import decode_png_array


def _utm_epsg_from_lonlat(lon: float, lat: float) -> str:
    zone = int((lon + 180.0) / 6.0) + 1
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return f"EPSG:{epsg}"


def mosaic_year_tiles_utm(
    tile_rows: list[Any],
    workspace_root: Path,
    dst_crs: str,
    dst_transform: rasterio.Affine,
    dst_width: int,
    dst_height: int,
) -> dict[str, Any]:
    """Mosaic same-year tiles onto a common UTM grid with deterministic ownership and conflict tracking."""
    rgb_mosaic = np.zeros((3, dst_height, dst_width), dtype=np.uint8)
    valid_mosaic = np.zeros((dst_height, dst_width), dtype=bool)
    mask_mosaic = np.zeros((dst_height, dst_width), dtype=np.uint8)
    conflict_mask = np.zeros((dst_height, dst_width), dtype=bool)
    overlap_pixels = 0

    for row in sorted(tile_rows, key=lambda r: str(r.tile_id)):
        tif_p = workspace_root / row.image_rel_path
        lbl_p = (
            (workspace_root / row.label_mask_rel_path)
            if isinstance(row.label_mask_rel_path, str) and row.label_mask_rel_path
            else None
        )
        with rasterio.open(tif_p) as src:
            arr = src.read()
            src_t, src_crs = src.transform, src.crs
            src_valid = (arr[3] > 0) if src.count >= 4 else np.ones((src.height, src.width), dtype=bool)

        if lbl_p is not None and lbl_p.is_file():
            ok, m_arr, _ = decode_png_array(lbl_p)
            src_mask = m_arr.astype(np.uint8) if (ok and m_arr is not None) else np.zeros((src.height, src.width), dtype=np.uint8)
        else:
            src_mask = np.zeros((src.height, src.width), dtype=np.uint8)

        tile_rgb = np.zeros((3, dst_height, dst_width), dtype=np.uint8)
        for b in range(3):
            reproject(
                source=arr[b],
                destination=tile_rgb[b],
                src_transform=src_t,
                src_crs=src_crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
            )

        tile_valid_u8 = np.zeros((dst_height, dst_width), dtype=np.uint8)
        reproject(
            source=src_valid.astype(np.uint8),
            destination=tile_valid_u8,
            src_transform=src_t,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.nearest,
            src_nodata=0,
            dst_nodata=0,
        )
        tile_valid = tile_valid_u8 > 0

        tile_mask = np.zeros((dst_height, dst_width), dtype=np.uint8)
        reproject(
            source=src_mask,
            destination=tile_mask,
            src_transform=src_t,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.nearest,
        )

        # Track overlap and semantic label disagreement without double counting
        both_valid = valid_mosaic & tile_valid
        if both_valid.any():
            overlap_pixels += int(both_valid.sum())
            disagree = both_valid & (mask_mosaic != tile_mask)
            conflict_mask |= disagree

        write_mask = tile_valid & (~valid_mosaic)
        for b in range(3):
            rgb_mosaic[b, write_mask] = tile_rgb[b, write_mask]
        mask_mosaic[write_mask] = tile_mask[write_mask]
        valid_mosaic |= tile_valid

    return {
        "rgb": np.transpose(rgb_mosaic, (1, 2, 0)),
        "mask": mask_mosaic,
        "valid": valid_mosaic,
        "conflict_mask": conflict_mask,
        "overlap_pixels": int(overlap_pixels),
        "conflict_pixels": int(conflict_mask.sum()),
    }


def run_pilot_mosaics(
    manifest_df: pd.DataFrame,
    chg_df: pd.DataFrame,
    workspace_root: Path,
    out_dir: Path,
    max_sites: int = 3,
) -> list[dict[str, Any]]:
    """Build bounded pilot mosaics for up to 3 representative physical sites."""
    if chg_df.empty:
        return []

    site_stats = (
        chg_df.groupby("physical_site_id")
        .agg(
            pair_count=("pair_id", "count"),
            abs_change_sum=("waste_net_change_m2", lambda s: float(np.abs(s).sum())),
        )
        .reset_index()
    )
    candidates = site_stats[(site_stats["pair_count"] >= 2) & (site_stats["abs_change_sum"] > 50.0)].sort_values(
        ["abs_change_sum", "pair_count"], ascending=[False, False]
    )
    chosen_sites = candidates["physical_site_id"].head(max_sites).tolist()

    pilot_summaries: list[dict[str, Any]] = []
    for sid in chosen_sites:
        s_df = manifest_df[manifest_df["physical_site_id"] == sid]
        years = sorted({int(y) for y in s_df["year"].tolist()})
        if len(years) < 2:
            continue
        y1, y2 = years[0], years[-1]
        t1_rows = list(s_df[s_df["year"] == y1].itertuples(index=False))
        t2_rows = list(s_df[s_df["year"] == y2].itertuples(index=False))

        # Common bounding box of both years
        lon_min = max(float(s_df[s_df["year"] == y1]["lon_min"].min()), float(s_df[s_df["year"] == y2]["lon_min"].min()))
        lat_min = max(float(s_df[s_df["year"] == y1]["lat_min"].min()), float(s_df[s_df["year"] == y2]["lat_min"].min()))
        lon_max = min(float(s_df[s_df["year"] == y1]["lon_max"].max()), float(s_df[s_df["year"] == y2]["lon_max"].max()))
        lat_max = min(float(s_df[s_df["year"] == y1]["lat_max"].max()), float(s_df[s_df["year"] == y2]["lat_max"].max()))
        if lon_min >= lon_max or lat_min >= lat_max:
            continue

        clon, clat = (lon_min + lon_max) / 2.0, (lat_min + lat_max) / 2.0
        dst_crs = _utm_epsg_from_lonlat(clon, clat)
        transformer = pyproj.Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
        xmin, ymin = transformer.transform(lon_min, lat_min)
        xmax, ymax = transformer.transform(lon_max, lat_max)

        res_m = float(max(0.25, s_df["pixel_spacing_x_m"].median()))
        dst_w = min(4096, max(64, int(np.ceil((xmax - xmin) / res_m))))
        dst_h = min(4096, max(64, int(np.ceil((ymax - ymin) / res_m))))
        # Recompute exact pixel size if capped
        px_x = (xmax - xmin) / dst_w
        px_y = (ymax - ymin) / dst_h
        dst_transform = from_origin(xmin, ymax, px_x, px_y)

        m1 = mosaic_year_tiles_utm(t1_rows, workspace_root, dst_crs, dst_transform, dst_w, dst_h)
        m2 = mosaic_year_tiles_utm(t2_rows, workspace_root, dst_crs, dst_transform, dst_w, dst_h)
        common_valid = m1["valid"] & m2["valid"]
        chg_map = _render_change_map(m1["mask"], m2["mask"], common_valid, class_id=2)

        site_dir = out_dir / sid
        site_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(m1["rgb"]).save(site_dir / f"{sid}_{y1}_rgb.png")
        Image.fromarray(m2["rgb"]).save(site_dir / f"{sid}_{y2}_rgb.png")
        Image.fromarray(chg_map).save(site_dir / f"{sid}_waste_change_{y1}_{y2}.png")

        metrics = compute_class_change_metrics(
            m1["mask"], m2["mask"], common_valid, 2, px_x * px_y, y2 - y1, "mosaic_waste"
        )
        pilot_summaries.append(
            {
                "physical_site_id": sid,
                "earlier_year": y1,
                "later_year": y2,
                "dst_crs": dst_crs,
                "grid_width": dst_w,
                "grid_height": dst_h,
                "resolution_m": round(px_x, 3),
                "earlier_tile_count": len(t1_rows),
                "later_tile_count": len(t2_rows),
                "earlier_overlap_pixels": m1["overlap_pixels"],
                "earlier_conflict_pixels": m1["conflict_pixels"],
                "later_overlap_pixels": m2["overlap_pixels"],
                "later_conflict_pixels": m2["conflict_pixels"],
                **metrics,
            }
        )

    return pilot_summaries
