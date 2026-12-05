"""Complete temporal correspondence audit and nonmatching footprint discovery."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd
from shapely.geometry import box

from geospatial.indexing.raster_metadata import compute_footprint_overlap
from geospatial.indexing.spatial_index import SpatialFootprintIndex


def classify_temporal_pair(
    row_a: Any,
    row_b: Any,
    overlap: dict[str, float],
    tolerances: dict[str, Any],
    suspected_reused_prefixes: set[str] | None = None,
) -> dict[str, Any]:
    """Classify a temporal image pair according to geometric compatibility and tolerances."""
    suspected = suspected_reused_prefixes or set()
    is_reused = (row_a.prefix in suspected) or (row_b.prefix in suspected)

    crs_compat = (row_a.crs == row_b.crs) and bool(row_a.crs)
    dim_compat = (
        int(row_a.width) == int(row_b.width) and int(row_a.height) == int(row_b.height)
    )

    scale_tol = float(tolerances.get("affine_scale_abs_tol", 1e-12))
    orig_tol = float(tolerances.get("affine_origin_abs_tol", 1e-9))
    rot_tol = float(tolerances.get("affine_rotation_abs_tol", 1e-12))
    rel_px_tol = float(tolerances.get("pixel_spacing_rel_tol", 0.01))
    min_exact_iou = float(tolerances.get("min_exact_iou", 0.999))
    min_partial_iou = float(tolerances.get("min_partial_iou", 0.01))

    affine_compat = (
        abs(float(row_a.transform_a) - float(row_b.transform_a)) <= scale_tol
        and abs(float(row_a.transform_e) - float(row_b.transform_e)) <= scale_tol
        and abs(float(row_a.transform_b) - float(row_b.transform_b)) <= rot_tol
        and abs(float(row_a.transform_d) - float(row_b.transform_d)) <= rot_tol
        and abs(float(row_a.transform_c) - float(row_b.transform_c)) <= orig_tol
        and abs(float(row_a.transform_f) - float(row_b.transform_f)) <= orig_tol
    )

    sx_a, sx_b = float(row_a.pixel_spacing_x_m), float(row_b.pixel_spacing_x_m)
    sy_a, sy_b = float(row_a.pixel_spacing_y_m), float(row_b.pixel_spacing_y_m)
    px_spacing_compat = (
        abs(sx_a - sx_b) <= rel_px_tol * max(sx_a, sx_b, 1e-9)
        and abs(sy_a - sy_b) <= rel_px_tol * max(sy_a, sy_b, 1e-9)
    )

    iou = overlap["iou"]
    if not (bool(row_a.readable) and bool(row_b.readable) and crs_compat):
        pair_status = "invalid_or_unresolved"
        grid_status = "incompatible"
    elif is_reused:
        pair_status = "suspected_reused_imagery"
        grid_status = "exact_grid_aligned" if (affine_compat and dim_compat and iou >= min_exact_iou) else "resampling_required"
    elif iou <= 0.0:
        pair_status = "geographically_inconsistent"
        grid_status = "disjoint"
    elif affine_compat and dim_compat and iou >= min_exact_iou:
        pair_status = "exact_grid_aligned"
        grid_status = "exact_grid_aligned"
    elif iou >= min_exact_iou:
        pair_status = "overlapping_requires_resampling"
        grid_status = "resampling_required"
    elif iou >= min_partial_iou:
        pair_status = "partial_overlap"
        grid_status = "partial_overlap"
    else:
        pair_status = "geographically_inconsistent"
        grid_status = "negligible_overlap"

    return {
        "crs_compatible": bool(crs_compat),
        "affine_compatible": bool(affine_compat),
        "dimension_compatible": bool(dim_compat),
        "pixel_spacing_compatible": bool(px_spacing_compat),
        "grid_alignment_status": grid_status,
        "pair_classification": pair_status,
    }


def audit_all_temporal_keys(
    manifest_df: pd.DataFrame,
    tolerances: dict[str, Any],
    suspected_reused_prefixes: set[str] | None = None,
) -> pd.DataFrame:
    """Audit all matching (landfill_id, polygon_id, tile_id) keys across different years."""
    groups: dict[tuple[str, str, str], list[Any]] = defaultdict(list)
    for row in manifest_df.itertuples(index=False):
        if row.landfill_id and row.polygon_id and row.tile_id:
            groups[(str(row.landfill_id), str(row.polygon_id), str(row.tile_id))].append(row)

    pair_rows: list[dict[str, Any]] = []
    for key in sorted(groups.keys()):
        rows_k = sorted(groups[key], key=lambda r: int(r.year))
        if len({int(r.year) for r in rows_k}) < 2:
            continue
        for i in range(len(rows_k)):
            for j in range(i + 1, len(rows_k)):
                ra, rb = rows_k[i], rows_k[j]
                if int(ra.year) == int(rb.year):
                    continue
                poly_a = box(float(ra.lon_min), float(ra.lat_min), float(ra.lon_max), float(ra.lat_max))
                poly_b = box(float(rb.lon_min), float(rb.lat_min), float(rb.lon_max), float(rb.lat_max))
                ov = compute_footprint_overlap(poly_a, poly_b)
                union_area = max(float(ra.area_m2) + float(rb.area_m2) - ov["intersection_area_m2"], 0.0)
                cls_info = classify_temporal_pair(ra, rb, ov, tolerances, suspected_reused_prefixes)

                pair_rows.append(
                    {
                        "pair_id": f"{ra.prefix}__{rb.prefix}",
                        "earlier_prefix": ra.prefix,
                        "later_prefix": rb.prefix,
                        "earlier_rel_path": ra.image_rel_path,
                        "later_rel_path": rb.image_rel_path,
                        "earlier_label_rel_path": ra.label_mask_rel_path,
                        "later_label_rel_path": rb.label_mask_rel_path,
                        "earlier_audit_status": ra.audit_status,
                        "later_audit_status": rb.audit_status,
                        "earlier_year": int(ra.year),
                        "later_year": int(rb.year),
                        "observation_interval_years": int(rb.year) - int(ra.year),
                        "landfill_id": key[0],
                        "polygon_id": key[1],
                        "tile_id": key[2],
                        "physical_site_id": ra.physical_site_id,
                        "leakage_group_id": ra.leakage_group_id,
                        "intersection_area_m2": round(ov["intersection_area_m2"], 4),
                        "union_area_m2": round(union_area, 4),
                        "footprint_iou": round(ov["iou"], 6),
                        "earlier_coverage_fraction": round(ov["frac_a"], 6),
                        "later_coverage_fraction": round(ov["frac_b"], 6),
                        "earlier_pixel_spacing_x_m": float(ra.pixel_spacing_x_m),
                        "later_pixel_spacing_x_m": float(rb.pixel_spacing_x_m),
                        "earlier_waste_pixels": int(ra.valid_waste_pixels),
                        "later_waste_pixels": int(rb.valid_waste_pixels),
                        "earlier_leachate_pixels": int(ra.valid_leachate_pixels),
                        "later_leachate_pixels": int(rb.valid_leachate_pixels),
                        **cls_info,
                    }
                )

    return pd.DataFrame(pair_rows)


def discover_nonmatching_temporal_overlaps(
    manifest_df: pd.DataFrame,
    spatial_index: SpatialFootprintIndex,
) -> dict[str, Any]:
    """Identify cross-year overlapping footprints whose (landfill_id, polygon_id, tile_id) keys differ."""
    n = len(manifest_df)
    years = manifest_df["year"].to_numpy(dtype=int)
    keys = [
        (str(r.landfill_id), str(r.polygon_id), str(r.tile_id))
        for r in manifest_df.itertuples(index=False)
    ]

    total_cross_year = 0
    nonmatching_cross_year = 0
    deg_counts: dict[int, int] = defaultdict(int)
    exact_1to1_nonmatching = 0

    for i in range(n):
        cands = spatial_index.query_box(spatial_index.geoms[i])
        for j in cands:
            if j <= i or years[i] == years[j]:
                continue
            inter = spatial_index.geoms[i].intersection(spatial_index.geoms[j])
            if inter.is_empty or inter.area <= 0:
                continue
            total_cross_year += 1
            if keys[i] != keys[j]:
                nonmatching_cross_year += 1
                deg_counts[i] += 1
                deg_counts[j] += 1

    for i, c in deg_counts.items():
        if c == 1:
            exact_1to1_nonmatching += 1

    return {
        "total_cross_year_overlapping_pairs": int(total_cross_year),
        "nonmatching_key_cross_year_pairs": int(nonmatching_cross_year),
        "images_with_nonmatching_cross_year_overlap": int(len(deg_counts)),
        "degree_1_nonmatching_images": int(exact_1to1_nonmatching),
        "one_to_many_or_many_to_many_images": int(len(deg_counts) - exact_1to1_nonmatching),
    }
