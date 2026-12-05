"""Canonical master sample manifest and deterministic duplicate handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def build_master_sample_manifest(
    inv_df: pd.DataFrame,
    grp_df: pd.DataFrame,
    dup_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build the canonical master sample manifest and excluded samples table.

    Reconciles Phase 1 & Phase 2 metadata and excludes within-year redundant duplicates
    after verifying equivalent labels and geography.
    """
    merged = inv_df.merge(
        grp_df[["prefix", "physical_site_id", "leakage_group_id"]],
        on="prefix",
        how="left",
        validate="one_to_one",
    )

    dup_map: dict[str, str] = {}
    if not dup_df.empty:
        for r in dup_df.itertuples(index=False):
            dup_map[str(r.prefix)] = str(r.duplicate_group_id)

    merged["duplicate_group_id"] = merged["prefix"].map(dup_map)

    # Determine canonical vs excluded within duplicate groups
    excluded_prefixes: dict[str, str] = {}
    dup_audit_notes: list[dict[str, Any]] = []
    if not dup_df.empty:
        for dup_id, dgrp in dup_df.groupby("duplicate_group_id"):
            prefixes = sorted(dgrp["prefix"].tolist())
            sub = merged[merged["prefix"].isin(prefixes)].sort_values("prefix")
            # Check geographic & label equivalence
            same_bbox = len(sub[["lon_min", "lat_min", "lon_max", "lat_max"]].round(6).drop_duplicates()) == 1
            same_labels = (
                sub["valid_waste_pixels"].nunique() == 1
                and sub["valid_leachate_pixels"].nunique() == 1
                and sub["audit_status"].nunique() == 1
            )
            if same_bbox and same_labels and len(dgrp["year"].unique()) == 1:
                canonical = prefixes[0]
                for ex_p in prefixes[1:]:
                    excluded_prefixes[ex_p] = f"within_year_duplicate_of_{canonical}"
                dup_audit_notes.append(
                    {
                        "duplicate_group_id": dup_id,
                        "canonical_sample_id": canonical,
                        "excluded_sample_ids": prefixes[1:],
                        "equivalent_labels_and_geography": True,
                    }
                )
            else:
                for ex_p in prefixes:
                    excluded_prefixes[ex_p] = f"conflicting_duplicate_group_{dup_id}"
                dup_audit_notes.append(
                    {
                        "duplicate_group_id": dup_id,
                        "canonical_sample_id": None,
                        "excluded_sample_ids": prefixes,
                        "equivalent_labels_and_geography": False,
                    }
                )

    rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []

    for r in merged.itertuples(index=False):
        prefix = str(r.prefix)
        eligible = r.audit_status in ("valid_foreground_annotation", "valid_background_only")
        excl_reason = None
        if not eligible:
            excl_reason = f"invalid_audit_status:{r.audit_status}"
        elif prefix in excluded_prefixes:
            eligible = False
            excl_reason = excluded_prefixes[prefix]

        q_flags = []
        if int(r.invalid_pixel_count or 0) > 0:
            q_flags.append("has_transparent_pixels")
        if pd.notna(r.duplicate_group_id):
            q_flags.append(f"duplicate_group:{r.duplicate_group_id}")
        quality_flags = ";".join(q_flags) if q_flags else "clean"

        affine_str = json.dumps(
            [
                float(r.transform_a),
                float(r.transform_b),
                float(r.transform_c),
                float(r.transform_d),
                float(r.transform_e),
                float(r.transform_f),
            ]
        )

        bg_px = int(r.valid_bg_pixels)
        l_px = int(r.valid_leachate_pixels)
        w_px = int(r.valid_waste_pixels)
        fg_frac = float(r.foreground_fraction)

        record = {
            "sample_id": prefix,
            "image_path": str(r.image_rel_path),
            "semantic_mask_path": str(r.label_mask_rel_path) if pd.notna(r.label_mask_rel_path) else "",
            "acquisition_year": int(r.year),
            "landfill_id": str(r.landfill_id),
            "polygon_id": str(r.polygon_id),
            "tile_id": str(r.tile_id),
            "physical_site_id": str(r.physical_site_id),
            "leakage_group_id": str(r.leakage_group_id),
            "duplicate_group_id": str(r.duplicate_group_id) if pd.notna(r.duplicate_group_id) else "",
            "image_width": int(r.width),
            "image_height": int(r.height),
            "CRS": str(r.crs),
            "affine_transform": affine_str,
            "horizontal_pixel_spacing_m": float(r.pixel_spacing_x_m),
            "vertical_pixel_spacing_m": float(r.pixel_spacing_y_m),
            "valid_pixel_count": int(r.valid_pixel_count),
            "invalid_pixel_count": int(r.invalid_pixel_count),
            "background_pixel_count": bg_px,
            "leachate_pixel_count": l_px,
            "waste_pixel_count": w_px,
            "has_waste": bool(w_px > 0),
            "has_leachate": bool(l_px > 0),
            "has_foreground": bool((w_px + l_px) > 0),
            "foreground_fraction": fg_frac,
            "annotation_status": str(r.audit_status),
            "quality_flags": quality_flags,
            "training_eligibility": bool(eligible),
            "exclusion_reason": excl_reason or "",
            "lon_min": float(r.lon_min),
            "lat_min": float(r.lat_min),
            "lon_max": float(r.lon_max),
            "lat_max": float(r.lat_max),
        }
        rows.append(record)
        if not eligible:
            excluded_rows.append(
                {
                    "sample_id": prefix,
                    "image_path": str(r.image_rel_path),
                    "acquisition_year": int(r.year),
                    "landfill_id": str(r.landfill_id),
                    "duplicate_group_id": record["duplicate_group_id"],
                    "exclusion_reason": excl_reason,
                }
            )

    master_df = pd.DataFrame(rows)
    excluded_df = pd.DataFrame(excluded_rows)
    dup_summary = {"duplicate_groups_audited": dup_audit_notes, "excluded_count": len(excluded_df)}
    return master_df, excluded_df, dup_summary
