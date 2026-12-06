"""Automated leakage, overlap, and distribution validation for generated splits."""

from __future__ import annotations

from typing import Any

import pandas as pd
from shapely.geometry import box
from shapely.strtree import STRtree


def audit_split_leakage(
    splits: dict[str, pd.DataFrame],
    allow_group_overlap: bool = False,
) -> dict[str, Any]:
    """Audit splits for leakage_group_id, physical_site_id, duplicate_group_id, and footprint overlaps."""
    split_names = list(splits.keys())
    group_sets = {s: set(df["leakage_group_id"].unique()) for s, df in splits.items()}
    site_sets = {s: set(df["physical_site_id"].unique()) for s, df in splits.items()}
    lid_sets = {s: set(df["landfill_id"].unique()) for s, df in splits.items()}
    dup_sets = {
        s: {str(x) for x in df["duplicate_group_id"].dropna().unique() if str(x).strip()}
        for s, df in splits.items()
    }

    cross_group_leaks = []
    cross_site_leaks = []
    cross_lid_leaks = []
    cross_dup_leaks = []
    cross_footprint_overlaps = 0

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            if group_sets[s1] & group_sets[s2]:
                cross_group_leaks.append((s1, s2, len(group_sets[s1] & group_sets[s2])))
            if site_sets[s1] & site_sets[s2]:
                cross_site_leaks.append((s1, s2, len(site_sets[s1] & site_sets[s2])))
            if lid_sets[s1] & lid_sets[s2]:
                cross_lid_leaks.append((s1, s2, len(lid_sets[s1] & lid_sets[s2])))
            if dup_sets[s1] & dup_sets[s2]:
                cross_dup_leaks.append((s1, s2, len(dup_sets[s1] & dup_sets[s2])))

            # Spatial footprint overlap check across splits via STRtree
            df1, df2 = splits[s1], splits[s2]
            if not df1.empty and not df2.empty:
                polys1 = [box(r.lon_min, r.lat_min, r.lon_max, r.lat_max) for r in df1.itertuples(index=False)]
                polys2 = [box(r.lon_min, r.lat_min, r.lon_max, r.lat_max) for r in df2.itertuples(index=False)]
                tree2 = STRtree(polys2)
                for p1 in polys1:
                    for idx2 in tree2.query(p1):
                        inter = p1.intersection(polys2[int(idx2)])
                        if not inter.is_empty and inter.area > 0:
                            cross_footprint_overlaps += 1

    passed = (
        (allow_group_overlap or (len(cross_group_leaks) == 0 and len(cross_site_leaks) == 0))
        and len(cross_dup_leaks) == 0
        and (allow_group_overlap or cross_footprint_overlaps == 0)
    )

    return {
        "leakage_audit_passed": bool(passed),
        "cross_split_leakage_group_leaks": cross_group_leaks,
        "cross_split_physical_site_leaks": cross_site_leaks,
        "cross_split_landfill_id_leaks": cross_lid_leaks,
        "cross_split_duplicate_group_leaks": cross_dup_leaks,
        "cross_split_footprint_overlaps": int(cross_footprint_overlaps),
    }


def compute_split_statistics(splits: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Compute image-level, group-level, and pixel-level class statistics per split."""
    stats: dict[str, Any] = {}
    for name, df in splits.items():
        bg_px = int(df["background_pixel_count"].sum())
        l_px = int(df["leachate_pixel_count"].sum())
        w_px = int(df["waste_pixel_count"].sum())
        denom = bg_px + l_px + w_px
        stats[name] = {
            "total_images": int(len(df)),
            "leakage_groups": int(df["leakage_group_id"].nunique()),
            "physical_sites": int(df["physical_site_id"].nunique()),
            "foreground_images": int(df["has_foreground"].sum()),
            "background_only_images": int((~df["has_foreground"]).sum()),
            "waste_images": int(df["has_waste"].sum()),
            "leachate_images": int(df["has_leachate"].sum()),
            "mixed_foreground_images": int((df["has_waste"] & df["has_leachate"]).sum()),
            "valid_pixels": denom,
            "background_pixels": bg_px,
            "leachate_pixels": l_px,
            "waste_pixels": w_px,
            "background_pct": round(100.0 * bg_px / denom, 4) if denom else 0.0,
            "leachate_pct": round(100.0 * l_px / denom, 4) if denom else 0.0,
            "waste_pct": round(100.0 * w_px / denom, 4) if denom else 0.0,
            "years": {str(int(k)): int(v) for k, v in df["acquisition_year"].value_counts().sort_index().items()},
        }
    return stats
