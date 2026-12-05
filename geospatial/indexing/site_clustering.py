"""Physical geographic site reconstruction, leakage-prevention grouping, and duplicate investigation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import box, mapping

from geospatial.indexing.raster_metadata import WGS84_GEOD
from geospatial.indexing.spatial_index import SpatialFootprintIndex


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def _cluster_by_threshold(
    df: pd.DataFrame,
    spatial_index: SpatialFootprintIndex,
    threshold_m: float,
) -> list[int]:
    """Cluster footprints by overlap or centroid geodesic distance <= threshold_m."""
    n = len(df)
    uf = _UnionFind(n)
    clons = df["center_lon"].to_numpy(dtype=float)
    clats = df["center_lat"].to_numpy(dtype=float)
    # Conservative degree buffer (~85 km per degree at Spain latitudes)
    buf_deg = threshold_m / 80000.0 + 0.002

    for i in range(n):
        cands = spatial_index.query_buffered(i, buf_deg)
        pi = spatial_index.geoms[i]
        for j in cands:
            if j <= i:
                continue
            if uf.find(i) == uf.find(j):
                continue
            pj = spatial_index.geoms[j]
            if pi.intersects(pj):
                uf.union(i, j)
                continue
            _, _, dist_m = WGS84_GEOD.inv(clons[i], clats[i], clons[j], clats[j])
            if abs(dist_m) <= threshold_m:
                uf.union(i, j)

    return [uf.find(i) for i in range(n)]


def _assign_stable_ids(roots: list[int], df: pd.DataFrame, prefix_str: str) -> list[str]:
    """Assign deterministic IDs sorted by (min_lon, min_lat, first_prefix)."""
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, r in enumerate(roots):
        groups[r].append(idx)

    ordered = sorted(
        groups.items(),
        key=lambda kv: (
            float(df.iloc[kv[1]]["lon_min"].min()),
            float(df.iloc[kv[1]]["lat_min"].min()),
            str(df.iloc[kv[1]]["prefix"].min()),
        ),
    )
    root_to_id = {root: f"{prefix_str}_{i + 1:04d}" for i, (root, _) in enumerate(ordered)}
    return [root_to_id[r] for r in roots]


def reconstruct_physical_sites(
    df: pd.DataFrame,
    spatial_index: SpatialFootprintIndex,
    distance_thresholds_m: list[float],
    primary_threshold_m: float = 1500.0,
) -> dict[str, Any]:
    """Reconstruct physical site clusters, compare distance thresholds, and build leakage groups."""
    n = len(df)
    threshold_comparison: list[dict[str, Any]] = []
    primary_roots: list[int] | None = None

    for thresh in distance_thresholds_m:
        roots = _cluster_by_threshold(df, spatial_index, float(thresh))
        if abs(float(thresh) - float(primary_threshold_m)) < 1e-6:
            primary_roots = roots
        groups: dict[int, list[int]] = defaultdict(list)
        for idx, r in enumerate(roots):
            groups[r].append(idx)
        multi_lid = sum(
            1 for idxs in groups.values() if df.iloc[idxs]["landfill_id"].nunique() > 1
        )
        threshold_comparison.append(
            {
                "threshold_m": float(thresh),
                "cluster_count": int(len(groups)),
                "multi_landfill_id_clusters": int(multi_lid),
            }
        )

    if primary_roots is None:
        primary_roots = _cluster_by_threshold(df, spatial_index, float(primary_threshold_m))

    physical_site_ids = _assign_stable_ids(primary_roots, df, "SITE")

    # Conservative leakage-prevention groups: union physical_site_id AND original landfill_id
    lkg_uf = _UnionFind(n)
    site_first: dict[str, int] = {}
    lid_first: dict[str, int] = {}
    for i in range(n):
        sid = physical_site_ids[i]
        if sid in site_first:
            lkg_uf.union(i, site_first[sid])
        else:
            site_first[sid] = i

        lid = str(df.iloc[i]["landfill_id"])
        if lid and lid != "None":
            if lid in lid_first:
                lkg_uf.union(i, lid_first[lid])
            else:
                lid_first[lid] = i

    lkg_roots = [lkg_uf.find(i) for i in range(n)]
    leakage_group_ids = _assign_stable_ids(lkg_roots, df, "LKG")

    out_df = df.copy()
    out_df["physical_site_id"] = physical_site_ids
    out_df["leakage_group_id"] = leakage_group_ids

    # Build physical_site_inventory & GeoJSON
    site_rows = []
    site_features = []
    for sid, grp in out_df.groupby("physical_site_id"):
        lids = sorted({str(x) for x in grp["landfill_id"].dropna().tolist()})
        lkg_ids = sorted({str(x) for x in grp["leakage_group_id"].tolist()})
        years = sorted({int(y) for y in grp["year"].tolist()})
        lon_min, lat_min = float(grp["lon_min"].min()), float(grp["lat_min"].min())
        lon_max, lat_max = float(grp["lon_max"].max()), float(grp["lat_max"].max())
        _, _, diag_m = WGS84_GEOD.inv(lon_min, lat_min, lon_max, lat_max)
        diag_km = abs(diag_m) / 1000.0
        ambiguous = (len(lids) > 1) or (diag_km > 10.0)
        row_dict = {
            "physical_site_id": sid,
            "leakage_group_id": lkg_ids[0],
            "original_landfill_ids": ",".join(lids),
            "landfill_id_count": len(lids),
            "image_count": int(len(grp)),
            "foreground_image_count": int((grp["audit_status"] == "valid_foreground_annotation").sum()),
            "waste_image_count": int((grp["valid_waste_pixels"] > 0).sum()),
            "leachate_image_count": int((grp["valid_leachate_pixels"] > 0).sum()),
            "year_count": len(years),
            "years": ",".join(map(str, years)),
            "lon_min": lon_min,
            "lat_min": lat_min,
            "lon_max": lon_max,
            "lat_max": lat_max,
            "center_lon": float(grp["center_lon"].mean()),
            "center_lat": float(grp["center_lat"].mean()),
            "bbox_diagonal_km": round(diag_km, 3),
            "ambiguous_grouping_flag": bool(ambiguous),
        }
        site_rows.append(row_dict)
        site_features.append(
            {
                "type": "Feature",
                "geometry": mapping(box(lon_min, lat_min, lon_max, lat_max)),
                "properties": row_dict,
            }
        )

    site_inv_df = pd.DataFrame(site_rows).sort_values("physical_site_id").reset_index(drop=True)
    return {
        "manifest_df": out_df,
        "physical_site_inventory_df": site_inv_df,
        "physical_sites_geojson": {"type": "FeatureCollection", "features": site_features},
        "threshold_comparison": threshold_comparison,
        "physical_site_count": int(len(site_inv_df)),
        "leakage_group_count": int(out_df["leakage_group_id"].nunique()),
    }


def investigate_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Investigate exact file SHA256 and decoded RGB SHA256 duplicates."""
    dup_rows = []
    # Group by rgb_sha256 (covers exact file duplicates too)
    rgb_groups = df[df["rgb_sha256"].notna()].groupby("rgb_sha256")
    grp_idx = 0
    cross_year_reused_prefixes: set[str] = set()
    same_year_dup_groups = 0
    cross_year_dup_groups = 0

    for rgb_hash, grp in rgb_groups:
        if len(grp) < 2:
            continue
        grp_idx += 1
        dup_id = f"DUP_{grp_idx:04d}"
        years = sorted({int(y) for y in grp["year"].tolist()})
        file_hashes = grp["file_sha256"].nunique()
        unique_bboxes = grp[["lon_min", "lat_min", "lon_max", "lat_max"]].round(6).drop_duplicates()

        if len(years) == 1:
            scope = "within_single_year"
            same_year_dup_groups += 1
            policy = "deduplicate_within_year_before_training"
        else:
            scope = "across_acquisition_years"
            cross_year_dup_groups += 1
            policy = "suspected_reused_imagery_exclude_from_change_pilot"
            cross_year_reused_prefixes.update(grp["prefix"].tolist())

        pos_scope = "same_footprint" if len(unique_bboxes) == 1 else "different_positions"

        for r in grp.itertuples(index=False):
            dup_rows.append(
                {
                    "duplicate_group_id": dup_id,
                    "prefix": r.prefix,
                    "filename": r.filename,
                    "year": int(r.year),
                    "landfill_id": r.landfill_id,
                    "file_sha256": r.file_sha256,
                    "rgb_sha256": rgb_hash,
                    "identical_file_bytes": bool(file_hashes == 1),
                    "temporal_scope": scope,
                    "position_scope": pos_scope,
                    "audit_status": r.audit_status,
                    "recommended_policy": policy,
                }
            )

    dup_df = pd.DataFrame(dup_rows)
    summary = {
        "duplicate_group_count": int(grp_idx),
        "duplicate_row_count": int(len(dup_df)),
        "within_year_duplicate_groups": int(same_year_dup_groups),
        "cross_year_duplicate_groups": int(cross_year_dup_groups),
        "suspected_reused_prefixes": sorted(cross_year_reused_prefixes),
    }
    return dup_df, summary
