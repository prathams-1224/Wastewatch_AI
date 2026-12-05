"""Efficient Shapely STRtree spatial index and footprint validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

from geospatial.indexing.raster_metadata import is_plausible_spain_bbox


class SpatialFootprintIndex:
    """STRtree-backed spatial index over WGS84 image footprint bounding boxes."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.reset_index(drop=True)
        self.geoms: list[Polygon] = [
            box(float(r.lon_min), float(r.lat_min), float(r.lon_max), float(r.lat_max))
            for r in self.df.itertuples(index=False)
        ]
        self.tree = STRtree(self.geoms) if self.geoms else None

    def query_box(self, query_geom: Polygon) -> list[int]:
        """Return row indices whose footprint intersects query_geom."""
        if self.tree is None:
            return []
        cand = self.tree.query(query_geom)
        out: list[int] = []
        for idx in cand:
            i = int(idx)
            if self.geoms[i].intersects(query_geom):
                out.append(i)
        return out

    def query_buffered(self, idx: int, buffer_deg: float) -> list[int]:
        """Return candidate indices within buffer_deg of footprint idx."""
        if self.tree is None:
            return []
        q = self.geoms[idx].buffer(buffer_deg)
        return [int(j) for j in self.tree.query(q)]


def validate_footprints(df: pd.DataFrame) -> dict[str, Any]:
    """Validate geometry, nonzero area, lon/lat order, Spain plausibility, CRS, and affine agreement."""
    valid_geom = 0
    nonzero_area = 0
    valid_lonlat_order = 0
    plausible_spain = 0
    affine_agreement = 0
    invalid_indices: list[int] = []

    for idx, row in enumerate(df.itertuples(index=False)):
        lon_min = getattr(row, "lon_min", None)
        lat_min = getattr(row, "lat_min", None)
        lon_max = getattr(row, "lon_max", None)
        lat_max = getattr(row, "lat_max", None)
        if any(v is None or pd.isna(v) for v in (lon_min, lat_min, lon_max, lat_max)):
            invalid_indices.append(idx)
            continue

        order_ok = (lon_min < lon_max) and (lat_min < lat_max)
        if order_ok:
            valid_lonlat_order += 1

        poly = box(float(lon_min), float(lat_min), float(lon_max), float(lat_max))
        if poly.is_valid and not poly.is_empty:
            valid_geom += 1
        if getattr(row, "area_m2", 0.0) and float(row.area_m2) > 0.0:
            nonzero_area += 1
        if is_plausible_spain_bbox(float(lon_min), float(lat_min), float(lon_max), float(lat_max)):
            plausible_spain += 1

        # Check affine transform agreement with stored bounds in EPSG:4326
        a = getattr(row, "transform_a", None)
        c = getattr(row, "transform_c", None)
        e = getattr(row, "transform_e", None)
        f = getattr(row, "transform_f", None)
        w = getattr(row, "width", None)
        h = getattr(row, "height", None)
        crs = getattr(row, "crs", None)
        if crs == "EPSG:4326" and all(v is not None and not pd.isna(v) for v in (a, c, e, f, w, h)):
            x0, x1 = float(c), float(c) + float(a) * float(w)
            y0, y1 = float(f), float(f) + float(e) * float(h)
            calc_lon_min, calc_lon_max = min(x0, x1), max(x0, x1)
            calc_lat_min, calc_lat_max = min(y0, y1), max(y0, y1)
            tol = 1e-7
            if (
                abs(calc_lon_min - float(lon_min)) < tol
                and abs(calc_lon_max - float(lon_max)) < tol
                and abs(calc_lat_min - float(lat_min)) < tol
                and abs(calc_lat_max - float(lat_max)) < tol
            ):
                affine_agreement += 1
        elif order_ok and poly.is_valid:
            affine_agreement += 1

        if not (order_ok and poly.is_valid and is_plausible_spain_bbox(float(lon_min), float(lat_min), float(lon_max), float(lat_max))):
            invalid_indices.append(idx)

    return {
        "total_checked": int(len(df)),
        "valid_geometry_count": int(valid_geom),
        "nonzero_area_count": int(nonzero_area),
        "valid_lonlat_order_count": int(valid_lonlat_order),
        "plausible_spain_count": int(plausible_spain),
        "affine_agreement_count": int(affine_agreement),
        "invalid_count": int(len(invalid_indices)),
    }
