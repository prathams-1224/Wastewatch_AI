"""Geospatial raster metadata, footprint, pixel spacing, and overlap utilities."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import rasterio
from shapely.geometry import Polygon, box
from shapely.ops import transform as shapely_transform


FILENAME_REGEX = re.compile(
    r"^(?P<year>\d{4})_landfill_(?P<landfill_id>[^_]+)_polygon_(?P<polygon_id>[^_]+)_tile_(?P<tile_id>[^.]+)\.tif$"
)

# Spain bounding box including Canary Islands (lon [-19.0, 5.0], lat [27.0, 44.5])
SPAIN_LON_MIN = -19.0
SPAIN_LON_MAX = 5.0
SPAIN_LAT_MIN = 27.0
SPAIN_LAT_MAX = 44.5

WGS84_GEOD = pyproj.Geod(ellps="WGS84")


@dataclass(frozen=True)
class ParsedFilename:
    """Parsed components of a WastePNOA TIFF filename."""

    year: int
    landfill_id: str
    polygon_id: str
    tile_id: str
    prefix: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_wastepnoa_filename(filename: str) -> ParsedFilename | None:
    """Parse a WastePNOA TIFF filename, preserving original ID strings.

    Returns None if the filename does not match the expected convention.
    """
    name = Path(filename).name
    match = FILENAME_REGEX.match(name)
    if not match:
        return None
    return ParsedFilename(
        year=int(match.group("year")),
        landfill_id=match.group("landfill_id"),
        polygon_id=match.group("polygon_id"),
        tile_id=match.group("tile_id"),
        prefix=name[:-4],
    )


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def is_plausible_spain_bbox(lon_min: float, lat_min: float, lon_max: float, lat_max: float) -> bool:
    """Check whether WGS84 bounding box falls within Spain (including Canary Islands)."""
    if not all(math.isfinite(v) for v in (lon_min, lat_min, lon_max, lat_max)):
        return False
    if lon_min > lon_max or lat_min > lat_max:
        return False
    return (
        lon_min >= SPAIN_LON_MIN
        and lon_max <= SPAIN_LON_MAX
        and lat_min >= SPAIN_LAT_MIN
        and lat_max <= SPAIN_LAT_MAX
    )


def _transform_polygon_to_wgs84(poly: Polygon, src_crs_str: str) -> Polygon:
    """Transform a Shapely polygon from src_crs_str to EPSG:4326."""
    src_crs = pyproj.CRS.from_user_input(src_crs_str)
    dst_crs = pyproj.CRS.from_epsg(4326)
    if src_crs == dst_crs:
        return poly
    transformer = pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    return shapely_transform(transformer.transform, poly)


def compute_physical_pixel_spacing_m(
    transform: rasterio.Affine,
    crs_str: str,
    width: int,
    height: int,
) -> tuple[float | None, float | None]:
    """Compute approximate horizontal and vertical pixel spacing in metres at raster center.

    Uses WGS84 geodesic distances rather than assuming square degrees or equal x/y spacing.
    """
    if not crs_str:
        return None, None
    src_crs = pyproj.CRS.from_user_input(crs_str)
    dst_crs = pyproj.CRS.from_epsg(4326)
    transformer = (
        None
        if src_crs == dst_crs
        else pyproj.Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    )

    cx_px = width / 2.0
    cy_px = height / 2.0
    x0, y0 = transform @ (cx_px, cy_px)
    x_dx, y_dx = transform @ (cx_px + 1.0, cy_px)
    x_dy, y_dy = transform @ (cx_px, cy_px + 1.0)

    if transformer is not None:
        lon0, lat0 = transformer.transform(x0, y0)
        lon_dx, lat_dx = transformer.transform(x_dx, y_dx)
        lon_dy, lat_dy = transformer.transform(x_dy, y_dy)
    else:
        lon0, lat0 = x0, y0
        lon_dx, lat_dx = x_dx, y_dx
        lon_dy, lat_dy = x_dy, y_dy

    if not all(
        math.isfinite(v) for v in (lon0, lat0, lon_dx, lat_dx, lon_dy, lat_dy)
    ):
        return None, None

    _, _, spacing_x_m = WGS84_GEOD.inv(lon0, lat0, lon_dx, lat_dx)
    _, _, spacing_y_m = WGS84_GEOD.inv(lon0, lat0, lon_dy, lat_dy)
    return float(abs(spacing_x_m)), float(abs(spacing_y_m))


def compute_geodesic_area_m2(poly_4326: Polygon) -> float:
    """Compute geodesic area in square metres for an EPSG:4326 polygon."""
    area, _ = WGS84_GEOD.geometry_area_perimeter(poly_4326)
    return float(abs(area))


def compute_footprint_overlap(poly_a_4326: Polygon, poly_b_4326: Polygon) -> dict[str, float]:
    """Compute geodesic intersection area (m2), IoU, and overlap fractions between two EPSG:4326 polygons."""
    if not poly_a_4326.is_valid or not poly_b_4326.is_valid:
        return {"intersection_area_m2": 0.0, "iou": 0.0, "frac_a": 0.0, "frac_b": 0.0}
    inter = poly_a_4326.intersection(poly_b_4326)
    if inter.is_empty:
        return {"intersection_area_m2": 0.0, "iou": 0.0, "frac_a": 0.0, "frac_b": 0.0}

    area_a = compute_geodesic_area_m2(poly_a_4326)
    area_b = compute_geodesic_area_m2(poly_b_4326)
    inter_area = 0.0
    if inter.geom_type == "Polygon":
        inter_area = compute_geodesic_area_m2(inter)
    elif inter.geom_type in ("MultiPolygon", "GeometryCollection"):
        inter_area = sum(
            compute_geodesic_area_m2(g)
            for g in inter.geoms
            if g.geom_type == "Polygon"
        )

    union_area = area_a + area_b - inter_area
    iou = inter_area / union_area if union_area > 0 else 0.0
    frac_a = inter_area / area_a if area_a > 0 else 0.0
    frac_b = inter_area / area_b if area_b > 0 else 0.0
    return {
        "intersection_area_m2": float(inter_area),
        "iou": float(iou),
        "frac_a": float(frac_a),
        "frac_b": float(frac_b),
    }


def inspect_raster_metadata(tif_path: Path, decode_pixels: bool = True) -> dict[str, Any]:
    """Inspect a GeoTIFF using Rasterio, optionally decoding pixels to verify integrity.

    Does not retain decoded pixel arrays in memory.
    """
    result: dict[str, Any] = {
        "readable": False,
        "error": None,
        "width": None,
        "height": None,
        "band_count": None,
        "colorinterp": None,
        "dtype": None,
        "crs": None,
        "has_transform": False,
        "transform_a": None,
        "transform_b": None,
        "transform_c": None,
        "transform_d": None,
        "transform_e": None,
        "transform_f": None,
        "bounds_left": None,
        "bounds_bottom": None,
        "bounds_right": None,
        "bounds_top": None,
        "nodata": None,
        "compression": None,
        "has_alpha": False,
        "valid_pixel_count": None,
        "invalid_pixel_count": None,
        "non_finite_count": 0,
        "rgb_sha256": None,
        "native_pixel_spacing_x": None,
        "native_pixel_spacing_y": None,
        "pixel_spacing_x_m": None,
        "pixel_spacing_y_m": None,
        "lon_min": None,
        "lat_min": None,
        "lon_max": None,
        "lat_max": None,
        "center_lon": None,
        "center_lat": None,
        "area_m2": None,
        "plausible_spain": False,
    }

    try:
        with rasterio.open(tif_path) as src:
            result["width"] = int(src.width)
            result["height"] = int(src.height)
            result["band_count"] = int(src.count)
            result["colorinterp"] = ",".join(ci.name for ci in src.colorinterp)
            result["dtype"] = ",".join(str(dt) for dt in src.dtypes)
            result["crs"] = src.crs.to_string() if src.crs is not None else None
            result["nodata"] = float(src.nodata) if src.nodata is not None else None
            result["compression"] = str(src.compression.name) if src.compression else "none"

            t = src.transform
            is_identity = t == rasterio.Affine.identity()
            result["has_transform"] = not is_identity
            result["transform_a"] = float(t.a)
            result["transform_b"] = float(t.b)
            result["transform_c"] = float(t.c)
            result["transform_d"] = float(t.d)
            result["transform_e"] = float(t.e)
            result["transform_f"] = float(t.f)
            result["native_pixel_spacing_x"] = float(abs(t.a))
            result["native_pixel_spacing_y"] = float(abs(t.e))

            b = src.bounds
            result["bounds_left"] = float(b.left)
            result["bounds_bottom"] = float(b.bottom)
            result["bounds_right"] = float(b.right)
            result["bounds_top"] = float(b.top)

            has_alpha = any(ci == rasterio.enums.ColorInterp.alpha for ci in src.colorinterp) or (
                src.count == 4
            )
            result["has_alpha"] = bool(has_alpha)

            if decode_pixels:
                arr = src.read()
                total_pixels = int(src.width * src.height)

                if np.issubdtype(arr.dtype, np.floating):
                    non_finite_mask = ~np.isfinite(arr).all(axis=0)
                    result["non_finite_count"] = int(non_finite_mask.sum())
                else:
                    non_finite_mask = np.zeros((src.height, src.width), dtype=bool)

                invalid_mask = non_finite_mask.copy()
                if has_alpha and src.count >= 4:
                    invalid_mask |= arr[3] == 0
                if src.nodata is not None:
                    if math.isnan(src.nodata):
                        invalid_mask |= np.isnan(arr[: min(3, src.count)]).any(axis=0)
                    else:
                        invalid_mask |= (arr[: min(3, src.count)] == src.nodata).all(axis=0)

                invalid_count = int(invalid_mask.sum())
                result["invalid_pixel_count"] = invalid_count
                result["valid_pixel_count"] = int(total_pixels - invalid_count)

                rgb_bands = arr[: min(3, src.count)]
                result["rgb_sha256"] = hashlib.sha256(np.ascontiguousarray(rgb_bands).tobytes()).hexdigest()

            if result["crs"] and result["has_transform"]:
                src_poly = box(b.left, b.bottom, b.right, b.top)
                poly_4326 = _transform_polygon_to_wgs84(src_poly, result["crs"])
                minx, miny, maxx, maxy = poly_4326.bounds
                result["lon_min"] = float(minx)
                result["lat_min"] = float(miny)
                result["lon_max"] = float(maxx)
                result["lat_max"] = float(maxy)
                centroid = poly_4326.centroid
                result["center_lon"] = float(centroid.x)
                result["center_lat"] = float(centroid.y)
                result["area_m2"] = compute_geodesic_area_m2(poly_4326)
                result["plausible_spain"] = is_plausible_spain_bbox(minx, miny, maxx, maxy)

                sx_m, sy_m = compute_physical_pixel_spacing_m(
                    t, result["crs"], src.width, src.height
                )
                result["pixel_spacing_x_m"] = sx_m
                result["pixel_spacing_y_m"] = sy_m

            result["readable"] = True
    except Exception as exc:
        result["readable"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"

    return result
