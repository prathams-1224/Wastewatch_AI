"""Unit tests for geospatial/indexing/raster_metadata.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from geospatial.indexing.raster_metadata import (
    compute_footprint_overlap,
    compute_geodesic_area_m2,
    compute_physical_pixel_spacing_m,
    inspect_raster_metadata,
    is_plausible_spain_bbox,
    parse_wastepnoa_filename,
)


def test_filename_parsing_valid_and_invalid() -> None:
    parsed = parse_wastepnoa_filename("2023_landfill_99_polygon_1_tile_0007.tif")
    assert parsed is not None
    assert parsed.year == 2023
    assert parsed.landfill_id == "99"
    assert parsed.polygon_id == "1"
    assert parsed.tile_id == "0007"
    assert parsed.prefix == "2023_landfill_99_polygon_1_tile_0007"

    assert parse_wastepnoa_filename("unexpected_file_name.tif") is None


def test_raster_metadata_alpha_and_nodata(tmp_path: Path) -> None:
    tif_path = tmp_path / "2021_landfill_10_polygon_1_tile_0001.tif"
    transform = from_origin(-3.7038, 40.4168, 0.000002, 0.000002)
    data = np.full((4, 16, 16), 255, dtype=np.uint8)
    data[3, :4, :4] = 0  # 16 transparent pixels

    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=16,
        width=16,
        count=4,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(data)

    meta = inspect_raster_metadata(tif_path, decode_pixels=True)
    assert meta["readable"] is True
    assert meta["width"] == 16
    assert meta["height"] == 16
    assert meta["band_count"] == 4
    assert meta["has_alpha"] is True
    assert meta["invalid_pixel_count"] == 16
    assert meta["valid_pixel_count"] == 240
    assert meta["crs"] == "EPSG:4326"
    assert meta["plausible_spain"] is True
    assert 0.1 < meta["pixel_spacing_x_m"] < 0.5
    assert 0.1 < meta["pixel_spacing_y_m"] < 0.5
    assert meta["area_m2"] > 0


def test_corrupt_raster_handling(tmp_path: Path) -> None:
    bad_tif = tmp_path / "2022_landfill_1_polygon_1_tile_0001.tif"
    bad_tif.write_bytes(b"NOT_A_VALID_TIFF_FILE")
    meta = inspect_raster_metadata(bad_tif, decode_pixels=True)
    assert meta["readable"] is False
    assert meta["error"] is not None


def test_physical_spacing_and_overlap() -> None:
    transform = from_origin(-3.70, 40.42, 0.000005, 0.000005)
    sx, sy = compute_physical_pixel_spacing_m(transform, "EPSG:4326", 512, 512)
    assert sx is not None and sy is not None
    # At 40.4N, 1 deg lon != 1 deg lat, so sx != sy
    assert sx != sy
    assert 0.3 < sx < 0.6
    assert 0.4 < sy < 0.7

    poly_a = box(-3.700, 40.400, -3.699, 40.401)
    poly_b = box(-3.6995, 40.400, -3.6985, 40.401)
    ov = compute_footprint_overlap(poly_a, poly_b)
    assert ov["intersection_area_m2"] > 0
    assert 0.3 < ov["iou"] < 0.35
    assert compute_geodesic_area_m2(poly_a) > 0
    assert is_plausible_spain_bbox(-3.70, 40.40, -3.69, 40.41) is True
    assert is_plausible_spain_bbox(100.0, 10.0, 101.0, 11.0) is False
