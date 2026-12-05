"""Unit tests for Phase 2 geospatial, temporal, mosaic, and regulatory modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from PIL import Image
from rasterio.transform import from_origin
from shapely.geometry import box

from geospatial.indexing.site_clustering import investigate_duplicates, reconstruct_physical_sites
from geospatial.indexing.spatial_index import SpatialFootprintIndex, validate_footprints
from geospatial.mosaicking.pilot_mosaic import mosaic_year_tiles_utm
from geospatial.regulatory.site_matching import classify_regulatory_match, run_regulatory_matching_pilot
from geospatial.temporal.pair_matching import audit_all_temporal_keys, classify_temporal_pair
from geospatial.temporal.reference_change import compute_class_change_metrics, read_aligned_pair_arrays


def _make_row(
    prefix: str,
    year: int,
    lid: str,
    lon_min: float,
    lat_min: float,
    lon_max: float,
    lat_max: float,
    rgb_hash: str = "h1",
    file_hash: str = "f1",
) -> dict:
    w, h = 16, 16
    a = (lon_max - lon_min) / w
    e = -(lat_max - lat_min) / h
    return {
        "filename": f"{prefix}.tif",
        "prefix": prefix,
        "year": year,
        "landfill_id": lid,
        "polygon_id": "1",
        "tile_id": "0001",
        "image_rel_path": f"data/raw/wastepnoa/{year}/{year}/{prefix}.tif",
        "label_mask_rel_path": None,
        "audit_status": "valid_background_only",
        "readable": True,
        "width": w,
        "height": h,
        "crs": "EPSG:4326",
        "transform_a": a,
        "transform_b": 0.0,
        "transform_c": lon_min,
        "transform_d": 0.0,
        "transform_e": e,
        "transform_f": lat_max,
        "lon_min": lon_min,
        "lat_min": lat_min,
        "lon_max": lon_max,
        "lat_max": lat_max,
        "center_lon": (lon_min + lon_max) / 2.0,
        "center_lat": (lat_min + lat_max) / 2.0,
        "area_m2": 10000.0,
        "pixel_spacing_x_m": 0.25,
        "pixel_spacing_y_m": 0.25,
        "valid_waste_pixels": 0,
        "valid_leachate_pixels": 0,
        "file_sha256": file_hash,
        "rgb_sha256": rgb_hash,
    }


def test_spatial_index_clustering_and_duplicates() -> None:
    df = pd.DataFrame(
        [
            _make_row("2018_landfill_1_polygon_1_tile_0001", 2018, "1", -3.700, 40.400, -3.699, 40.401, "dup_rgb", "dup_f"),
            _make_row("2021_landfill_1_polygon_1_tile_0001", 2021, "1", -3.700, 40.400, -3.699, 40.401, "dup_rgb", "dup_f"),
            _make_row("2020_landfill_9_polygon_1_tile_0001", 2020, "9", -3.6995, 40.400, -3.6985, 40.401, "h_other", "f_other"),
            _make_row("2020_landfill_1_polygon_1_tile_0099", 2020, "1", -1.500, 38.000, -1.499, 38.001, "h_far", "f_far"),
        ]
    )
    idx = SpatialFootprintIndex(df)
    assert len(idx.query_box(box(-3.700, 40.400, -3.699, 40.401))) == 3
    val = validate_footprints(df)
    assert val["invalid_count"] == 0
    assert val["affine_agreement_count"] == 4

    res = reconstruct_physical_sites(df, idx, [500.0, 1500.0], 1500.0)
    mdf = res["manifest_df"]
    # First 3 overlap -> same physical site; 4th is far away -> different physical site
    assert mdf.iloc[0]["physical_site_id"] == mdf.iloc[2]["physical_site_id"]
    assert mdf.iloc[3]["physical_site_id"] != mdf.iloc[0]["physical_site_id"]
    # Conservative leakage group merges same landfill_id="1" across far site
    assert mdf.iloc[0]["leakage_group_id"] == mdf.iloc[3]["leakage_group_id"]

    dup_df, dup_sum = investigate_duplicates(mdf)
    assert dup_sum["cross_year_duplicate_groups"] == 1
    assert "2018_landfill_1_polygon_1_tile_0001" in dup_sum["suspected_reused_prefixes"]
    assert len(dup_df) == 2


def test_temporal_pair_classification_and_tolerances() -> None:
    df = pd.DataFrame(
        [
            _make_row("2018_landfill_2_polygon_1_tile_0001", 2018, "2", -3.700, 40.400, -3.699, 40.401, "h1", "f1"),
            _make_row("2021_landfill_2_polygon_1_tile_0001", 2021, "2", -3.700, 40.400, -3.699, 40.401, "h2", "f2"),
        ]
    )
    df["physical_site_id"] = "SITE_0001"
    df["leakage_group_id"] = "LKG_0001"
    tol = {
        "affine_scale_abs_tol": 1e-12,
        "affine_origin_abs_tol": 1e-9,
        "affine_rotation_abs_tol": 1e-12,
        "pixel_spacing_rel_tol": 0.01,
        "min_exact_iou": 0.999,
        "min_partial_iou": 0.01,
    }
    pairs = audit_all_temporal_keys(df, tol)
    assert len(pairs) == 1
    assert pairs.iloc[0]["pair_classification"] == "exact_grid_aligned"
    assert pairs.iloc[0]["observation_interval_years"] == 3

    # Partial overlap classification
    r0 = df.iloc[0]
    r1 = df.iloc[1]
    cls_partial = classify_temporal_pair(r0, r1, {"iou": 0.5}, tol)
    assert cls_partial["pair_classification"] == "partial_overlap"


def test_common_valid_mask_resampling_and_change_identities(tmp_path: Path) -> None:
    t_a = from_origin(-3.70, 40.42, 0.00001, 0.00001)
    t_b = from_origin(-3.70, 40.42, 0.00002, 0.00002)

    tif_a = tmp_path / "a.tif"
    tif_b = tmp_path / "b.tif"
    arr_a = np.full((4, 16, 16), 200, dtype=np.uint8)
    arr_a[3, 0, 0] = 0  # 1 invalid pixel in A
    arr_b = np.full((4, 8, 8), 180, dtype=np.uint8)

    with rasterio.open(tif_a, "w", driver="GTiff", height=16, width=16, count=4, dtype="uint8", crs="EPSG:4326", transform=t_a) as dst:
        dst.write(arr_a)
    with rasterio.open(tif_b, "w", driver="GTiff", height=8, width=8, count=4, dtype="uint8", crs="EPSG:4326", transform=t_b) as dst:
        dst.write(arr_b)

    lbl_a = tmp_path / "a_lbl.png"
    lbl_b = tmp_path / "b_lbl.png"
    ma = np.zeros((16, 16), dtype=np.uint8)
    ma[2:6, 2:6] = 2  # 16 px waste
    mb = np.zeros((8, 8), dtype=np.uint8)
    mb[1:4, 1:4] = 2  # 9 px at 2x scale -> 36 px at 1x scale

    Image.fromarray(ma).save(lbl_a)
    Image.fromarray(mb).save(lbl_b)

    aligned = read_aligned_pair_arrays(tif_a, tif_b, lbl_a, lbl_b, requires_resampling=True)
    # Nearest-neighbor resampling preserves exact class IDs {0, 2}
    assert set(np.unique(aligned["mask_b"]).tolist()).issubset({0, 1, 2})
    assert aligned["common_valid"][0, 0] == False  # noqa: E712

    metrics = compute_class_change_metrics(
        aligned["mask_a"], aligned["mask_b"], aligned["common_valid"], 2, 1.0, 2, "waste"
    )
    assert metrics["waste_conservation_ok"] is True
    assert metrics["waste_invalid_pixels"] == 1


def test_overlap_aware_mosaic_and_conflict_tracking(tmp_path: Path) -> None:
    t1 = from_origin(-3.7000, 40.4200, 0.00001, 0.00001)
    t2 = from_origin(-3.69996, 40.4200, 0.00001, 0.00001)  # overlaps t1 by 4 columns

    for name, tr, cls_val in [("t1", t1, 0), ("t2", t2, 2)]:
        tif_p = tmp_path / f"{name}.tif"
        lbl_p = tmp_path / f"{name}_lbl.png"
        arr = np.full((4, 8, 8), 255, dtype=np.uint8)
        with rasterio.open(tif_p, "w", driver="GTiff", height=8, width=8, count=4, dtype="uint8", crs="EPSG:4326", transform=tr) as dst:
            dst.write(arr)
        Image.fromarray(np.full((8, 8), cls_val, dtype=np.uint8)).save(lbl_p)

    rows = [
        type("Row", (), {"tile_id": "0001", "image_rel_path": "t1.tif", "label_mask_rel_path": "t1_lbl.png"})(),
        type("Row", (), {"tile_id": "0002", "image_rel_path": "t2.tif", "label_mask_rel_path": "t2_lbl.png"})(),
    ]
    dst_crs = "EPSG:4326"
    dst_t = from_origin(-3.7000, 40.4200, 0.00001, 0.00001)
    mos = mosaic_year_tiles_utm(rows, tmp_path, dst_crs, dst_t, 12, 8)
    assert mos["overlap_pixels"] == 32
    assert mos["conflict_pixels"] == 32


def test_regulatory_matching_and_relative_config() -> None:
    assert classify_regulatory_match(has_official_dataset=False) == "unresolved"
    assert classify_regulatory_match(has_official_dataset=True) == "no_matching_record_found"
    assert classify_regulatory_match(True, "Plant A", 50.0, True) == "documented_authorized_activity"
    assert classify_regulatory_match(True, "Site B", 10.0, False, explicit_unauthorized_evidence=True) == "documented_unauthorized_disposal"

    sites = pd.DataFrame(
        [
            {
                "physical_site_id": "SITE_0001",
                "original_landfill_ids": "1",
                "center_lon": -3.7,
                "center_lat": 40.4,
                "years": "2018,2021",
                "year_count": 2,
                "waste_image_count": 5,
            }
        ]
    )
    pilot = run_regulatory_matching_pilot(sites, official_records_df=None, pilot_count=10)
    assert len(pilot) == 1
    assert pilot.iloc[0]["regulatory_status"] == "unresolved"

    geo_cfg = yaml.safe_load(Path("configs/geospatial.yaml").read_text(encoding="utf-8"))
    assert geo_cfg["regulatory"]["local_regulatory_dir"] == "data/raw/regulatory"
