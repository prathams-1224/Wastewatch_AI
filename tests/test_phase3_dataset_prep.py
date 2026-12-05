"""Unit tests for Phase 3 dataset preparation, splitting, augmentation, and evaluation metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from PIL import Image
from rasterio.transform import from_origin

from ml.datasets.image_mask_loader import IGNORE_INDEX, load_image_and_mask
from ml.datasets.sample_manifest import build_master_sample_manifest
from ml.datasets.sampling import compare_sampling_strategies, compute_sample_weights
from ml.datasets.split_builder import build_multitemporal_change_set, build_spatial_split, build_temporal_splits
from ml.datasets.split_validation import audit_split_leakage, compute_split_statistics
from ml.evaluation.segmentation_metrics import compute_metrics_from_confusion_matrix, update_confusion_matrix
from ml.preprocessing.augmentation_spec import apply_synchronized_augmentation
from ml.preprocessing.normalization import load_normalization_config, normalize_rgb_image


def test_image_mask_loader_rgb_bg_and_ignore(tmp_path: Path) -> None:
    tif_p = tmp_path / "img.tif"
    arr = np.zeros((4, 16, 16), dtype=np.uint8)
    arr[0] = 10  # R
    arr[1] = 20  # G
    arr[2] = 30  # B
    arr[3] = 255
    arr[3, 0, :3] = 0  # 3 transparent pixels

    with rasterio.open(
        tif_p, "w", driver="GTiff", height=16, width=16, count=4, dtype="uint8", crs="EPSG:4326", transform=from_origin(-3.7, 40.4, 0.0001, 0.0001)
    ) as dst:
        dst.write(arr)

    # Verified background-only sample
    bg = load_image_and_mask("img.tif", None, "valid_background_only", tmp_path, expected_shape=(16, 16))
    assert bg["image"].shape == (16, 16, 3)
    assert bg["image"][5, 5].tolist() == [10, 20, 30]
    assert int((bg["mask"] == IGNORE_INDEX).sum()) == 3
    assert int((bg["mask"] == 0).sum()) == 253

    # Foreground sample
    lbl_p = tmp_path / "lbl.png"
    m = np.zeros((16, 16), dtype=np.uint8)
    m[2:5, 2:5] = 2
    Image.fromarray(m).save(lbl_p)
    fg = load_image_and_mask("img.tif", "lbl.png", "valid_foreground_annotation", tmp_path, expected_shape=(16, 16))
    assert int((fg["mask"] == 2).sum()) == 9
    assert int((fg["mask"] == IGNORE_INDEX).sum()) == 3


def test_master_manifest_duplicate_exclusion() -> None:
    base_row = {
        "image_rel_path": "data/raw/wastepnoa/2018/2018/x.tif",
        "label_mask_rel_path": None,
        "year": 2018,
        "landfill_id": "4",
        "polygon_id": "1",
        "width": 512,
        "height": 512,
        "crs": "EPSG:4326",
        "transform_a": 1e-6,
        "transform_b": 0.0,
        "transform_c": -3.7,
        "transform_d": 0.0,
        "transform_e": -1e-6,
        "transform_f": 40.4,
        "pixel_spacing_x_m": 0.25,
        "pixel_spacing_y_m": 0.25,
        "valid_pixel_count": 262144,
        "invalid_pixel_count": 0,
        "valid_bg_pixels": 262144,
        "valid_leachate_pixels": 0,
        "valid_waste_pixels": 0,
        "foreground_fraction": 0.0,
        "audit_status": "valid_background_only",
        "lon_min": -3.7,
        "lat_min": 40.39,
        "lon_max": -3.69,
        "lat_max": 40.4,
    }
    inv = pd.DataFrame(
        [
            {**base_row, "prefix": "2018_landfill_4_polygon_1_tile_0025", "tile_id": "0025"},
            {**base_row, "prefix": "2018_landfill_4_polygon_1_tile_0026", "tile_id": "0026"},
        ]
    )
    grp = pd.DataFrame(
        [
            {"prefix": "2018_landfill_4_polygon_1_tile_0025", "physical_site_id": "SITE_0001", "leakage_group_id": "LKG_0001"},
            {"prefix": "2018_landfill_4_polygon_1_tile_0026", "physical_site_id": "SITE_0001", "leakage_group_id": "LKG_0001"},
        ]
    )
    dup = pd.DataFrame(
        [
            {"duplicate_group_id": "DUP_0001", "prefix": "2018_landfill_4_polygon_1_tile_0025", "year": 2018},
            {"duplicate_group_id": "DUP_0001", "prefix": "2018_landfill_4_polygon_1_tile_0026", "year": 2018},
        ]
    )
    master, excl, summary = build_master_sample_manifest(inv, grp, dup)
    assert len(master) == 2
    assert len(excl) == 1
    assert excl.iloc[0]["sample_id"] == "2018_landfill_4_polygon_1_tile_0026"
    assert summary["excluded_count"] == 1


def test_splits_leakage_audit_and_tiers() -> None:
    rows = []
    for g in range(1, 11):
        for y in (2018, 2021):
            rows.append(
                {
                    "sample_id": f"{y}_landfill_{g}_polygon_1_tile_0001",
                    "acquisition_year": y,
                    "landfill_id": str(g),
                    "physical_site_id": f"SITE_{g:04d}",
                    "leakage_group_id": f"LKG_{g:04d}",
                    "duplicate_group_id": "",
                    "has_waste": g % 2 == 0,
                    "has_leachate": g % 3 == 0,
                    "has_foreground": (g % 2 == 0) or (g % 3 == 0),
                    "background_pixel_count": 200000,
                    "leachate_pixel_count": 1000 if g % 3 == 0 else 0,
                    "waste_pixel_count": 2000 if g % 2 == 0 else 0,
                    "lon_min": -4.0 + g * 0.1,
                    "lat_min": 40.0,
                    "lon_max": -3.99 + g * 0.1,
                    "lat_max": 40.01,
                }
            )
    df = pd.DataFrame(rows)
    sp = build_spatial_split(df, seed=42, n_trials=16)
    leak = audit_split_leakage(sp, allow_group_overlap=False)
    assert leak["leakage_audit_passed"] is True
    assert leak["cross_split_footprint_overlaps"] == 0

    tmp_sp = build_temporal_splits(df, sp, earlier_years=(2018,), later_years=(2021,), seed=42)
    unseen_leak = audit_split_leakage(tmp_sp["unseen_site"], allow_group_overlap=False)
    assert unseen_leak["leakage_audit_passed"] is True

    # Multitemporal change tiers
    tp = pd.DataFrame(
        [
            {
                "pair_id": f"2018_landfill_{g}_polygon_1_tile_0001__2021_landfill_{g}_polygon_1_tile_0001",
                "earlier_prefix": f"2018_landfill_{g}_polygon_1_tile_0001",
                "later_prefix": f"2021_landfill_{g}_polygon_1_tile_0001",
                "leakage_group_id": f"LKG_{g:04d}",
                "pair_classification": "exact_grid_aligned",
                "earlier_waste_pixels": 2000,
                "later_waste_pixels": 2000,
            }
            for g in range(1, 11)
        ]
    )
    reg = pd.DataFrame([{"pair_id": tp.iloc[0]["pair_id"], "reliable": True, "displacement_px": 1.2}])
    mt = build_multitemporal_change_set(sp["test"], tp, reg)
    assert set(mt["registration_tier"].unique()).issubset({"Tier_A", "Tier_B", "Tier_C"})


def test_sampling_augmentation_normalization_and_metrics() -> None:
    df = pd.DataFrame(
        [
            {"sample_id": f"s{i}", "has_foreground": i < 2, "has_waste": i == 0, "has_leachate": i == 1}
            for i in range(20)
        ]
    )
    w = compute_sample_weights(df, 0.5)
    assert abs(w.sum() - 1.0) < 1e-9
    comp = compare_sampling_strategies(df, batch_size=8, n_batches=20, seed=42)
    assert comp["fg_50_bg_50"]["expected_foreground_fraction"] > comp["natural"]["expected_foreground_fraction"]

    img = np.random.default_rng(1).integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
    msk = np.zeros((16, 16), dtype=np.uint8)
    msk[0, 0] = 255
    msk[4:8, 4:8] = 2
    aug_img, aug_msk, _ = apply_synchronized_augmentation(img, msk, np.random.default_rng(7))
    assert aug_img.shape == (16, 16, 3)
    assert set(np.unique(aug_msk).tolist()).issubset({0, 2, 255})

    norm_cfg = load_normalization_config("segformer_b0")
    norm_img = normalize_rgb_image(img, norm_cfg["mean"], norm_cfg["std"])
    assert norm_img.dtype == np.float32

    cm = np.zeros((3, 3), dtype=np.int64)
    yt = np.array([[0, 0, 2, 255]])
    yp = np.array([[0, 0, 0, 2]])
    cm = update_confusion_matrix(cm, yt, yp)
    m = compute_metrics_from_confusion_matrix(cm)
    assert m["per_class"]["leachate"]["precision"] is None
    assert m["per_class"]["waste"]["recall"] == 0.0

    # Portability check
    sp_cfg = yaml.safe_load(Path("configs/splits.yaml").read_text(encoding="utf-8"))
    assert sp_cfg["splits"]["spatial"]["manifest_paths"]["train"] == "data/splits/spatial_train.csv"
