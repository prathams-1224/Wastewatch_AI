"""End-to-end fixture tests for ml/scripts/audit_wastepnoa.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from PIL import Image
from rasterio.transform import from_origin

from ml.scripts.audit_wastepnoa import run_audit


def _write_tif(path: Path, alpha_zero_pixels: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    transform = from_origin(-3.70, 40.42, 0.000003, 0.000003)
    arr = np.full((4, 16, 16), 128, dtype=np.uint8)
    arr[3] = 255
    if alpha_zero_pixels > 0:
        arr[3, 0, :alpha_zero_pixels] = 0
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=16,
        width=16,
        count=4,
        dtype="uint8",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(arr)


def _write_triplet(ann_dir: Path, prefix: str, mask: np.ndarray) -> None:
    ann_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)).save(
        ann_dir / f"{prefix}_gtFine_color.png"
    )
    Image.fromarray(mask).save(ann_dir / f"{prefix}_gtFine_instanceIds.png")
    Image.fromarray(mask).save(ann_dir / f"{prefix}_gtFine_labelIds.png")


def test_audit_pipeline_on_synthetic_fixture(tmp_path: Path) -> None:
    # Build minimal synthetic WastePNOA layout
    y2018 = tmp_path / "data/raw/wastepnoa/2018/2018"
    y2019 = tmp_path / "data/raw/wastepnoa/2019/2019"
    ann_dir = tmp_path / "data/raw/wastepnoa/annotations/annotations"

    # 1. Foreground image in 2018 (with 2 transparent pixels)
    p1 = "2018_landfill_1_polygon_1_tile_0001"
    _write_tif(y2018 / f"{p1}.tif", alpha_zero_pixels=2)
    mask1 = np.zeros((16, 16), dtype=np.uint8)
    mask1[2:6, 2:6] = 2  # Waste
    mask1[8:10, 8:10] = 1  # Leachate
    _write_triplet(ann_dir, p1, mask1)

    # 2. Background-only image in 2019 (same landfill-polygon-tile key)
    p2 = "2019_landfill_1_polygon_1_tile_0001"
    _write_tif(y2019 / f"{p2}.tif")

    # 3. Out-of-scope annotation (2015) - should NOT be flagged as missing image
    _write_triplet(ann_dir, "2015_landfill_1_polygon_1_tile_0001", np.zeros((16, 16), dtype=np.uint8))

    # 4. Selected-period annotation without image (2018) - SHOULD be flagged as missing_image_for_annotation
    _write_triplet(ann_dir, "2018_landfill_2_polygon_1_tile_0009", mask1)

    cfg = {
        "paths": {
            "annotations_dir": "data/raw/wastepnoa/annotations/annotations",
            "year_dirs": {
                2018: "data/raw/wastepnoa/2018/2018",
                2019: "data/raw/wastepnoa/2019/2019",
            },
        }
    }
    cfg_path = tmp_path / "configs/dataset.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    summary = run_audit(cfg_path, tmp_path, workers=2, batch_size=10, resume=False)

    assert summary["total_tif_count"] == 2
    assert summary["audit_status_counts"]["valid_foreground_annotation"] == 1
    assert summary["audit_status_counts"]["valid_background_only"] == 1
    assert summary["temporal_feasibility"]["matching_landfill_polygon_tile_keys"] == 1
    assert summary["temporal_feasibility"]["sampled_pairs_with_positive_iou"] == 1

    issues_df = pd.read_csv(tmp_path / "data/metadata/wastepnoa_issues.csv")
    assert "missing_image_for_annotation" in set(issues_df["issue_type"])

    ann_audit = json.loads((tmp_path / "data/metadata/wastepnoa_annotation_audit.json").read_text())
    assert ann_audit["out_of_scope_prefixes_2013_2017"] == 1
    assert ann_audit["selected_period_missing_images"] == ["2018_landfill_2_polygon_1_tile_0009"]

    cls_stats = json.loads((tmp_path / "data/metadata/class_statistics.json").read_text())
    assert cls_stats["overall"]["invalid_transparent_pixels"] == 2
    assert cls_stats["overall"]["valid_pixel_denominator"] == (256 - 2) + 256
