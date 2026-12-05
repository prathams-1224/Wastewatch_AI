"""Unit tests for ml/datasets/wastepnoa.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ml.datasets.wastepnoa import (
    audit_annotation_triplet,
    classify_image_mask_status,
    parse_annotation_filename,
)


def _save_png(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr).save(path)


def test_annotation_filename_parsing_and_year_scope() -> None:
    in_scope = parse_annotation_filename("2020_landfill_12_polygon_1_tile_0003_gtFine_labelIds.png")
    assert in_scope is not None
    assert in_scope["year"] == 2020
    assert in_scope["kind"] == "labelIds"

    out_scope = parse_annotation_filename("2015_landfill_12_polygon_1_tile_0003_gtFine_color.png")
    assert out_scope is not None
    assert out_scope["year"] == 2015


def test_annotation_triplet_and_status_rules(tmp_path: Path) -> None:
    prefix = "2021_landfill_5_polygon_1_tile_0002"
    color_p = tmp_path / f"{prefix}_gtFine_color.png"
    inst_p = tmp_path / f"{prefix}_gtFine_instanceIds.png"
    lbl_p = tmp_path / f"{prefix}_gtFine_labelIds.png"

    _save_png(color_p, np.zeros((8, 8, 3), dtype=np.uint8))
    _save_png(inst_p, np.zeros((8, 8), dtype=np.uint8))
    lbl = np.zeros((8, 8), dtype=np.uint8)
    lbl[0:2, 0:2] = 2  # Waste
    lbl[2:4, 2:4] = 1  # Leachate
    _save_png(lbl_p, lbl)

    # Complete valid triplet
    ann_rec = audit_annotation_triplet(
        prefix, {"color": color_p, "instanceIds": inst_p, "labelIds": lbl_p}
    )
    assert ann_rec["triplet_complete"] is True
    assert ann_rec["presence_category"] == "both_waste_and_leachate"
    assert classify_image_mask_status(True, 8, 8, ann_rec, True) == "valid_foreground_annotation"
    assert classify_image_mask_status(True, 16, 16, ann_rec, True) == "image_mask_dimension_mismatch"
    assert classify_image_mask_status(False, 8, 8, ann_rec, True) == "corrupt_image"

    # Background-only policy
    assert classify_image_mask_status(True, 8, 8, None, True) == "valid_background_only"
    assert classify_image_mask_status(True, 8, 8, None, False) == "unresolved"

    # Incomplete triplet must NOT become background
    inc_rec = audit_annotation_triplet(prefix, {"color": color_p, "labelIds": lbl_p})
    assert inc_rec["triplet_complete"] is False
    assert classify_image_mask_status(True, 8, 8, inc_rec, True) == "incomplete_annotation_triplet"

    # Invalid semantic class detection
    bad_lbl = lbl.copy()
    bad_lbl[5, 5] = 99
    _save_png(lbl_p, bad_lbl)
    inv_rec = audit_annotation_triplet(
        prefix, {"color": color_p, "instanceIds": inst_p, "labelIds": lbl_p}
    )
    assert 99 in inv_rec["invalid_classes"]
    assert classify_image_mask_status(True, 8, 8, inv_rec, True) == "invalid_semantic_classes"
