"""Automated unit and integration tests for Phase 4E historical waste change detection."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
from types import SimpleNamespace

from PIL import Image
from rasterio.transform import from_origin

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from geospatial.mosaicking.pilot_mosaic import mosaic_year_tiles_utm
from geospatial.temporal.reference_change import read_aligned_pair_arrays
from ml.evaluation.area_metrics import compute_patch_pixel_area_m2
from ml.evaluation.change_detection import (
    CHANGE_CATEGORY_DECREASE,
    CHANGE_CATEGORY_INCREASE,
    CHANGE_CATEGORY_INDETERMINATE,
    CHANGE_CATEGORY_NO_CHANGE,
    build_application_record,
    classify_waste_change,
    compute_common_support_area_and_uncertainty,
    compute_pixel_change_analysis,
    compute_preprocessing_hash,
    compute_tier_b_area_estimate,
    enforce_registration_tier_policy,
    infer_single_image,
)
from ml.models.model_factory import build_model
from ml.training.checkpointing import load_checkpoint
from ml.training.device import select_device


def test_tier_enforcement_and_exclusion() -> None:
    assert enforce_registration_tier_policy("Tier_A") == "pixel_level_change"
    assert enforce_registration_tier_policy("Tier_B") == "area_uncertainty_only"
    assert enforce_registration_tier_policy("Tier_C") == "excluded_diagnostic_only"
    with pytest.raises(ValueError):
        enforce_registration_tier_policy("Tier_Z")

    pa = np.zeros((8, 8), dtype=np.uint8)
    pb = np.full((8, 8), 2, dtype=np.uint8)
    valid = np.ones((8, 8), dtype=bool)
    with pytest.raises(RuntimeError):
        compute_pixel_change_analysis(pa, pb, valid, 0.25, 0.25, tier="Tier_B")
    with pytest.raises(RuntimeError):
        compute_pixel_change_analysis(pa, pb, valid, 0.25, 0.25, tier="Tier_C")


def test_pixel_change_conservation_nodata_and_area_conversion() -> None:
    pa = np.zeros((10, 10), dtype=np.uint8)
    pb = np.zeros((10, 10), dtype=np.uint8)
    valid = np.ones((10, 10), dtype=bool)

    # 10 persistent waste pixels, 5 removed waste pixels, 20 new waste pixels
    pa[0, :10] = 2
    pa[1, :5] = 2
    pb[0, :10] = 2
    pb[2:4, :10] = 2
    # Leachate transition: 4 new leachate
    pb[5, :4] = 1
    # NoData (255) & invalid common_valid exclusions must never count as gain/loss
    pa[9, :6] = 2
    pb[9, :6] = 255
    valid[8, :4] = False
    pb[8, :4] = 2

    # Explicit non-identical pixel areas
    res = compute_pixel_change_analysis(pa, pb, valid, pixel_area_a_m2=0.20, pixel_area_b_m2=0.20, interval_years=3, tier="Tier_A")
    assert res["conservation_ok"] is True
    assert res["excluded_invalid_pixels"] == 10  # 4 from valid=False + 6 from pb==255
    assert res["common_valid_pixels"] == 90
    chg = res["change_categories_px"]
    assert chg["1_newly_detected_waste_px"] == 20
    assert chg["2_persistent_waste_px"] == 10
    assert chg["3_removed_or_undetected_waste_px"] == 5
    assert chg["5_new_leachate_px"] == 4
    wm = res["waste_metrics"]
    assert pytest.approx(wm["earlier_area_m2"]) == 15 * 0.20
    assert pytest.approx(wm["later_area_m2"]) == 30 * 0.20
    assert pytest.approx(wm["gain_area_m2"]) == 20 * 0.20
    assert pytest.approx(wm["loss_area_m2"]) == 5 * 0.20
    assert pytest.approx(wm["net_change_m2"]) == 15 * 0.20
    assert pytest.approx(wm["pct_change"]) == 100.0


def test_transparent_alpha_and_geodesic_area_conversion(tmp_path: Path) -> None:
    tif_a = tmp_path / "a.tif"
    tif_b = tmp_path / "b.tif"
    arr_a = np.full((4, 16, 16), 100, dtype=np.uint8)
    arr_b = np.full((4, 16, 16), 110, dtype=np.uint8)
    arr_a[3, :, :] = 255
    arr_b[3, :, :] = 255
    arr_a[3, 0, :4] = 0   # 4 transparent pixels on earlier
    arr_b[3, 1, :6] = 0   # 6 disjoint transparent pixels on later
    tf = from_origin(-3.7, 40.4, 2e-6, 2e-6)
    for p, arr in ((tif_a, arr_a), (tif_b, arr_b)):
        with rasterio.open(p, "w", driver="GTiff", height=16, width=16, count=4, dtype="uint8", crs="EPSG:4326", transform=tf) as dst:
            dst.write(arr)

    aligned = read_aligned_pair_arrays(tif_a, tif_b, None, None, requires_resampling=False)
    assert int(aligned["common_valid"].sum()) == 256 - 10

    # Verify non-zero geodesic area scales cleanly from real EPSG:4326 footprint
    row = pd.Series({"lon_min": -3.7, "lat_min": 40.399968, "lon_max": -3.699968, "lat_max": 40.4, "image_width": 16, "image_height": 16})
    px_area = compute_patch_pixel_area_m2(row)
    assert 0.01 < px_area < 1.0


def test_tier_b_uncertainty_and_indeterminate_handling() -> None:
    pa = np.zeros((64, 64), dtype=np.uint8)
    pb = np.zeros((64, 64), dtype=np.uint8)
    va = np.ones((64, 64), dtype=bool)
    vb = np.ones((64, 64), dtype=bool)
    pb[16:48, 16:48] = 2
    prob_a = np.full((64, 64), 0.05, dtype=np.float32)
    prob_b = np.where(pb == 2, 0.90, 0.05).astype(np.float32)

    est = compute_tier_b_area_estimate(pa, pb, va, vb, 0.25, 0.25, prob_a, prob_b, assumed_shift_radius_px=3, footprint_iou=1.0)
    assert est["eligible_for_pixel_change"] is False
    assert est["estimated_net_change_m2"] > 0.0
    assert est["registration_uncertainty_m2"] > 0.0
    assert est["confidence_classification"] == "high_confidence_change"

    # Low overlap or low valid coverage must return indeterminate cleanly
    ind = compute_tier_b_area_estimate(pa, pb, va, vb, 0.25, 0.25, prob_a, prob_b, footprint_iou=0.45)
    assert ind["confidence_classification"] == "indeterminate"
    assert ind["total_uncertainty_m2"] is None


def test_checkpoint_inference_reproducibility_and_exposure_audit() -> None:
    # Pair audit integrity, temporal ordering, and zero 4D.1 leakage across all 747 pairs
    mt = pd.read_csv("data/splits/multitemporal_test_pairs.csv")
    assert len(mt) == 747
    assert (mt["earlier_year"] < mt["later_year"]).all()
    assert mt["pair_id"].is_unique

    audit_path = Path("reports/phase4e/pair_audit.json")
    assert audit_path.is_file()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["audit_passed"] is True
    assert audit["actual_counts"] == {
        "total_pairs": 747,
        "waste_containing_pairs": 69,
        "foreground_containing_pairs": 97,
        "Tier_A": 8,
        "Tier_B": 600,
        "Tier_C": 139,
    }
    assert audit["model_exposure_audit"]["temporal_unseen_site_segformer_b0_4d1"]["pairs_exposed_train_or_val"] == 0
    assert audit["model_exposure_audit"]["temporal_unseen_site_segformer_b0_4d1"]["pairs_exposed_group"] == 0
    assert audit["model_exposure_audit"]["temporal_known_site_segformer_b0_4d2"]["pairs_earlier_in_4d2_train"] == 681

    # Load frozen 4D.1 checkpoint and check deterministic inference reproducibility
    device = select_device(prefer_gpu=False, cpu_threads=2)
    model, _ = build_model("configs/models/segformer_b0_pretrained.yaml", pretrained=False)
    load_checkpoint(
        "models/checkpoints/temporal_unseen_site_segformer_b0/best_checkpoint.pt",
        model,
        expected_model_name="segformer_b0",
        expected_num_classes=3,
        map_location="cpu",
        restore_rng=False,
    )
    x = torch.randn(3, 64, 64)
    r1 = infer_single_image(model, x, device, use_amp=False)
    r2 = infer_single_image(model, x, device, use_amp=False)
    assert np.array_equal(r1["pred"], r2["pred"])
    assert np.allclose(r1["probs"], r2["probs"], atol=1e-6)
    assert set(np.unique(r1["pred"]).tolist()).issubset({0, 1, 2})


def test_stage2_common_support_and_multi_radius_uncertainty() -> None:
    """Common-support masking must exclude unshared pixels and compute 1/3/5 px sensitivity bands."""
    pred_a = np.zeros((32, 32), dtype=np.uint8)
    pred_b = np.zeros((32, 32), dtype=np.uint8)
    pred_a[10:18, 10:18] = 2  # 64 px in center
    pred_b[10:22, 10:22] = 2  # 144 px in center
    pred_b[0:4, 0:4] = 2  # 16 px outside common_valid -> must be ignored!

    common_valid = np.ones((32, 32), dtype=bool)
    common_valid[0:6, 0:6] = False  # 36 invalid pixels, leaves 96.48% valid support

    prob_a = np.where(pred_a == 2, 0.90, 0.05).astype(np.float32)
    prob_b = np.where(pred_b == 2, 0.90, 0.05).astype(np.float32)
    prob_b[10:12, 10:12] = 0.50  # 4 ambiguous pixels inside margin [0.25, 0.75]

    out = compute_common_support_area_and_uncertainty(
        pred_a=pred_a,
        pred_b=pred_b,
        common_valid=common_valid,
        pixel_area_a_m2=1.0,
        pixel_area_b_m2=1.0,
        prob_waste_a=prob_a,
        prob_waste_b=prob_b,
        footprint_iou=1.0,
        radii=(1, 3, 5),
    )
    assert out["support_ok"] is True
    assert out["waste"]["earlier_px"] == 64
    assert out["waste"]["later_px"] == 144  # 16 out-of-support px excluded
    assert out["waste"]["net_change_m2"] == 80.0
    reg_s = out["uncertainty"]["registration_sensitivity_m2"]
    assert set(reg_s.keys()) == {"r_1px", "r_3px", "r_5px"}
    assert reg_s["r_1px"] < reg_s["r_3px"] < reg_s["r_5px"]
    assert out["uncertainty"]["segmentation_uncertainty_m2"] > 0.0
    assert len(out["uncertainty"]["primary_3px_range_m2"]) == 2

    # Insufficient support (<50% common valid) must return indeterminate / None areas
    low_valid = np.zeros((32, 32), dtype=bool)
    low_valid[:4, :4] = True
    out_low = compute_common_support_area_and_uncertainty(
        pred_a, pred_b, low_valid, 1.0, 1.0, footprint_iou=1.0
    )
    assert out_low["support_ok"] is False
    assert out_low["waste"]["net_change_m2"] is None


def test_stage2_change_classification_and_indeterminate_abstention() -> None:
    """Ambiguous net changes spanning zero, Tier C pairs, and None uncertainty must abstain."""
    inc = classify_waste_change(100, 300, net_change_m2=500.0, combined_uncertainty_3px_m2=120.0, segmentation_uncertainty_m2=15.0, support_ok=True, tier="Tier_B")
    assert inc["change_classification"] == CHANGE_CATEGORY_INCREASE

    dec = classify_waste_change(400, 100, net_change_m2=-600.0, combined_uncertainty_3px_m2=150.0, segmentation_uncertainty_m2=20.0, support_ok=True, tier="Tier_B")
    assert dec["change_classification"] == CHANGE_CATEGORY_DECREASE

    no_chg = classify_waste_change(0, 0, net_change_m2=0.0, combined_uncertainty_3px_m2=0.0, segmentation_uncertainty_m2=0.0, support_ok=True, tier="Tier_B")
    assert no_chg["change_classification"] == CHANGE_CATEGORY_NO_CHANGE

    # Positive point change smaller than uncertainty envelope => abstains as Indeterminate
    amb = classify_waste_change(10, 15, net_change_m2=20.0, combined_uncertainty_3px_m2=45.0, segmentation_uncertainty_m2=10.0, support_ok=True, tier="Tier_B")
    assert amb["change_classification"] == CHANGE_CATEGORY_INDETERMINATE

    # Undefined uncertainty (None) => abstains cleanly instead of crashing or guessing
    undef = classify_waste_change(10, 20, net_change_m2=30.0, combined_uncertainty_3px_m2=None, segmentation_uncertainty_m2=None, support_ok=True, tier="Tier_B")
    assert undef["change_classification"] == CHANGE_CATEGORY_INDETERMINATE

    # Tier C => strictly Indeterminate
    tier_c = classify_waste_change(0, 0, net_change_m2=0.0, combined_uncertainty_3px_m2=0.0, segmentation_uncertainty_m2=0.0, support_ok=True, tier="Tier_C")
    assert tier_c["change_classification"] == CHANGE_CATEGORY_INDETERMINATE


def test_stage2_preprocessing_hash_and_cache_provenance() -> None:
    """Preprocessing hash must be deterministic and match the Stage 2 prediction cache index."""
    h1 = compute_preprocessing_hash([0.485, 0.456, 0.406], [0.229, 0.224, 0.225], (512, 512))
    h2 = compute_preprocessing_hash([0.485, 0.456, 0.406], [0.229, 0.224, 0.225], (512, 512))
    h_diff = compute_preprocessing_hash([0.5, 0.5, 0.5], [0.229, 0.224, 0.225], (512, 512))
    assert h1 == h2 and h1 != h_diff

    cache_idx_p = Path("reports/phase4e/predictions_cache/b093a7f4_39eb6940/cache_index.json")
    assert cache_idx_p.is_file()
    cache_idx = json.loads(cache_idx_p.read_text(encoding="utf-8"))
    assert len(cache_idx) >= 1200
    first_entry = next(iter(cache_idx.values()))
    assert first_entry["preprocess_sha256"] == h1
    assert first_entry["checkpoint_sha256"].startswith("b093a7f4")


def test_stage2_overlap_aware_utm_mosaic_deduplication(tmp_path: Path) -> None:
    """Overlapping UTM tiles must deduplicate shared pixels and count overlap/conflicts accurately."""
    t1_tif = tmp_path / "t1.tif"
    t2_tif = tmp_path / "t2.tif"
    t1_lbl = tmp_path / "t1.png"
    t2_lbl = tmp_path / "t2.png"

    rgb = np.full((3, 8, 8), 100, dtype=np.uint8)
    for path, x0 in ((t1_tif, 0.0), (t2_tif, 4.0)):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=8,
            width=8,
            count=3,
            dtype="uint8",
            crs="EPSG:32630",
            transform=from_origin(500000.0 + x0, 4400000.0, 1.0, 1.0),
        ) as dst:
            dst.write(rgb)

    m1 = np.full((8, 8), 2, dtype=np.uint8)
    m2 = np.zeros((8, 8), dtype=np.uint8)
    m2[:, 2:] = 2  # Overlaps x=[4..8) with conflict on columns [4..6) where m1=2, m2=0
    Image.fromarray(m1).save(t1_lbl)
    Image.fromarray(m2).save(t2_lbl)

    rows = [
        SimpleNamespace(tile_id="tile_a", image_rel_path="t1.tif", label_mask_rel_path="t1.png"),
        SimpleNamespace(tile_id="tile_b", image_rel_path="t2.tif", label_mask_rel_path="t2.png"),
    ]
    res = mosaic_year_tiles_utm(
        tile_rows=rows,
        workspace_root=tmp_path,
        dst_crs="EPSG:32630",
        dst_transform=from_origin(500000.0, 4400000.0, 1.0, 1.0),
        dst_width=12,
        dst_height=8,
    )
    assert res["overlap_pixels"] == 32  # 4 columns * 8 rows shared
    assert res["conflict_pixels"] == 16  # 2 columns * 8 rows differ (2 vs 0)
    # Deduplicated waste pixel count: 64 from tile_a + 32 new from tile_b's right half = 96 (< 64 + 48 = 112 naive sum)
    assert int((res["mask"] == 2).sum()) == 96


def test_stage2_exported_artifacts_schema_and_null_integrity() -> None:
    """Validate all generated Stage 2 deliverables, GeoJSON CRS/nulls, Parquet contract, and group CSV."""
    rec = build_application_record(
        pair_id="p1",
        site_id="S1",
        leakage_group_id="L1",
        earlier_year=2020,
        later_year=2023,
        footprint_bbox_epsg4326=[-3.6, 40.2, -3.5, 40.3],
        registration_tier="Tier_C",
        earlier_waste_area_m2=None,
        later_waste_area_m2=None,
        net_waste_change_m2=None,
        uncertainty_range_m2=None,
        change_classification=CHANGE_CATEGORY_INDETERMINATE,
        model_checkpoint_id="temporal_unseen_site_segformer_b0",
        model_checkpoint_sha256="b093",
        earlier_mask_path=None,
        later_mask_path=None,
        training_exposure_status="unexposed",
        evidence_quality_flags=["Tier_C"],
        human_review_required=True,
    )
    assert rec["legal_status"] == "unverified"
    assert rec["observation_interval_years"] == 3
    assert rec["estimated_net_waste_change_m2"] is None

    pq_df = pd.read_parquet("data/processed/historical_change/historical_change_records.parquet")
    assert len(pq_df) == 747
    assert int(pq_df["estimated_net_waste_change_m2"].isna().sum()) == 139
    assert (pq_df["legal_status"] == "unverified").all()

    gj = json.loads(Path("data/processed/historical_change/historical_change_features.geojson").read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == 747
    tier_c_feats = [f for f in gj["features"] if f["properties"]["registration_tier"] == "Tier_C"]
    assert len(tier_c_feats) == 139
    assert all(f["properties"]["estimated_net_waste_change_m2"] is None for f in tier_c_feats)
    assert all(f["geometry"]["type"] == "Polygon" for f in gj["features"])

    tc_df = pd.read_csv("reports/phase4e/tier_c_exclusions.csv")
    assert len(tc_df) == 139
    grp_df = pd.read_csv("reports/phase4e/per_geographic_group_change_metrics.csv")
    assert len(grp_df) == 13
    assert int(grp_df["count"].sum()) == 608
    site_res = json.loads(Path("reports/phase4e/site_level_change_results.json").read_text(encoding="utf-8"))
    assert len(site_res["sites"]) == 5
