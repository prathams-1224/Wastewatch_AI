"""Unit tests for Phase 4C.5 evaluation, area, geographic, bootstrap, and isolation logic."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from ml.evaluation.area_metrics import compute_image_area_errors, compute_patch_pixel_area_m2, summarize_patch_area_errors
from ml.evaluation.bootstrap_metrics import paired_group_bootstrap
from ml.evaluation.geographic_metrics import (
    aggregate_confusion_matrices,
    assign_component_size_bin,
    assign_foreground_coverage_bin,
    assign_pixel_spacing_bin,
)
from ml.evaluation.model_comparison import build_comparison_rows, compute_bg_only_and_error_stats
from ml.evaluation.segmentation_metrics import compute_metrics_from_confusion_matrix, update_confusion_matrix
from ml.models.model_factory import build_model
from ml.training.checkpointing import load_checkpoint, save_checkpoint


def test_valid_pixel_aggregation_ignore_index_and_undefined_metrics() -> None:
    y_true = np.array([[0, 0, 2, 255], [0, 0, 2, 255]], dtype=np.int64)
    y_pred = np.array([[0, 0, 0, 2], [0, 0, 0, 1]], dtype=np.int64)
    cm = np.zeros((3, 3), dtype=np.int64)
    cm = update_confusion_matrix(cm, y_true, y_pred, num_classes=3, ignore_index=255)
    assert int(cm.sum()) == 6  # 2 ignored pixels excluded

    m = compute_metrics_from_confusion_matrix(cm)
    assert m["per_class"]["leachate"]["iou"] is None
    assert m["per_class"]["leachate"]["precision"] is None
    assert m["per_class"]["waste"]["precision"] is None
    assert m["per_class"]["waste"]["recall"] == 0.0
    assert m["foreground_miou"] == 0.0

    # Batch-mean IoU would differ from dataset-level CM aggregation; verify CM aggregation works
    cm2 = update_confusion_matrix(cm, np.array([[1, 2]]), np.array([[1, 2]]), num_classes=3, ignore_index=255)
    m2 = compute_metrics_from_confusion_matrix(cm2)
    assert m2["per_class"]["leachate"]["iou"] == 1.0
    assert m2["per_class"]["waste"]["iou"] == pytest.approx(1.0 / 3.0)


def test_geographic_aggregation_and_paired_bootstrap_reproducibility() -> None:
    rows = []
    for g in range(6):
        s_cm = np.array([[90, 0, 0], [0, 5, 0], [0, 1, 4]], dtype=np.int64)
        u_cm = np.array([[90, 0, 0], [1, 4, 0], [2, 0, 3]], dtype=np.int64)
        rows.append(
            {
                "sample_id": f"s_{g}",
                "leakage_group_id": f"LKG_{g}",
                "acquisition_year": 2020 + (g % 2),
                "has_foreground": True,
                "has_waste": True,
                "has_leachate": True,
                "seg_cm": s_cm.tolist(),
                "unet_cm": u_cm.tolist(),
            }
        )
    df = pd.DataFrame(rows)
    agg = aggregate_confusion_matrices(df, "seg_cm", "acquisition_year")
    assert len(agg) == 2
    assert all(r["waste_iou"] == pytest.approx(4.0 / 5.0) for r in agg)

    boot1 = paired_group_bootstrap(df, n_replicates=100, seed=42)
    boot2 = paired_group_bootstrap(df, n_replicates=100, seed=42)
    assert boot1 == boot2
    assert boot1["paired_difference_segformer_minus_unet"]["waste_iou"]["mean"] > 0.0
    assert assign_pixel_spacing_bin(0.20) == "fine_<=0.22m"
    assert assign_foreground_coverage_bin(0.0) == "background_only_0pct"
    assert assign_component_size_bin(400) == "small_<500px"


def test_physical_area_calculations_and_error_stats() -> None:
    row = SimpleNamespace(
        lon_min=-3.701,
        lat_min=40.400,
        lon_max=-3.700,
        lat_max=40.401,
        image_width=512,
        image_height=512,
    )
    px_area = compute_patch_pixel_area_m2(row)
    assert 0.02 < px_area < 0.20  # realistic ~0.036 m2/px for 0.001 deg over 512 px at 40.4N

    err = compute_image_area_errors(
        ref_waste_px=100, pred_waste_px=120, ref_leachate_px=0, pred_leachate_px=10, pixel_area_m2=px_area
    )
    assert err["waste_signed_error_m2"] == pytest.approx(20 * px_area)
    assert err["waste_rel_error"] == pytest.approx(0.20)
    assert err["leachate_rel_error"] is None

    df = pd.DataFrame(
        [
            {
                "has_foreground": False,
                "has_waste": False,
                "pixel_area_m2": px_area,
                "ref_waste_area_m2": 0.0,
                "ref_leachate_area_m2": 0.0,
                "seg_pred_waste_px": 5,
                "seg_pred_leachate_px": 0,
                "seg_pred_waste_area_m2": 5 * px_area,
                "seg_pred_leachate_area_m2": 0.0,
                "seg_waste_signed_error_m2": 5 * px_area,
                "seg_waste_abs_error_m2": 5 * px_area,
                "seg_waste_rel_error": None,
                "seg_leachate_signed_error_m2": 0.0,
                "seg_leachate_abs_error_m2": 0.0,
                "seg_leachate_rel_error": None,
                "seg_waste_tp_px": 0,
                "seg_waste_fn_px": 0,
                "seg_waste_as_leachate_px": 0,
                "seg_leachate_as_waste_px": 0,
            }
        ]
    )
    summary = summarize_patch_area_errors(df, "seg")
    assert summary["waste"]["mae_m2"] == pytest.approx(5 * px_area)
    bg_stats = compute_bg_only_and_error_stats(df, "seg")
    assert bg_stats["bg_only_images_with_pred_waste"] == 1
    assert bg_stats["pct_bg_only_images_with_pred_waste"] == 100.0


def test_checkpoint_restoration_prediction_classes_and_split_isolation(tmp_path: Path) -> None:
    # Verify spatial_test has 0 leakage group overlap with train and val
    tr_groups = set(pd.read_csv("data/splits/spatial_train.csv")["leakage_group_id"])
    va_groups = set(pd.read_csv("data/splits/spatial_validation.csv")["leakage_group_id"])
    te_groups = set(pd.read_csv("data/splits/spatial_test.csv")["leakage_group_id"])
    assert len(te_groups & tr_groups) == 0
    assert len(te_groups & va_groups) == 0

    model, cfg = build_model("configs/models/segformer_b0.yaml", pretrained=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt, model, opt, None, None, epoch=1, global_step=10, best_val_score=0.5, metadata={"model_config": cfg})

    restored, _ = build_model("configs/models/segformer_b0.yaml", pretrained=False)
    load_checkpoint(ckpt, restored, expected_model_name="segformer_b0", expected_num_classes=3)
    restored.eval()
    with torch.inference_mode():
        preds = torch.argmax(restored(torch.randn(1, 3, 64, 64)), dim=1).numpy()
    assert set(np.unique(preds).tolist()).issubset({0, 1, 2})

    # Verify build_comparison_rows computes valid background FPR
    cm = np.array([[90, 5, 5], [0, 10, 0], [0, 0, 10]], dtype=np.int64)
    m = compute_metrics_from_confusion_matrix(cm)
    rows = build_comparison_rows(m, m, m)
    assert rows[1]["background_fpr"] == pytest.approx(0.10)
