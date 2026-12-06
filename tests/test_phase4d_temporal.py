"""Automated unit and integration tests for Phase 4D.1 temporal generalization pipeline."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from ml.datasets.split_validation import audit_split_leakage
from ml.evaluation.bootstrap_metrics import single_model_group_bootstrap
from ml.evaluation.evaluator import evaluate_model
from ml.evaluation.segmentation_metrics import (
    compute_metrics_from_confusion_matrix,
    update_confusion_matrix,
)
from ml.models.model_factory import build_model
from ml.scripts.run_phase4d1_temporal_unseen_site import verify_temporal_year_restrictions
from ml.training.checkpointing import load_checkpoint
from ml.training.device import select_device
from ml.training.losses import build_loss
from ml.training.orchestration import build_train_val_loaders, verify_integrity_manifest
from ml.training.trainer import SegmentationTrainer


def test_temporal_year_restrictions_and_split_isolation() -> None:
    dfs = {
        k: pd.read_csv(f"data/splits/temporal_unseen_site_{k}.csv")
        for k in ("train", "validation", "test")
    }
    assert len(dfs["train"]) == 4298
    assert len(dfs["validation"]) == 985
    assert len(dfs["test"]) == 2071

    yr = verify_temporal_year_restrictions(dfs)
    assert yr["passed"] is True
    assert yr["train_years"] == [2018, 2019, 2020]
    assert yr["validation_years"] == [2018, 2019, 2020]
    assert yr["test_years"] == [2021, 2022, 2023]

    # Reject temporal leakage when a 2021 image enters training
    leaked = {
        "train": pd.concat([dfs["train"].iloc[:5], dfs["test"].iloc[:1]], ignore_index=True),
        "validation": dfs["validation"].iloc[:5].copy(),
        "test": dfs["test"].iloc[1:6].copy(),
    }
    assert verify_temporal_year_restrictions(leaked)["passed"] is False

    # Verify zero cross-split leakage across groups, sites, landfill_ids, duplicate_groups, footprints
    leak_res = audit_split_leakage(dfs, allow_group_overlap=False)
    assert leak_res["leakage_audit_passed"] is True
    assert leak_res["cross_split_footprint_overlaps"] == 0


def test_temporal_checksum_and_config_safeguards() -> None:
    integ = verify_integrity_manifest(Path("."))
    assert integ["passed"] is True
    assert integ["checked"] >= 19

    cfg = yaml.safe_load(
        Path("configs/training/temporal_unseen_site_segformer_pretrained.yaml").read_text(encoding="utf-8")
    )["experiment"]
    assert "test" not in cfg["splits"]
    assert cfg["splits"]["train"] == "data/splits/temporal_unseen_site_train.csv"
    assert cfg["splits"]["validation"] == "data/splits/temporal_unseen_site_validation.csv"
    assert cfg["loss"]["ignore_index"] == 255
    assert cfg["sampling"]["strategy"] == "fg_40_bg_60"

    # Guard must block passing temporal test manifest into training/validation loaders
    _, model_cfg = build_model("configs/models/segformer_b0_pretrained.yaml", pretrained=False)
    device = select_device(prefer_gpu=False, cpu_threads=2)
    bad_cfg = {
        **cfg,
        "splits": {
            "train": "data/splits/temporal_unseen_site_test.csv",
            "validation": "data/splits/temporal_unseen_site_validation.csv",
        },
    }
    with pytest.raises(RuntimeError):
        build_train_val_loaders(bad_cfg, model_cfg, Path("."), device)

    # Normal train/val loader enforces train-only augmentation and deterministic unweighted val
    train_loader, val_loader, _, _ = build_train_val_loaders(cfg, model_cfg, Path("."), device)
    assert train_loader.dataset.augment is True
    assert val_loader.dataset.augment is False


def test_temporal_pretrained_init_and_validation_only_selection(tmp_path: Path) -> None:
    pre, mcfg = build_model("configs/models/segformer_b0_pretrained.yaml", pretrained=True, local_files_only=True)
    scr, _ = build_model("configs/models/segformer_b0.yaml", pretrained=False)
    pre_enc = dict(pre.model.segformer.named_parameters())
    scr_enc = dict(scr.model.segformer.named_parameters())
    max_diff = max(float((pre_enc[k] - scr_enc[k]).abs().max().item()) for k in pre_enc)
    assert pre.pretrained is True
    assert max_diff > 1e-4

    # Synthetic loader verifying ignore_index=255, checkpoint restoration, class validity, and selection
    class _SynDS(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 4

        def __getitem__(self, idx: int) -> dict:
            m = torch.zeros((64, 64), dtype=torch.long)
            m[8:24, 8:24] = 2
            m[32:44, 32:44] = 1
            m[0, :8] = 255
            return {
                "image": torch.randn(3, 64, 64),
                "mask": m,
                "sample_id": f"tmp_{idx}",
                "leakage_group_id": f"LKG_{idx}",
                "acquisition_year": 2019,
            }

    device = select_device(prefer_gpu=False, cpu_threads=2)
    ds = _SynDS()
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    crit = build_loss({"name": "ce_plus_foreground_dice", "ce_weight": 0.5, "dice_weight": 0.5, "ignore_index": 255})
    opt = torch.optim.AdamW(pre.parameters(), lr=1e-4)

    trainer = SegmentationTrainer(
        model=pre,
        criterion=crit,
        optimizer=opt,
        scheduler=None,
        device=device,
        output_dir=tmp_path / "ckpt",
        metadata={"model_config": mcfg},
        grad_accum_steps=1,
        max_steps=4,
        allow_full_training=False,
        require_full_training_flag=True,
    )
    res = trainer.train(loader, loader, max_epochs=2)
    assert res["best_val_foreground_miou"] == pytest.approx(
        max(r["val_foreground_miou"] for r in res["history"]), abs=1e-5
    )

    # Checkpoint restore determinism (last matches end-of-training weights; best restores cleanly with {0,1,2})
    restored_last, _ = build_model("configs/models/segformer_b0_pretrained.yaml", pretrained=False)
    load_checkpoint(
        tmp_path / "ckpt/last_checkpoint.pt",
        restored_last,
        expected_model_name="segformer_b0",
        expected_num_classes=3,
        map_location="cpu",
        restore_rng=False,
    )
    restored_best, _ = build_model("configs/models/segformer_b0_pretrained.yaml", pretrained=False)
    load_checkpoint(
        tmp_path / "ckpt/best_checkpoint.pt",
        restored_best,
        expected_model_name="segformer_b0",
        expected_num_classes=3,
        map_location="cpu",
        restore_rng=False,
    )
    pre.eval()
    restored_last.eval()
    restored_best.eval()
    with torch.no_grad():
        x = torch.randn(1, 3, 64, 64)
        assert torch.allclose(pre(x), restored_last(x), atol=1e-6)
        pred_cls = torch.argmax(restored_best(x), dim=1).numpy()
        assert set(np.unique(pred_cls).tolist()).issubset({0, 1, 2})

    ev = evaluate_model(restored_best, loader, device, criterion=crit)
    assert ev["ignored_pixels"] == 4 * 8


def test_temporal_metrics_and_geographic_bootstrap_reproducibility() -> None:
    y_true = np.array([[0, 1, 2, 255], [0, 1, 2, 255]], dtype=np.uint8)
    y_pred = np.array([[0, 1, 2, 2], [0, 0, 2, 1]], dtype=np.uint8)
    cm = update_confusion_matrix(np.zeros((3, 3), dtype=np.int64), y_true, y_pred, num_classes=3, ignore_index=255)
    assert int(cm.sum()) == 6  # ignore_index=255 excluded
    m = compute_metrics_from_confusion_matrix(cm)
    assert pytest.approx(m["per_class"]["waste"]["iou"]) == 1.0
    assert pytest.approx(m["per_class"]["leachate"]["iou"]) == 0.5

    rows = []
    for g in range(10):
        g_cm = np.array([[1000, 5, 10], [2, 20 + g, 1], [3, 0, 30 + g * 2]], dtype=np.int64)
        rows.append({"sample_id": f"s_{g}", "leakage_group_id": f"LKG_{g}", "seg_cm": g_cm.reshape(-1).tolist()})
    df = pd.DataFrame(rows)
    b1 = single_model_group_bootstrap(df, cm_col="seg_cm", group_col="leakage_group_id", n_replicates=200, seed=42)
    b2 = single_model_group_bootstrap(df, cm_col="seg_cm", group_col="leakage_group_id", n_replicates=200, seed=42)
    assert b1 == b2
    assert b1["resampling_unit"] == "leakage_group_id"
    assert b1["num_independent_groups"] == 10
    fg = b1["metrics"]["foreground_miou"]
    assert fg["ci_95_low"] <= fg["mean"] <= fg["ci_95_high"]
