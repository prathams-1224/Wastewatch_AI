"""Automated unit and integration tests for Phase 4D.2 known-site temporal generalization."""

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
from ml.evaluation.geographic_metrics import aggregate_confusion_matrices
from ml.evaluation.segmentation_metrics import (
    compute_metrics_from_confusion_matrix,
    update_confusion_matrix,
)
from ml.models.model_factory import build_model
from ml.scripts.run_phase4d1_temporal_unseen_site import verify_temporal_year_restrictions
from ml.scripts.run_phase4d2_temporal_known_site import verify_known_site_membership
from ml.training.checkpointing import load_checkpoint
from ml.training.device import select_device
from ml.training.losses import build_loss
from ml.training.orchestration import build_train_val_loaders, verify_integrity_manifest
from ml.training.trainer import SegmentationTrainer


def test_known_site_split_rules_overlap_and_sample_isolation() -> None:
    dfs = {
        k: pd.read_csv(f"data/splits/temporal_known_site_{k}.csv")
        for k in ("train", "validation", "test")
    }
    assert len(dfs["train"]) == 5297
    assert len(dfs["validation"]) == 976
    assert len(dfs["test"]) == 8169

    # Temporal ordering check
    yr = verify_temporal_year_restrictions(dfs)
    assert yr["passed"] is True
    assert yr["train_years"] == [2018, 2019, 2020]
    assert yr["validation_years"] == [2018, 2019, 2020]
    assert yr["test_years"] == [2021, 2022, 2023]

    # Known-site composition: 6,806 from 105 train groups + 1,363 from 19 val-only groups
    mem = verify_known_site_membership(dfs)
    assert mem["passed"] is True
    assert mem["train_val_group_overlap"] == 0
    assert mem["test_in_train_groups_images"] == 6806
    assert mem["test_in_train_groups_count"] == 105
    assert mem["test_in_val_only_groups_images"] == 1363
    assert mem["test_in_val_only_groups_count"] == 19
    assert mem["test_outside_known_groups_images"] == 0

    # Train/val must remain strictly isolated from each other
    tv_leak = audit_split_leakage(
        {"train": dfs["train"], "validation": dfs["validation"]}, allow_group_overlap=False
    )
    assert tv_leak["leakage_audit_passed"] is True

    # Across train/val/test, intentional group overlap is allowed, but duplicate_group_id must stay 0
    all_leak = audit_split_leakage(dfs, allow_group_overlap=True)
    assert all_leak["leakage_audit_passed"] is True
    assert all_leak["cross_split_duplicate_group_leaks"] == []
    assert all_leak["cross_split_footprint_overlaps"] > 0

    # Reject any duplicate_group_id collision even when allow_group_overlap=True
    bad = {
        "train": dfs["train"].iloc[:3].copy(),
        "validation": dfs["validation"].iloc[:3].copy(),
        "test": dfs["test"].iloc[:3].copy(),
    }
    bad["train"]["duplicate_group_id"] = bad["train"]["duplicate_group_id"].astype("object")
    bad["test"]["duplicate_group_id"] = bad["test"]["duplicate_group_id"].astype("object")
    bad["train"].loc[0, "duplicate_group_id"] = "DUP_SYNTH"
    bad["test"].loc[0, "duplicate_group_id"] = "DUP_SYNTH"
    assert audit_split_leakage(bad, allow_group_overlap=True)["leakage_audit_passed"] is False

    # Exact sample_id uniqueness across all 3 splits
    id_sets = [set(df["sample_id"].astype(str)) for df in dfs.values()]
    assert len(id_sets[0] & id_sets[1]) == 0
    assert len(id_sets[0] & id_sets[2]) == 0
    assert len(id_sets[1] & id_sets[2]) == 0


def test_known_site_config_checksums_and_safeguards() -> None:
    integ = verify_integrity_manifest(Path("."))
    assert integ["passed"] is True

    cfg = yaml.safe_load(
        Path("configs/training/temporal_known_site_segformer_pretrained.yaml").read_text(encoding="utf-8")
    )["experiment"]
    assert "test" not in cfg["splits"]
    assert cfg["splits"]["train"] == "data/splits/temporal_known_site_train.csv"
    assert cfg["splits"]["validation"] == "data/splits/temporal_known_site_validation.csv"
    assert cfg["optimizer"]["encoder_lr"] == 0.00006
    assert cfg["optimizer"]["decoder_lr"] == 0.0003
    assert cfg["sampling"]["strategy"] == "fg_40_bg_60"

    _, model_cfg = build_model("configs/models/segformer_b0_pretrained.yaml", pretrained=False)
    device = select_device(prefer_gpu=False, cpu_threads=2)
    bad_cfg = {
        **cfg,
        "splits": {
            "train": "data/splits/temporal_known_site_train.csv",
            "validation": "data/splits/temporal_known_site_test.csv",
        },
    }
    with pytest.raises(RuntimeError):
        build_train_val_loaders(bad_cfg, model_cfg, Path("."), device)


def test_known_site_pretrained_init_selection_restore_and_ignore_index(tmp_path: Path) -> None:
    pre, mcfg = build_model("configs/models/segformer_b0_pretrained.yaml", pretrained=True, local_files_only=True)
    scr, _ = build_model("configs/models/segformer_b0.yaml", pretrained=False)
    pre_enc = dict(pre.model.segformer.named_parameters())
    scr_enc = dict(scr.model.segformer.named_parameters())
    assert max(float((pre_enc[k] - scr_enc[k]).abs().max().item()) for k in pre_enc) > 1e-4

    class _SynDS(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 4

        def __getitem__(self, idx: int) -> dict:
            m = torch.zeros((64, 64), dtype=torch.long)
            m[8:20, 8:20] = 2
            m[30:42, 30:42] = 1
            m[0, :10] = 255
            return {
                "image": torch.randn(3, 64, 64),
                "mask": m,
                "sample_id": f"ks_{idx}",
                "leakage_group_id": f"LKG_{idx % 2}",
                "acquisition_year": 2021 + (idx % 3),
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
        output_dir=tmp_path / "ks_ckpt",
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

    restored_last, _ = build_model("configs/models/segformer_b0_pretrained.yaml", pretrained=False)
    load_checkpoint(
        tmp_path / "ks_ckpt/last_checkpoint.pt",
        restored_last,
        expected_model_name="segformer_b0",
        expected_num_classes=3,
        map_location="cpu",
        restore_rng=False,
    )
    pre.eval()
    restored_last.eval()
    with torch.no_grad():
        x = torch.randn(1, 3, 64, 64)
        assert torch.allclose(pre(x), restored_last(x), atol=1e-6)

    ev = evaluate_model(restored_last, loader, device, criterion=crit)
    assert ev["ignored_pixels"] == 4 * 10


def test_known_site_per_year_aggregation_and_bootstrap() -> None:
    y_true = np.array([[0, 1, 2, 255], [0, 1, 2, 255]], dtype=np.uint8)
    y_pred = np.array([[0, 1, 2, 2], [0, 0, 2, 1]], dtype=np.uint8)
    cm = update_confusion_matrix(np.zeros((3, 3), dtype=np.int64), y_true, y_pred, 3, 255)
    assert int(cm.sum()) == 6
    m = compute_metrics_from_confusion_matrix(cm)
    assert pytest.approx(m["per_class"]["waste"]["iou"]) == 1.0

    rows = []
    for idx, yr in enumerate((2021, 2021, 2022, 2023)):
        mat = np.array([[500, 2, 5], [1, 20 + idx, 0], [2, 0, 30 + idx]], dtype=np.int64)
        rows.append(
            {
                "sample_id": f"s_{idx}",
                "leakage_group_id": f"LKG_{idx // 2}",
                "acquisition_year": yr,
                "has_foreground": True,
                "has_waste": True,
                "has_leachate": True,
                "seg_cm": mat.reshape(-1).tolist(),
            }
        )
    df = pd.DataFrame(rows)
    yr_rows = aggregate_confusion_matrices(df, "seg_cm", "acquisition_year")
    assert [int(r["group_value"]) for r in yr_rows] == [2021, 2022, 2023]

    b1 = single_model_group_bootstrap(df, "seg_cm", "leakage_group_id", n_replicates=200, seed=42)
    b2 = single_model_group_bootstrap(df, "seg_cm", "leakage_group_id", n_replicates=200, seed=42)
    assert b1 == b2
    assert b1["num_independent_groups"] == 2
