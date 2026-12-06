"""Unit tests for Phase 4C.3 trainer telemetry, validation loss, and sampler epoch stepping."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Sampler

from ml.evaluation.evaluator import evaluate_model
from ml.models.model_factory import build_model
from ml.training.device import select_device
from ml.training.losses import build_loss
from ml.training.orchestration import build_differential_adamw, build_train_val_loaders, verify_integrity_manifest
from ml.training.trainer import SegmentationTrainer, build_warmup_cosine_scheduler


class _EpochTrackingSampler(Sampler[int]):
    def __init__(self, n: int) -> None:
        self.n = n
        self.epochs_seen: list[int] = []

    def set_epoch(self, epoch: int) -> None:
        self.epochs_seen.append(int(epoch))

    def __iter__(self):
        return iter(range(self.n))

    def __len__(self) -> int:
        return self.n


def test_trainer_val_loss_telemetry_and_sampler_set_epoch(tmp_path: Path) -> None:
    device = select_device(prefer_gpu=False, cpu_threads=2)
    model, mcfg = build_model("configs/models/segformer_b0.yaml", pretrained=False)
    crit = build_loss({"name": "ce_plus_foreground_dice", "ce_weight": 0.5, "dice_weight": 0.5, "ignore_index": 255})
    opt = torch.optim.AdamW(
        [
            {"params": list(model.model.segformer.parameters()), "lr": 6e-5},
            {"params": list(model.model.decode_head.parameters()), "lr": 3e-4},
        ],
        weight_decay=0.01,
    )
    sched = build_warmup_cosine_scheduler(opt, total_steps=4, warmup_ratio=0.25)

    class _DS(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 4

        def __getitem__(self, idx: int) -> dict:
            m = torch.zeros((64, 64), dtype=torch.long)
            m[8:20, 8:20] = 2
            m[24:32, 24:32] = 1
            m[0, 0] = 255
            return {
                "image": torch.randn(3, 64, 64),
                "mask": m,
                "sample_id": f"s{idx}",
                "leakage_group_id": "LKG_1",
                "acquisition_year": 2020,
            }

    ds = _DS()
    sampler = _EpochTrackingSampler(len(ds))
    train_loader = DataLoader(ds, batch_size=2, sampler=sampler)
    val_loader = DataLoader(ds, batch_size=2, shuffle=False)

    ev = evaluate_model(model, val_loader, device, criterion=crit, use_amp=False)
    assert "val_loss" in ev and ev["val_loss"] >= 0.0
    assert ev["foreground_miou"] is not None

    trainer = SegmentationTrainer(
        model=model,
        criterion=crit,
        optimizer=opt,
        scheduler=sched,
        device=device,
        output_dir=tmp_path / "run",
        metadata={"model_config": mcfg},
        grad_accum_steps=2,
        max_steps=4,
        allow_full_training=False,
        require_full_training_flag=True,
    )
    res = trainer.train(train_loader, val_loader, max_epochs=2)
    assert sampler.epochs_seen == [0, 1]
    assert res["best_epoch"] in (0, 1)
    assert len(res["history"]) == 2
    row0 = res["history"][0]
    for key in (
        "train_loss",
        "val_loss",
        "val_foreground_miou",
        "val_background_iou",
        "val_leachate_iou",
        "val_waste_iou",
        "encoder_lr",
        "decoder_lr",
        "epoch_duration_sec",
        "train_samples_per_sec",
        "gpu_utilization_pct",
        "early_stopping_counter",
    ):
        assert key in row0


def test_unet_differential_lr_and_test_split_guard() -> None:
    model, mcfg = build_model("configs/models/unet_resnet34.yaml", pretrained=False)
    exp_cfg = {
        "seed": 42,
        "splits": {"train": "data/splits/spatial_test.csv", "validation": "data/splits/spatial_validation.csv"},
        "input_size": [512, 512],
        "sampling": {"strategy": "fg_40_bg_60"},
        "optimizer": {"lr": 1e-4, "encoder_lr": 1e-4, "decoder_lr": 3e-4, "weight_decay": 0.01},
        "training": {"batch_size": 8, "num_workers": 0, "pin_memory": False},
    }
    opt = build_differential_adamw(model, "unet_resnet34", exp_cfg)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert opt.param_groups[1]["lr"] == pytest.approx(3e-4)

    with pytest.raises(RuntimeError, match="Test split forbidden"):
        build_train_val_loaders(exp_cfg, mcfg, Path("."), torch.device("cpu"))

    manifest_check = verify_integrity_manifest(Path("."))
    assert manifest_check["passed"] is True
