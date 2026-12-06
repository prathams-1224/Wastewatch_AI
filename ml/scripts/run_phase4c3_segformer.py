"""Phase 4C.3 SegFormer-B0 pre-training audit, 1-epoch pilot, acceptance gates, and full GPU training."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

os.environ.setdefault("HF_HUB_OFFLINE", "1")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from ml.datasets.torch_dataset import WastePNOATorchDataset
from ml.datasets.torch_sampler import WastePNOASampler
from ml.evaluation.evaluator import evaluate_model
from ml.models.model_factory import build_model, count_parameters
from ml.training.checkpointing import load_checkpoint, save_checkpoint
from ml.training.device import select_device
from ml.training.losses import build_loss
from ml.training.reproducibility import set_deterministic_seed
from ml.training.trainer import SegmentationTrainer, build_warmup_cosine_scheduler


TEXT_CHECK_EXTENSIONS = frozenset({".yaml", ".yml", ".txt", ".csv", ".json", ".md", ".py", ".toml", ".ini", ".cfg"})


def _verify_manifest() -> dict[str, Any]:
    integ = pd.read_csv(WORKSPACE_ROOT / "data/metadata/dataset_integrity_manifest.csv")
    failures = []
    for r in integ.itertuples(index=False):
        p = WORKSPACE_ROOT / r.rel_path
        if not p.is_file():
            failures.append(f"missing:{r.rel_path}")
            continue
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() == r.sha256:
            continue
        if p.suffix.lower() in TEXT_CHECK_EXTENSIONS and hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == r.sha256:
            continue
        failures.append(f"sha256_mismatch:{r.rel_path}")
    return {"checked": int(len(integ)), "passed": len(failures) == 0, "failures": failures}


def _build_loaders(exp_cfg: dict[str, Any], model_cfg: dict[str, Any], device: torch.device) -> tuple[DataLoader, DataLoader, pd.DataFrame, pd.DataFrame]:
    norm = model_cfg["normalization"]
    target_size = tuple(exp_cfg["input_size"]) if exp_cfg.get("input_size") else None
    train_df = pd.read_csv(WORKSPACE_ROOT / exp_cfg["splits"]["train"])
    val_df = pd.read_csv(WORKSPACE_ROOT / exp_cfg["splits"]["validation"])

    train_ds = WastePNOATorchDataset(
        train_df,
        WORKSPACE_ROOT,
        mean=norm["mean"],
        std=norm["std"],
        augment=True,
        seed=int(exp_cfg["seed"]),
        target_size=target_size,
        expected_shape=(512, 512),
    )
    val_ds = WastePNOATorchDataset(
        val_df,
        WORKSPACE_ROOT,
        mean=norm["mean"],
        std=norm["std"],
        augment=False,
        seed=int(exp_cfg["seed"]),
        target_size=target_size,
        expected_shape=(512, 512),
    )

    samp_cfg = exp_cfg["sampling"]
    sampler = WastePNOASampler(
        train_df,
        strategy=samp_cfg["strategy"],
        max_group_oversample_factor=float(samp_cfg.get("max_group_oversample_factor", 3.0)),
        samples_per_epoch=samp_cfg.get("samples_per_epoch"),
        seed=int(exp_cfg["seed"]),
    )

    tr_cfg = exp_cfg["training"]
    nw = int(tr_cfg.get("num_workers", 0))
    pin_mem = bool(tr_cfg.get("pin_memory", device.type == "cuda"))
    dl_kwargs: dict[str, Any] = {"num_workers": nw, "pin_memory": pin_mem}
    if nw > 0:
        if tr_cfg.get("persistent_workers") is not None:
            dl_kwargs["persistent_workers"] = bool(tr_cfg["persistent_workers"])
        if tr_cfg.get("prefetch_factor") is not None:
            dl_kwargs["prefetch_factor"] = int(tr_cfg["prefetch_factor"])

    train_loader = DataLoader(train_ds, batch_size=int(tr_cfg["batch_size"]), sampler=sampler, **dl_kwargs)
    val_loader = DataLoader(val_ds, batch_size=int(tr_cfg["batch_size"]), shuffle=False, **dl_kwargs)
    return train_loader, val_loader, train_df, val_df


def _build_optimizer(model: torch.nn.Module, exp_cfg: dict[str, Any]) -> torch.optim.Optimizer:
    opt_cfg = exp_cfg["optimizer"]
    base_lr = float(opt_cfg["lr"])
    wd = float(opt_cfg["weight_decay"])
    enc_lr = float(opt_cfg.get("encoder_lr", base_lr))
    dec_lr = float(opt_cfg.get("decoder_lr", base_lr))
    return torch.optim.AdamW(
        [
            {"params": list(model.model.segformer.parameters()), "lr": enc_lr},
            {"params": list(model.model.decode_head.parameters()), "lr": dec_lr},
        ],
        lr=base_lr,
        weight_decay=wd,
    )


def _save_plots(history: list[dict[str, Any]], out_dir: Path) -> list[str]:
    epochs = [int(r["epoch"]) + 1 for r in history]
    plots: list[str] = []

    def _plot(filename: str, title: str, ylabel: str, series: list[tuple[str, list[Any]]]) -> None:
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=130)
        for label, vals in series:
            ax.plot(epochs, vals, marker="o", linewidth=1.8, markersize=4, label=label)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if len(series) > 1:
            ax.legend()
        fig.tight_layout()
        p = out_dir / filename
        fig.savefig(p)
        plt.close(fig)
        plots.append(p.relative_to(WORKSPACE_ROOT).as_posix())

    _plot(
        "loss_curve.png",
        "SegFormer-B0 Training vs Validation Loss",
        "Loss (0.5 CE + 0.5 FG Dice)",
        [
            ("Train Loss", [r["train_loss"] for r in history]),
            ("Val Loss", [r["val_loss"] for r in history]),
        ],
    )
    _plot(
        "foreground_miou.png",
        "SegFormer-B0 Validation Foreground mIoU",
        "Foreground mIoU",
        [("Val Foreground mIoU", [r["val_foreground_miou"] for r in history])],
    )
    _plot(
        "waste_iou.png",
        "SegFormer-B0 Validation Waste Pile IoU",
        "Waste IoU",
        [("Val Waste IoU", [r["val_waste_iou"] for r in history])],
    )
    _plot(
        "leachate_iou.png",
        "SegFormer-B0 Validation Leachate Pond IoU",
        "Leachate IoU",
        [("Val Leachate IoU", [r["val_leachate_iou"] for r in history])],
    )
    _plot(
        "learning_rates.png",
        "SegFormer-B0 Learning Rate Schedule",
        "Learning Rate",
        [
            ("Encoder LR (MiT-B0)", [r["encoder_lr"] for r in history]),
            ("Decoder LR (MLP Head)", [r["decoder_lr"] for r in history]),
        ],
    )
    _plot(
        "gpu_memory.png",
        "SegFormer-B0 GPU Memory Usage per Epoch",
        "VRAM (MiB)",
        [
            ("Peak Allocated VRAM (MiB)", [r["peak_allocated_vram_mib"] for r in history]),
            ("Peak Reserved VRAM (MiB)", [r["peak_reserved_vram_mib"] for r in history]),
        ],
    )
    return plots


def _clear_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def main() -> None:
    cfg_path = WORKSPACE_ROOT / "configs/training/spatial_segformer_pretrained_recommended.yaml"
    exp_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["experiment"]
    assert "spatial_test" not in exp_cfg["splits"]["train"] and "spatial_test" not in exp_cfg["splits"]["validation"]

    device = select_device(prefer_gpu=True)
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for Phase 4C.3 training.")

    # Task 1: Pre-training audit
    manifest_check = _verify_manifest()
    if not manifest_check["passed"]:
        raise RuntimeError(f"Integrity manifest check failed: {manifest_check['failures']}")

    # Task 3 & 4: 1-epoch Pilot on full spatial_train + spatial_validation
    pilot_dir = WORKSPACE_ROOT / "reports/phase4c/pilot"
    pilot_ckpt_dir = WORKSPACE_ROOT / "reports/phase4c/pilot_checkpoints"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    pilot_ckpt_dir.mkdir(parents=True, exist_ok=True)

    set_deterministic_seed(int(exp_cfg["seed"]))
    pilot_model, model_cfg = build_model(WORKSPACE_ROOT / exp_cfg["model_config"], pretrained=True, local_files_only=True)
    assert pilot_model.pretrained is True
    assert all(p.requires_grad for p in pilot_model.model.decode_head.parameters())

    init_snap = {k: v.detach().cpu().clone() for k, v in pilot_model.state_dict().items() if v.is_floating_point()}

    train_loader, val_loader, train_df, val_df = _build_loaders(exp_cfg, model_cfg, device)
    criterion = build_loss(exp_cfg["loss"])
    pilot_opt = _build_optimizer(pilot_model, exp_cfg)
    steps_per_epoch = math.ceil(len(train_loader) / int(exp_cfg["training"]["grad_accum_steps"]))
    pilot_sched = build_warmup_cosine_scheduler(
        pilot_opt, steps_per_epoch * int(exp_cfg["training"]["max_epochs"]), float(exp_cfg["scheduler"]["warmup_ratio"])
    )

    pilot_trainer = SegmentationTrainer(
        model=pilot_model,
        criterion=criterion,
        optimizer=pilot_opt,
        scheduler=pilot_sched,
        device=device,
        output_dir=pilot_ckpt_dir,
        metadata={"model_config": model_cfg, "experiment": "segformer_b0_pilot", "pretrained_revision": model_cfg.get("pretrained_revision")},
        grad_accum_steps=int(exp_cfg["training"]["grad_accum_steps"]),
        grad_clip_norm=float(exp_cfg["training"]["grad_clip_norm"]),
        use_amp=True,
        patience=int(exp_cfg["training"]["early_stopping_patience"]),
        max_steps=None,
        allow_full_training=True,
        require_full_training_flag=True,
    )
    pilot_res = pilot_trainer.train(train_loader, val_loader, max_epochs=1)
    pilot_row = pilot_res["history"][0]

    # Check weights updated & checkpoint save/restore equivalence
    max_weight_delta = max(
        float((pilot_model.state_dict()[k].detach().cpu() - init_snap[k]).abs().max().item())
        for k in init_snap
    )
    del init_snap

    restored_pilot, _ = build_model(WORKSPACE_ROOT / exp_cfg["model_config"], pretrained=False)
    restored_pilot.to(device)
    load_checkpoint(
        pilot_ckpt_dir / "best_checkpoint.pt",
        restored_pilot,
        expected_model_name="segformer_b0",
        expected_num_classes=3,
        map_location=device,
    )
    pilot_model.eval()
    restored_pilot.eval()
    with torch.no_grad():
        probe = torch.randn(1, 3, 512, 512, device=device)
        ckpt_diff = float((pilot_model(probe) - restored_pilot(probe)).abs().max().item())

    gates = {
        "complete_training_epoch": len(pilot_res["history"]) == 1,
        "complete_validation_pass": pilot_row["val_loss"] is not None and math.isfinite(pilot_row["val_loss"]),
        "no_cuda_oom": True,
        "finite_loss": math.isfinite(pilot_row["train_loss"]) and math.isfinite(pilot_row["val_loss"]),
        "finite_metrics": all(
            pilot_row[k] is None or math.isfinite(float(pilot_row[k]))
            for k in ("val_foreground_miou", "val_background_iou", "val_leachate_iou", "val_waste_iou")
        ),
        "weights_updated": max_weight_delta > 0.0,
        "checkpoint_save_restore": ckpt_diff < 1e-5,
        "vram_within_safe_limits": pilot_row["peak_reserved_vram_mib"] < 7000.0,
        "dataset_integrity_valid": manifest_check["passed"],
    }
    pilot_summary = {
        "pilot_passed": all(gates.values()),
        "gates": gates,
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "max_weight_delta": round(max_weight_delta, 6),
        "checkpoint_max_abs_diff": ckpt_diff,
        "epoch_metrics": pilot_row,
        "val_metrics": pilot_res["best_val_metrics"],
    }
    with (pilot_dir / "pilot_results.json").open("w", encoding="utf-8") as fh:
        json.dump(pilot_summary, fh, indent=2)
    print("PILOT_SUMMARY:", json.dumps(pilot_summary, indent=2), flush=True)

    del pilot_model, restored_pilot, pilot_opt, pilot_sched, pilot_trainer, probe
    _clear_cuda(device)

    if not pilot_summary["pilot_passed"]:
        raise RuntimeError(f"Pilot acceptance gates failed: {gates}")

    # Task 5: Fresh Full SegFormer-B0 Training (NOT initialized from pilot checkpoint!)
    ckpt_dir = WORKSPACE_ROOT / "models/checkpoints/segformer_b0"
    report_dir = WORKSPACE_ROOT / "reports/phase4c/segformer_b0"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    set_deterministic_seed(int(exp_cfg["seed"]))
    model, model_cfg = build_model(WORKSPACE_ROOT / exp_cfg["model_config"], pretrained=True, local_files_only=True)
    train_loader, val_loader, train_df, val_df = _build_loaders(exp_cfg, model_cfg, device)
    criterion = build_loss(exp_cfg["loss"])
    optimizer = _build_optimizer(model, exp_cfg)
    max_epochs = int(exp_cfg["training"]["max_epochs"])
    scheduler = build_warmup_cosine_scheduler(
        optimizer, steps_per_epoch * max_epochs, float(exp_cfg["scheduler"]["warmup_ratio"])
    )

    trainer = SegmentationTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        output_dir=ckpt_dir,
        metadata={
            "model_config": model_cfg,
            "experiment": exp_cfg["name"],
            "pretrained_checkpoint": model_cfg.get("pretrained_checkpoint"),
            "pretrained_revision": model_cfg.get("pretrained_revision"),
        },
        grad_accum_steps=int(exp_cfg["training"]["grad_accum_steps"]),
        grad_clip_norm=float(exp_cfg["training"]["grad_clip_norm"]),
        use_amp=bool(exp_cfg["training"]["amp"]),
        patience=int(exp_cfg["training"]["early_stopping_patience"]),
        max_steps=None,
        allow_full_training=True,
        require_full_training_flag=True,
    )

    t_full0 = time.perf_counter()
    res = trainer.train(train_loader, val_loader, max_epochs=max_epochs)
    full_dur_sec = round(time.perf_counter() - t_full0, 2)

    # Copy training logs to reports/phase4c/segformer_b0/
    for fname in ("training_log.csv", "training_log.json"):
        src = ckpt_dir / fname
        if src.is_file():
            (report_dir / fname).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    plot_paths = _save_plots(res["history"], report_dir)

    # Task 8: Final validation evaluation from best_checkpoint.pt
    best_model, _ = build_model(WORKSPACE_ROOT / exp_cfg["model_config"], pretrained=False)
    best_model.to(device)
    best_payload = load_checkpoint(
        ckpt_dir / "best_checkpoint.pt",
        best_model,
        expected_model_name="segformer_b0",
        expected_num_classes=3,
        map_location=device,
    )
    final_val_metrics = evaluate_model(
        best_model, val_loader, device, criterion=criterion, use_amp=True
    )

    training_results = {
        "phase": "4C.3",
        "experiment": exp_cfg["name"],
        "pretrained_checkpoint": model_cfg.get("pretrained_checkpoint"),
        "pretrained_revision": model_cfg.get("pretrained_revision"),
        "parameters": count_parameters(best_model),
        "pilot_passed": True,
        "full_training_duration_sec": full_dur_sec,
        "epochs_completed": res["epochs_run"],
        "best_epoch": int(best_payload["epoch"]),
        "best_val_foreground_miou": float(best_payload["best_val_score"]),
        "final_best_checkpoint_val_metrics": final_val_metrics,
        "checkpoints": {
            "best": "models/checkpoints/segformer_b0/best_checkpoint.pt",
            "last": "models/checkpoints/segformer_b0/last_checkpoint.pt",
        },
        "plots": plot_paths,
        "history": res["history"],
    }
    with (report_dir / "training_results.json").open("w", encoding="utf-8") as fh:
        json.dump(training_results, fh, indent=2)

    print("FULL_TRAINING_COMPLETE:", json.dumps({
        "epochs_completed": res["epochs_run"],
        "best_epoch": int(best_payload["epoch"]),
        "best_val_foreground_miou": float(best_payload["best_val_score"]),
        "full_training_duration_sec": full_dur_sec,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
