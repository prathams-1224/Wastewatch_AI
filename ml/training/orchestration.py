"""Shared architecture-independent orchestration helpers for Phase 4C GPU training runs."""

from __future__ import annotations

import gc
import hashlib
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ml.datasets.torch_dataset import WastePNOATorchDataset
from ml.datasets.torch_sampler import WastePNOASampler


TEXT_CHECK_EXTENSIONS = frozenset(
    {".yaml", ".yml", ".txt", ".csv", ".json", ".md", ".py", ".toml", ".ini", ".cfg"}
)


def verify_integrity_manifest(workspace_root: Path) -> dict[str, Any]:
    """Verify frozen manifest checksums using raw SHA-256 with CRLF->LF fallback for text files."""
    integ = pd.read_csv(workspace_root / "data/metadata/dataset_integrity_manifest.csv")
    failures: list[str] = []
    for r in integ.itertuples(index=False):
        p = workspace_root / r.rel_path
        if not p.is_file():
            failures.append(f"missing:{r.rel_path}")
            continue
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() == r.sha256:
            continue
        if (
            p.suffix.lower() in TEXT_CHECK_EXTENSIONS
            and hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == r.sha256
        ):
            continue
        failures.append(f"sha256_mismatch:{r.rel_path}")
    return {"checked": int(len(integ)), "passed": len(failures) == 0, "failures": failures}


def build_train_val_loaders(
    exp_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    workspace_root: Path,
    device: torch.device,
) -> tuple[DataLoader, DataLoader, pd.DataFrame, pd.DataFrame]:
    """Build DataLoaders exclusively from spatial_train and spatial_validation manifests."""
    train_rel = str(exp_cfg["splits"]["train"])
    val_rel = str(exp_cfg["splits"]["validation"])
    if "test" in Path(train_rel).stem.lower() or "test" in Path(val_rel).stem.lower():
        raise RuntimeError(f"Test split forbidden during training/validation: {train_rel}, {val_rel}")

    norm = model_cfg["normalization"]
    target_size = tuple(exp_cfg["input_size"]) if exp_cfg.get("input_size") else None
    train_df = pd.read_csv(workspace_root / train_rel)
    val_df = pd.read_csv(workspace_root / val_rel)

    train_ds = WastePNOATorchDataset(
        train_df,
        workspace_root,
        mean=norm["mean"],
        std=norm["std"],
        augment=True,
        seed=int(exp_cfg["seed"]),
        target_size=target_size,
        expected_shape=(512, 512),
    )
    val_ds = WastePNOATorchDataset(
        val_df,
        workspace_root,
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


def build_differential_adamw(
    model: torch.nn.Module,
    model_name: str,
    exp_cfg: dict[str, Any],
) -> torch.optim.Optimizer:
    """Build AdamW optimizer with differential encoder vs decoder/head learning rates."""
    opt_cfg = exp_cfg["optimizer"]
    base_lr = float(opt_cfg["lr"])
    wd = float(opt_cfg["weight_decay"])
    enc_lr = float(opt_cfg.get("encoder_lr", base_lr))
    dec_lr = float(opt_cfg.get("decoder_lr", base_lr))

    if model_name == "segformer_b0":
        enc_params = list(model.model.segformer.parameters())
        dec_params = list(model.model.decode_head.parameters())
    elif model_name == "unet_resnet34":
        enc_params = list(model.model.encoder.parameters())
        dec_params = list(model.model.decoder.parameters()) + list(model.model.segmentation_head.parameters())
    else:
        return torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=wd)

    return torch.optim.AdamW(
        [
            {"params": enc_params, "lr": enc_lr},
            {"params": dec_params, "lr": dec_lr},
        ],
        lr=base_lr,
        weight_decay=wd,
    )


def save_training_plots(
    history: list[dict[str, Any]],
    out_dir: Path,
    workspace_root: Path,
    model_label: str,
) -> list[str]:
    """Generate the six standard training telemetry plots."""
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
        plots.append(p.relative_to(workspace_root).as_posix())

    _plot(
        "loss_curve.png",
        f"{model_label} Training vs Validation Loss",
        "Loss (0.5 CE + 0.5 FG Dice)",
        [
            ("Train Loss", [r["train_loss"] for r in history]),
            ("Val Loss", [r["val_loss"] for r in history]),
        ],
    )
    _plot(
        "foreground_miou.png",
        f"{model_label} Validation Foreground mIoU",
        "Foreground mIoU",
        [("Val Foreground mIoU", [r["val_foreground_miou"] for r in history])],
    )
    _plot(
        "waste_iou.png",
        f"{model_label} Validation Waste Pile IoU",
        "Waste IoU",
        [("Val Waste IoU", [r["val_waste_iou"] for r in history])],
    )
    _plot(
        "leachate_iou.png",
        f"{model_label} Validation Leachate Pond IoU",
        "Leachate IoU",
        [("Val Leachate IoU", [r["val_leachate_iou"] for r in history])],
    )
    _plot(
        "learning_rates.png",
        f"{model_label} Learning Rate Schedule",
        "Learning Rate",
        [
            ("Encoder LR", [r["encoder_lr"] for r in history]),
            ("Decoder / Head LR", [r["decoder_lr"] for r in history]),
        ],
    )
    _plot(
        "gpu_memory.png",
        f"{model_label} GPU Memory Usage per Epoch",
        "VRAM (MiB)",
        [
            ("Peak Allocated VRAM (MiB)", [r["peak_allocated_vram_mib"] for r in history]),
            ("Peak Reserved VRAM (MiB)", [r["peak_reserved_vram_mib"] for r in history]),
        ],
    )
    return plots


def clear_cuda_memory(device: torch.device) -> None:
    """Release Python and CUDA cached allocations."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
