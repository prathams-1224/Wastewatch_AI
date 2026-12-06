"""Phase 4C.2 GPU memory, gradient accumulation, and DataLoader benchmarking (no full training)."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

os.environ.setdefault("HF_HUB_OFFLINE", "1")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from ml.datasets.torch_dataset import WastePNOATorchDataset
from ml.datasets.torch_sampler import WastePNOASampler
from ml.models.model_factory import build_model
from ml.training.device import select_device
from ml.training.losses import build_loss
from ml.training.reproducibility import set_deterministic_seed


def _clear_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _nvidia_smi_snapshot() -> dict[str, Any] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_utilization_pct": float(parts[0]),
            "memory_utilization_pct": float(parts[1]),
            "memory_used_mib": float(parts[2]),
            "power_draw_w": float(parts[3]),
            "temperature_c": float(parts[4]),
        }
    except Exception:
        return None


def _benchmark_batch_size(
    model_cfg_path: str,
    sample_df: pd.DataFrame,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    _clear_cuda(device)
    set_deterministic_seed(42)
    model = optimizer = scaler = criterion = imgs = msks = logits = loss = None
    try:
        model, mcfg = build_model(WORKSPACE_ROOT / model_cfg_path, pretrained=None, local_files_only=True)
        model.to(device)
        norm = mcfg["normalization"]
        # Repeat/slice deterministic real samples to form exact batch_size
        batch_df = pd.concat([sample_df] * max(1, (batch_size + len(sample_df) - 1) // len(sample_df)), ignore_index=True).head(batch_size)
        ds = WastePNOATorchDataset(
            batch_df,
            workspace_root=WORKSPACE_ROOT,
            mean=norm["mean"],
            std=norm["std"],
            augment=False,
            seed=42,
            target_size=None,
            expected_shape=(512, 512),
        )
        batch = next(iter(DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)))
        imgs = batch["image"].to(device)
        msks = batch["mask"].to(device)

        criterion = build_loss(
            {"name": "ce_plus_foreground_dice", "ce_weight": 0.5, "dice_weight": 0.5, "ignore_index": 255}
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=True)

        model.train()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        # 1 warmup step + 2 measured steps
        step_times: list[float] = []
        last_loss = 0.0
        loss_finite = True
        grad_finite = True
        for step_idx in range(3):
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=True):
                logits = model(imgs)
                loss = criterion(logits, msks)
            last_loss = float(loss.item())
            loss_finite = loss_finite and bool(torch.isfinite(loss).item())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if not all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None):
                grad_finite = False
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize(device)
            if step_idx >= 1:
                step_times.append(time.perf_counter() - t0)

        peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        peak_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)
        mean_step_sec = sum(step_times) / len(step_times)
        return {
            "batch_size": batch_size,
            "status": "PASS",
            "oom": False,
            "peak_allocated_vram_mib": peak_alloc_mib,
            "peak_reserved_vram_mib": peak_res_mib,
            "mean_step_sec": round(mean_step_sec, 4),
            "throughput_samples_per_sec": round(batch_size / mean_step_sec, 2),
            "loss_value": round(last_loss, 6),
            "loss_finite": loss_finite,
            "gradients_finite": grad_finite,
            "nvidia_smi": _nvidia_smi_snapshot(),
        }
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            return {
                "batch_size": batch_size,
                "status": "OOM",
                "oom": True,
                "error": str(exc).splitlines()[0],
            }
        raise
    finally:
        del model, optimizer, scaler, criterion, imgs, msks, logits, loss
        _clear_cuda(device)


def _benchmark_grad_accum(
    model_cfg_path: str,
    sample_df: pd.DataFrame,
    batch_size: int,
    grad_accum_values: list[int],
    device: torch.device,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for accum in grad_accum_values:
        _clear_cuda(device)
        set_deterministic_seed(42)
        model, mcfg = build_model(WORKSPACE_ROOT / model_cfg_path, pretrained=None, local_files_only=True)
        model.to(device)
        norm = mcfg["normalization"]
        batch_df = pd.concat([sample_df] * max(1, (batch_size + len(sample_df) - 1) // len(sample_df)), ignore_index=True).head(batch_size)
        ds = WastePNOATorchDataset(
            batch_df,
            workspace_root=WORKSPACE_ROOT,
            mean=norm["mean"],
            std=norm["std"],
            augment=False,
            seed=42,
            target_size=None,
            expected_shape=(512, 512),
        )
        batch = next(iter(DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)))
        imgs = batch["image"].to(device)
        msks = batch["mask"].to(device)

        criterion = build_loss(
            {"name": "ce_plus_foreground_dice", "ce_weight": 0.5, "dice_weight": 0.5, "ignore_index": 255}
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=True)

        model.train()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss_vals: list[float] = []
        for _ in range(accum):
            with torch.amp.autocast("cuda", enabled=True):
                logits = model(imgs)
                loss = criterion(logits, msks)
            loss_vals.append(float(loss.item()))
            scaler.scale(loss / float(accum)).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        grad_finite = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize(device)
        dur = time.perf_counter() - t0

        results.append(
            {
                "batch_size": batch_size,
                "grad_accum_steps": accum,
                "effective_batch_size": batch_size * accum,
                "peak_allocated_vram_mib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
                "peak_reserved_vram_mib": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2),
                "optimizer_step_wall_sec": round(dur, 4),
                "effective_samples_per_sec": round((batch_size * accum) / dur, 2),
                "mean_microbatch_loss": round(sum(loss_vals) / len(loss_vals), 6),
                "gradients_finite": grad_finite,
            }
        )
        del model, optimizer, scaler, criterion, imgs, msks, logits, loss
        _clear_cuda(device)
    return results


def _benchmark_dataloaders(train_df: pd.DataFrame, device: torch.device) -> list[dict[str, Any]]:
    subset_df = train_df.head(64).copy()
    ds = WastePNOATorchDataset(
        subset_df,
        workspace_root=WORKSPACE_ROOT,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
        augment=True,
        seed=42,
        target_size=None,
        expected_shape=(512, 512),
    )
    sampler = WastePNOASampler(subset_df, strategy="fg_40_bg_60", samples_per_epoch=48, seed=42)

    configs = [
        {"num_workers": 0, "pin_memory": False, "persistent_workers": False, "prefetch_factor": None},
        {"num_workers": 0, "pin_memory": True, "persistent_workers": False, "prefetch_factor": None},
        {"num_workers": 2, "pin_memory": True, "persistent_workers": True, "prefetch_factor": 2},
        {"num_workers": 2, "pin_memory": True, "persistent_workers": True, "prefetch_factor": 4},
        {"num_workers": 4, "pin_memory": True, "persistent_workers": True, "prefetch_factor": 2},
    ]

    results: list[dict[str, Any]] = []
    for cfg in configs:
        nw = cfg["num_workers"]
        kwargs: dict[str, Any] = {
            "dataset": ds,
            "batch_size": 4,
            "sampler": sampler,
            "num_workers": nw,
            "pin_memory": cfg["pin_memory"],
        }
        if nw > 0:
            kwargs["persistent_workers"] = cfg["persistent_workers"]
            kwargs["prefetch_factor"] = cfg["prefetch_factor"]

        loader = DataLoader(**kwargs)
        t0 = time.perf_counter()
        batches = 0
        samples = 0
        for batch in loader:
            imgs = batch["image"].to(device, non_blocking=cfg["pin_memory"])
            msks = batch["mask"].to(device, non_blocking=cfg["pin_memory"])
            torch.cuda.synchronize(device)
            batches += 1
            samples += int(imgs.shape[0])
            del imgs, msks
        dur = time.perf_counter() - t0
        results.append(
            {
                **cfg,
                "batch_size": 4,
                "batches_loaded": batches,
                "samples_loaded": samples,
                "duration_sec": round(dur, 4),
                "batches_per_sec": round(batches / dur, 2),
                "samples_per_sec": round(samples / dur, 2),
                "nvidia_smi": _nvidia_smi_snapshot(),
            }
        )
        del loader
        _clear_cuda(device)
    return results


def main() -> None:
    device = select_device(prefer_gpu=True)
    train_df = pd.read_csv(WORKSPACE_ROOT / "data/splits/spatial_train.csv")
    fg_df = train_df[train_df["has_waste"] & train_df["has_leachate"]]
    bg_df = train_df[~train_df["has_foreground"]]
    sample_df = pd.concat([fg_df.head(4), bg_df.head(4)], ignore_index=True)

    segformer_bs = [
        _benchmark_batch_size("configs/models/segformer_b0_pretrained.yaml", sample_df, bs, device)
        for bs in (1, 2, 4, 8)
    ]
    unet_bs = [
        _benchmark_batch_size("configs/models/unet_resnet34_pretrained.yaml", sample_df, bs, device)
        for bs in (1, 2, 4, 8)
    ]

    segformer_accum = _benchmark_grad_accum(
        "configs/models/segformer_b0_pretrained.yaml", sample_df, batch_size=4, grad_accum_values=[1, 2, 4, 8], device=device
    )
    unet_accum = _benchmark_grad_accum(
        "configs/models/unet_resnet34_pretrained.yaml", sample_df, batch_size=4, grad_accum_values=[1, 2, 4, 8], device=device
    )

    gpu_payload = {
        "phase": "4C.2",
        "device": torch.cuda.get_device_name(0),
        "total_vram_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 2),
        "resolution": "512x512",
        "amp_fp16": True,
        "segformer_b0_batch_sizes": segformer_bs,
        "unet_resnet34_batch_sizes": unet_bs,
        "segformer_b0_grad_accum": segformer_accum,
        "unet_resnet34_grad_accum": unet_accum,
    }
    out_dir = WORKSPACE_ROOT / "reports/phase4c"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "gpu_training_benchmark.json").open("w", encoding="utf-8") as fh:
        json.dump(gpu_payload, fh, indent=2)

    dl_results = _benchmark_dataloaders(train_df, device)
    dl_payload = {
        "phase": "4C.2",
        "dataset": "data/splits/spatial_train.csv",
        "samples_per_epoch": 48,
        "batch_size": 4,
        "augment": True,
        "results": dl_results,
    }
    with (out_dir / "dataloader_benchmark.json").open("w", encoding="utf-8") as fh:
        json.dump(dl_payload, fh, indent=2)

    print(json.dumps({"gpu": gpu_payload, "dataloader": dl_payload}, indent=2))


if __name__ == "__main__":
    main()
