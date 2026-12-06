"""Phase 4B.2 bounded real GPU smoke test (no full training, no pretrained downloads)."""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from ml.datasets.torch_dataset import WastePNOATorchDataset
from ml.models.model_factory import build_model, count_parameters
from ml.training.checkpointing import load_checkpoint, save_checkpoint
from ml.training.device import select_device
from ml.training.losses import build_loss
from ml.training.reproducibility import set_deterministic_seed


def _query_nvidia_smi_snapshot() -> dict[str, Any] | None:
    """Query live GPU utilization, memory, power, and temperature via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        ).strip()
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        return {
            "name": parts[0],
            "gpu_utilization_pct": float(parts[1]),
            "memory_utilization_pct": float(parts[2]),
            "memory_used_mib": float(parts[3]),
            "memory_total_mib": float(parts[4]),
            "power_draw_w": float(parts[5]),
            "temperature_c": float(parts[6]),
        }
    except Exception:
        return None


def _clear_cuda_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _verify_cuda_compute(device: torch.device) -> dict[str, Any]:
    """Verify CUDA availability, device properties, tensor allocation, and GPU compute."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Phase 4B.2 smoke test.")
    props = torch.cuda.get_device_properties(device)
    a = torch.randn((256, 256), device=device, dtype=torch.float32)
    b = torch.randn((256, 256), device=device, dtype=torch.float32)
    c = a @ b
    torch.cuda.synchronize(device)
    compute_ok = bool(torch.isfinite(c).all().item() and c.device.type == "cuda")
    del a, b, c
    _clear_cuda_memory(device)
    return {
        "cuda_available": True,
        "pytorch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device_index": 0,
        "device_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_vram_bytes": int(props.total_memory),
        "total_vram_mib": round(props.total_memory / (1024 ** 2), 2),
        "cuda_tensor_compute_ok": compute_ok,
    }


def _run_single_model_attempt(
    model_cfg_path: str,
    sample_df: pd.DataFrame,
    device: torch.device,
    temp_ckpt_dir: Path,
    target_size: tuple[int, int] | None,
    use_amp: bool = True,
) -> dict[str, Any]:
    """Run 1-step real-data forward, loss, backward, AdamW update, and checkpoint check."""
    set_deterministic_seed(42)
    t_start = time.perf_counter()

    model, mcfg = build_model(WORKSPACE_ROOT / model_cfg_path, pretrained=False)
    model.to(device)
    params = count_parameters(model)

    norm = mcfg["normalization"]
    ds = WastePNOATorchDataset(
        sample_df,
        workspace_root=WORKSPACE_ROOT,
        mean=norm["mean"],
        std=norm["std"],
        augment=False,
        seed=42,
        target_size=target_size,
        expected_shape=(512, 512),
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    imgs = batch["image"].to(device, non_blocking=False)
    msks = batch["mask"].to(device, non_blocking=False)
    h, w = int(imgs.shape[-2]), int(imgs.shape[-1])

    criterion = build_loss(
        {"name": "ce_plus_foreground_dice", "ce_weight": 0.5, "dice_weight": 0.5, "ignore_index": 255}
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    # 1. Forward pass + loss
    t_fwd0 = time.perf_counter()
    with torch.amp.autocast("cuda", enabled=use_amp):
        logits = model(imgs)
        loss = criterion(logits, msks)
    torch.cuda.synchronize(device)
    fwd_sec = time.perf_counter() - t_fwd0

    loss_val = float(loss.item())
    loss_finite = bool(torch.isfinite(loss).item())

    # 2. Backpropagation
    t_bwd0 = time.perf_counter()
    scaler.scale(loss).backward()
    torch.cuda.synchronize(device)
    bwd_sec = time.perf_counter() - t_bwd0

    # 3. Unscale & finite gradient check + optimizer update
    t_opt0 = time.perf_counter()
    scaler.unscale_(optimizer)
    grad_finite = True
    for p in model.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            grad_finite = False
            break
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize(device)
    opt_sec = time.perf_counter() - t_opt0

    peak_alloc_bytes = int(torch.cuda.max_memory_allocated(device))
    peak_res_bytes = int(torch.cuda.max_memory_reserved(device))
    smi_snapshot = _query_nvidia_smi_snapshot()

    # 4. Checkpoint save & restore equivalence check
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
        ref_out_before = model(imgs).float().clone()

    ckpt_path = temp_ckpt_dir / f"{mcfg['name']}_gpu_smoke.pt"
    save_checkpoint(
        ckpt_path,
        model,
        optimizer,
        scheduler=None,
        scaler=scaler,
        epoch=0,
        global_step=1,
        best_val_score=0.0,
        metadata={"model_config": mcfg},
    )

    model_restored, _ = build_model(WORKSPACE_ROOT / model_cfg_path, pretrained=False)
    model_restored.to(device)
    opt_restored = torch.optim.AdamW(model_restored.parameters(), lr=1e-4, weight_decay=0.01)
    scaler_restored = torch.amp.GradScaler("cuda", enabled=use_amp)
    load_checkpoint(
        ckpt_path,
        model_restored,
        optimizer=opt_restored,
        scaler=scaler_restored,
        expected_model_name=mcfg["name"],
        expected_num_classes=3,
        map_location=device,
    )
    model_restored.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
        ref_out_after = model_restored(imgs).float()
    ckpt_max_diff = float((ref_out_before - ref_out_after).abs().max().item())

    total_sec = time.perf_counter() - t_start

    result = {
        "model_name": mcfg["name"],
        "architecture": mcfg["architecture"],
        "encoder": mcfg["encoder"],
        "pretrained": False,
        "mixed_precision_amp": use_amp,
        "sample_id": str(batch["sample_id"][0]),
        "input_shape": [int(v) for v in imgs.shape],
        "mask_shape": [int(v) for v in msks.shape],
        "resolution_tested": f"{h}x{w}",
        "logits_shape": [int(v) for v in logits.shape],
        "logits_finite": bool(torch.isfinite(logits).all().item()),
        **params,
        "loss_value": round(loss_val, 6),
        "loss_finite": loss_finite,
        "gradients_finite": grad_finite,
        "forward_duration_sec": round(fwd_sec, 4),
        "backward_duration_sec": round(bwd_sec, 4),
        "optimizer_step_duration_sec": round(opt_sec, 4),
        "total_smoke_duration_sec": round(total_sec, 4),
        "peak_allocated_vram_mib": round(peak_alloc_bytes / (1024 ** 2), 2),
        "peak_reserved_vram_mib": round(peak_res_bytes / (1024 ** 2), 2),
        "nvidia_smi_snapshot": smi_snapshot,
        "checkpoint_path": ckpt_path.relative_to(WORKSPACE_ROOT).as_posix(),
        "checkpoint_max_abs_diff": ckpt_max_diff,
        "checkpoint_consistent": ckpt_max_diff < 1e-5,
    }

    del model, model_restored, optimizer, opt_restored, scaler, scaler_restored
    del logits, loss, ref_out_before, ref_out_after, imgs, msks, criterion, ds, loader
    _clear_cuda_memory(device)
    return result


def _test_model_with_oom_fallback(
    model_cfg_path: str,
    sample_df: pd.DataFrame,
    device: torch.device,
    temp_ckpt_dir: Path,
) -> dict[str, Any]:
    """Attempt 512x512 GPU smoke test first; on OOM, clear VRAM and retry at 256x256."""
    try:
        res = _run_single_model_attempt(
            model_cfg_path, sample_df, device, temp_ckpt_dir, target_size=None, use_amp=True
        )
        res["oom_at_512"] = False
        res["oom_error"] = None
        res["verdict"] = (
            "PASS"
            if (
                res["logits_finite"]
                and res["loss_finite"]
                and res["gradients_finite"]
                and res["checkpoint_consistent"]
            )
            else "FAIL"
        )
        return res
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        _clear_cuda_memory(device)
        fallback = _run_single_model_attempt(
            model_cfg_path, sample_df, device, temp_ckpt_dir, target_size=(256, 256), use_amp=True
        )
        fallback["oom_at_512"] = True
        fallback["oom_error"] = str(exc)
        fallback["verdict"] = "PASS WITH CONDITIONS"
        return fallback


def main() -> None:
    t0 = time.perf_counter()
    device = select_device(prefer_gpu=True)
    gpu_info = _verify_cuda_compute(device)

    train_df = pd.read_csv(WORKSPACE_ROOT / "data/splits/spatial_train.csv")
    fg_df = train_df[train_df["has_waste"] & train_df["has_leachate"]]
    if fg_df.empty:
        fg_df = train_df[train_df["has_foreground"]]
    sample_df = fg_df.head(1).copy()

    temp_ckpt_dir = WORKSPACE_ROOT / "reports/phase4b/temp_checkpoints"
    temp_ckpt_dir.mkdir(parents=True, exist_ok=True)

    segformer_res = _test_model_with_oom_fallback(
        "configs/models/segformer_b0.yaml", sample_df, device, temp_ckpt_dir
    )
    unet_res = _test_model_with_oom_fallback(
        "configs/models/unet_resnet34.yaml", sample_df, device, temp_ckpt_dir
    )

    total_duration = round(time.perf_counter() - t0, 4)
    results = {
        "phase": "4B.2",
        "gpu_verification": gpu_info,
        "dataset_source": "data/splits/spatial_train.csv",
        "batch_size": 1,
        "sample_id": str(sample_df.iloc[0]["sample_id"]),
        "total_script_duration_sec": total_duration,
        "segformer_b0": segformer_res,
        "unet_resnet34": unet_res,
    }

    out_path = WORKSPACE_ROOT / "reports/phase4b/gpu_smoke_test_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
