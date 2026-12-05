"""Phase 4A bounded local CPU smoke test (no full training, no pretrained downloads)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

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


def _smoke_test_architecture(
    model_cfg_path: str,
    train_sample_df: pd.DataFrame,
    device: torch.device,
    workspace_root: Path,
) -> dict[str, Any]:
    set_deterministic_seed(42)
    model, mcfg = build_model(workspace_root / model_cfg_path, pretrained=False)
    model.to(device)
    params = count_parameters(model)

    # A. Forward pass at 128x128 and 512x512 inference-only
    model.eval()
    with torch.no_grad():
        x_128 = torch.randn(2, 3, 128, 128, device=device)
        out_128 = model(x_128)
        assert out_128.shape == (2, 3, 128, 128)
        assert torch.isfinite(out_128).all()

        x_512 = torch.randn(1, 3, 512, 512, device=device)
        out_512 = model(x_512)
        assert out_512.shape == (1, 3, 512, 512)
        assert torch.isfinite(out_512).all()

    # B & C. Actual training sample pipeline (<= 8 samples, 128x128 for fast CPU smoke test) + <= 2 optimizer updates
    norm = mcfg["normalization"]
    ds = WastePNOATorchDataset(
        train_sample_df,
        workspace_root=workspace_root,
        mean=norm["mean"],
        std=norm["std"],
        augment=True,
        seed=42,
        target_size=(128, 128),
    )
    sampler = WastePNOASampler(train_sample_df, strategy="fg_40_bg_60", samples_per_epoch=4, seed=42)
    loader = DataLoader(ds, batch_size=2, sampler=sampler, num_workers=0)

    criterion = build_loss({"name": "ce_plus_foreground_dice", "ce_weight": 0.5, "dice_weight": 0.5, "ignore_index": 255}).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    model.train()
    step_losses: list[float] = []
    grad_finite = True
    for step_idx, batch in enumerate(loader):
        if step_idx >= 2:
            break
        imgs = batch["image"].to(device)
        msks = batch["mask"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(imgs)
        loss = criterion(logits, msks)
        loss.backward()
        for p in model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                grad_finite = False
                break
        optimizer.step()
        step_losses.append(round(float(loss.item()), 6))

    # D. Checkpoint save & restore equivalence
    model.eval()
    with torch.no_grad():
        ref_in = torch.randn(1, 3, 128, 128, device=device)
        ref_out_before = model(ref_in).clone()

    with tempfile.TemporaryDirectory() as tmpd:
        ckpt_p = Path(tmpd) / "smoke.pt"
        save_checkpoint(
            ckpt_p,
            model,
            optimizer,
            scheduler=None,
            scaler=None,
            epoch=0,
            global_step=len(step_losses),
            best_val_score=0.0,
            metadata={"model_config": mcfg},
        )
        model_restored, _ = build_model(workspace_root / model_cfg_path, pretrained=False)
        model_restored.to(device)
        opt_restored = torch.optim.AdamW(model_restored.parameters(), lr=1e-4)
        load_checkpoint(
            ckpt_p,
            model_restored,
            optimizer=opt_restored,
            expected_model_name=mcfg["name"],
            expected_num_classes=3,
            map_location=device,
        )
        model_restored.eval()
        with torch.no_grad():
            ref_out_after = model_restored(ref_in)
        ckpt_max_diff = float((ref_out_before - ref_out_after).abs().max().item())

    # E. Evaluator smoke check on 2 batches
    eval_metrics = evaluate_model(model, loader, device, max_batches=2)

    return {
        "model_name": mcfg["name"],
        "architecture": mcfg["architecture"],
        "encoder": mcfg["encoder"],
        **params,
        "forward_128_shape": list(out_128.shape),
        "forward_512_shape": list(out_512.shape),
        "logits_finite": True,
        "optimizer_steps": len(step_losses),
        "smoke_step_losses": step_losses,
        "gradients_finite": grad_finite,
        "checkpoint_max_abs_diff": ckpt_max_diff,
        "checkpoint_equivalent": ckpt_max_diff < 1e-6,
        "evaluator_ignored_pixels": eval_metrics["ignored_pixels"],
    }


def main() -> None:
    tracemalloc.start()
    t0 = time.perf_counter()

    device = select_device(prefer_gpu=False, cpu_threads=4)
    train_df = pd.read_csv(WORKSPACE_ROOT / "data/splits/spatial_train.csv")

    # Select <= 8 actual samples: 3 waste, 2 leachate, 2 background-only, 1 transparent-pixel if present
    waste_s = train_df[train_df["has_waste"]].head(3)
    leach_s = train_df[train_df["has_leachate"] & (~train_df["has_waste"])].head(2)
    bg_s = train_df[~train_df["has_foreground"]].head(2)
    trans_s = train_df[train_df["invalid_pixel_count"] > 0].head(1)
    sample_df = pd.concat([waste_s, leach_s, bg_s, trans_s], ignore_index=True).drop_duplicates("sample_id").head(8)

    segformer_res = _smoke_test_architecture("configs/models/segformer_b0.yaml", sample_df, device, WORKSPACE_ROOT)
    unet_res = _smoke_test_architecture("configs/models/unet_resnet34.yaml", sample_df, device, WORKSPACE_ROOT)

    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    dur = time.perf_counter() - t0

    reports_dir = WORKSPACE_ROOT / "reports/phase4a"
    reports_dir.mkdir(parents=True, exist_ok=True)

    smoke_results = {
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "actual_samples_tested": int(len(sample_df)),
        "duration_seconds": round(dur, 2),
        "peak_traced_memory_mb": round(peak_mem / (1024 * 1024), 2),
        "segformer_b0": segformer_res,
        "unet_resnet34": unet_res,
    }
    with (reports_dir / "smoke_test_results.json").open("w", encoding="utf-8") as fh:
        json.dump(smoke_results, fh, indent=2)

    arch_summary = {
        "segformer_b0": {
            "total_parameters": segformer_res["total_parameters"],
            "trainable_parameters": segformer_res["trainable_parameters"],
        },
        "unet_resnet34": {
            "total_parameters": unet_res["total_parameters"],
            "trainable_parameters": unet_res["trainable_parameters"],
        },
    }
    with (reports_dir / "model_architecture_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(arch_summary, fh, indent=2)

    readiness = {
        "phase": "4A",
        "smoke_tests_passed": bool(
            segformer_res["gradients_finite"]
            and unet_res["gradients_finite"]
            and segformer_res["checkpoint_equivalent"]
            and unet_res["checkpoint_equivalent"]
        ),
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "duration_seconds": round(dur, 2),
        "peak_traced_memory_mb": round(peak_mem / (1024 * 1024), 2),
        "architectures": arch_summary,
    }
    with (WORKSPACE_ROOT / "data/metadata/phase4a_readiness.json").open("w", encoding="utf-8") as fh:
        json.dump(readiness, fh, indent=2)

    print(json.dumps(smoke_results, indent=2))


if __name__ == "__main__":
    main()
