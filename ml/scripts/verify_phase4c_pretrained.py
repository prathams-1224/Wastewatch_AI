"""Phase 4C.1 pretrained model initialization verification on GPU (no full training)."""

from __future__ import annotations

import gc
import json
import os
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
from ml.models.model_factory import build_model, count_parameters
from ml.training.checkpointing import load_checkpoint, save_checkpoint
from ml.training.device import select_device
from ml.training.losses import build_loss
from ml.training.reproducibility import set_deterministic_seed


def _clear_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _verify_pretrained_model(
    pretrained_cfg_path: str,
    scratch_cfg_path: str,
    sample_df: pd.DataFrame,
    device: torch.device,
    temp_ckpt_dir: Path,
) -> dict[str, Any]:
    set_deterministic_seed(42)
    t0 = time.perf_counter()

    # 1. Build pretrained model from config (pretrained=None reads YAML pretrained: true)
    model, mcfg = build_model(WORKSPACE_ROOT / pretrained_cfg_path, pretrained=None, local_files_only=True)
    # Also build scratch reference on CPU briefly to verify backbone weights actually differ from random init
    scratch_model, _ = build_model(WORKSPACE_ROOT / scratch_cfg_path, pretrained=None)

    if mcfg["name"] == "segformer_b0":
        enc_pretrained = dict(model.model.segformer.named_parameters())
        enc_scratch = dict(scratch_model.model.segformer.named_parameters())
        dec_params = list(model.model.decode_head.parameters())
        loading_info = model.loading_info
    else:
        enc_pretrained = dict(model.model.encoder.named_parameters())
        enc_scratch = dict(scratch_model.model.encoder.named_parameters())
        dec_params = list(model.model.decoder.parameters()) + list(model.model.segmentation_head.parameters())
        loading_info = None

    # Compare encoder parameter tensors against scratch initialization
    max_enc_diff = max(
        float((enc_pretrained[k].detach().cpu() - enc_scratch[k].detach().cpu()).abs().max().item())
        for k in enc_pretrained
    )
    encoder_weights_loaded = max_enc_diff > 1e-4
    decoder_trainable_count = sum(p.numel() for p in dec_params if p.requires_grad)
    decoder_total_count = sum(p.numel() for p in dec_params)
    del scratch_model, enc_pretrained, enc_scratch

    model.to(device)
    params = count_parameters(model)

    # 2. Real 512x512 WastePNOA sample
    norm = mcfg["normalization"]
    ds = WastePNOATorchDataset(
        sample_df,
        workspace_root=WORKSPACE_ROOT,
        mean=norm["mean"],
        std=norm["std"],
        augment=False,
        seed=42,
        target_size=None,
        expected_shape=(512, 512),
    )
    batch = next(iter(DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)))
    imgs = batch["image"].to(device)
    msks = batch["mask"].to(device)

    criterion = build_loss(
        {"name": "ce_plus_foreground_dice", "ce_weight": 0.5, "dice_weight": 0.5, "ignore_index": 255}
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=use_amp):
        logits = model(imgs)
        loss = criterion(logits, msks)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad_finite = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    scaler.step(optimizer)
    scaler.update()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        peak_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)
    else:
        peak_alloc_mib = 0.0
        peak_res_mib = 0.0

    # 3. Save & restore temporary pretrained-init checkpoint
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
        ref_out_before = model(imgs).float().clone()

    ckpt_path = temp_ckpt_dir / f"{mcfg['name']}_pretrained_init.pt"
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

    model_restored, _ = build_model(WORKSPACE_ROOT / pretrained_cfg_path, pretrained=False)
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

    result = {
        "model_name": mcfg["name"],
        "config_path": pretrained_cfg_path,
        "pretrained_flag": bool(model.pretrained),
        "encoder_weights_loaded": encoder_weights_loaded,
        "encoder_max_diff_vs_scratch": round(max_enc_diff, 6),
        "loading_info": loading_info,
        **params,
        "decoder_and_head_total_parameters": int(decoder_total_count),
        "decoder_and_head_trainable_parameters": int(decoder_trainable_count),
        "sample_id": str(batch["sample_id"][0]),
        "output_shape": [int(v) for v in logits.shape],
        "logits_finite": bool(torch.isfinite(logits).all().item()),
        "loss_value": round(float(loss.item()), 6),
        "loss_finite": bool(torch.isfinite(loss).item()),
        "gradients_finite": grad_finite,
        "peak_allocated_vram_mib": peak_alloc_mib,
        "peak_reserved_vram_mib": peak_res_mib,
        "checkpoint_path": ckpt_path.relative_to(WORKSPACE_ROOT).as_posix(),
        "checkpoint_max_abs_diff": ckpt_max_diff,
        "checkpoint_consistent": ckpt_max_diff < 1e-5,
        "duration_sec": round(time.perf_counter() - t0, 4),
    }

    del model, model_restored, optimizer, opt_restored, scaler, scaler_restored
    del logits, loss, ref_out_before, ref_out_after, imgs, msks, criterion, ds
    _clear_cuda(device)
    return result


def main() -> None:
    device = select_device(prefer_gpu=True)
    train_df = pd.read_csv(WORKSPACE_ROOT / "data/splits/spatial_train.csv")
    fg_df = train_df[train_df["has_waste"] & train_df["has_leachate"]]
    sample_df = fg_df.head(1).copy()

    temp_ckpt_dir = WORKSPACE_ROOT / "reports/phase4c/temp_checkpoints"
    temp_ckpt_dir.mkdir(parents=True, exist_ok=True)

    segformer_res = _verify_pretrained_model(
        "configs/models/segformer_b0_pretrained.yaml",
        "configs/models/segformer_b0.yaml",
        sample_df,
        device,
        temp_ckpt_dir,
    )
    unet_res = _verify_pretrained_model(
        "configs/models/unet_resnet34_pretrained.yaml",
        "configs/models/unet_resnet34.yaml",
        sample_df,
        device,
        temp_ckpt_dir,
    )

    payload = {
        "phase": "4C.1",
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "segformer_b0": segformer_res,
        "unet_resnet34": unet_res,
    }
    out_path = WORKSPACE_ROOT / "reports/phase4c/pretrained_initialization_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
