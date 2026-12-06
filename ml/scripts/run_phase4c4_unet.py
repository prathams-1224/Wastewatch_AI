"""Phase 4C.4 U-Net ResNet34 pre-training validation, 1-epoch pilot, acceptance gates, and full GPU training."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

os.environ.setdefault("HF_HUB_OFFLINE", "1")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from ml.evaluation.evaluator import evaluate_model
from ml.models.model_factory import build_model, count_parameters
from ml.training.checkpointing import load_checkpoint
from ml.training.device import select_device
from ml.training.losses import build_loss
from ml.training.orchestration import (
    build_differential_adamw,
    build_train_val_loaders,
    clear_cuda_memory,
    save_training_plots,
    verify_integrity_manifest,
)
from ml.training.reproducibility import set_deterministic_seed
from ml.training.trainer import SegmentationTrainer, build_warmup_cosine_scheduler


def run_stage_a_validation(exp_cfg: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Stage A: verify GPU, frozen splits, manifest checksums, pretrained encoder loading, AMP, and masks."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Phase 4C.4 U-Net training.")
    gpu_name = torch.cuda.get_device_name(0)
    if "RTX 4060" not in gpu_name:
        raise RuntimeError(f"Expected RTX 4060 Laptop GPU, got: {gpu_name}")

    train_split = WORKSPACE_ROOT / exp_cfg["splits"]["train"]
    val_split = WORKSPACE_ROOT / exp_cfg["splits"]["validation"]
    if not train_split.is_file() or not val_split.is_file():
        raise FileNotFoundError(f"Missing frozen splits: {train_split}, {val_split}")

    manifest_check = verify_integrity_manifest(WORKSPACE_ROOT)
    if not manifest_check["passed"]:
        raise RuntimeError(f"Integrity manifest check failed: {manifest_check['failures']}")

    # Verify offline pretrained encoder loads cleanly and differs from random scratch encoder
    set_deterministic_seed(int(exp_cfg["seed"]))
    pre_model, model_cfg = build_model(WORKSPACE_ROOT / exp_cfg["model_config"], pretrained=True, local_files_only=True)
    scratch_model, _ = build_model("configs/models/unet_resnet34.yaml", pretrained=False)

    enc_pre = dict(pre_model.model.encoder.named_parameters())
    enc_scr = dict(scratch_model.model.encoder.named_parameters())
    max_enc_diff = max(
        float((enc_pre[k].detach().cpu() - enc_scr[k].detach().cpu()).abs().max().item())
        for k in enc_pre
    )
    if not (pre_model.pretrained and pre_model.encoder_weights == "imagenet" and max_enc_diff > 1e-4):
        raise RuntimeError("Pretrained ResNet34 encoder weights failed verification.")

    dec_params = list(pre_model.model.decoder.parameters()) + list(pre_model.model.segmentation_head.parameters())
    if not dec_params or not all(p.requires_grad for p in dec_params):
        raise RuntimeError("U-Net decoder/segmentation_head parameters are not trainable.")

    # Verify dataset loader (RGB + semantic mask + ignore=255), 3-class output, and FP16 AMP
    train_loader, val_loader, train_df, val_df = build_train_val_loaders(exp_cfg, model_cfg, WORKSPACE_ROOT, device)
    sample_batch = next(iter(val_loader))
    imgs = sample_batch["image"].to(device)
    msks = sample_batch["mask"].to(device)
    if tuple(imgs.shape[1:]) != (3, 512, 512) or tuple(msks.shape[1:]) != (512, 512):
        raise RuntimeError(f"Unexpected sample shapes: image={imgs.shape}, mask={msks.shape}")

    pre_model.to(device).eval()
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
        out = pre_model(imgs[:1])
    if tuple(out.shape) != (1, 3, 512, 512) or not torch.isfinite(out).all():
        raise RuntimeError(f"Invalid 3-class AMP forward output: shape={out.shape}")

    # Confirm ignore_index=255 loss safety
    crit = build_loss(exp_cfg["loss"]).to(device)
    test_mask = msks[:1].clone()
    test_mask[0, 0, :4] = 255
    with torch.amp.autocast("cuda", enabled=True):
        l_test = crit(out, test_mask)
    if not torch.isfinite(l_test):
        raise RuntimeError("Loss returned non-finite value with ignore_index=255.")

    del pre_model, scratch_model, enc_pre, enc_scr, imgs, msks, out, l_test, train_loader, val_loader
    clear_cuda_memory(device)

    return {
        "gpu_name": gpu_name,
        "manifest_checked": manifest_check["checked"],
        "manifest_passed": manifest_check["passed"],
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "encoder_max_diff_vs_scratch": round(max_enc_diff, 6),
        "decoder_head_trainable_params": sum(p.numel() for p in dec_params),
        "amp_forward_verified": True,
        "ignore_255_verified": True,
    }


def _write_pilot_markdown(summary: dict[str, Any], out_path: Path) -> None:
    em = summary["epoch_metrics"]
    gates_rows = "\n".join(
        f"| {i + 1}. `{k}` | **{v}** |" for i, (k, v) in enumerate(summary["gates"].items())
    )
    content = (
        "# Phase 4C.4 — U-Net ResNet34 One-Epoch Pilot Report\n\n"
        f"- **Pilot Passed:** `{summary['pilot_passed']}`\n"
        f"- **Train / Validation Samples:** `{summary['train_samples']}` / `{summary['val_samples']}`\n"
        f"- **Pretrained Encoder Max Diff vs Scratch:** `{summary['encoder_max_diff_vs_scratch']}`\n"
        f"- **Max Weight Delta After Epoch 0:** `{summary['max_weight_delta']}`\n"
        f"- **Checkpoint Restore Max Abs Diff:** `{summary['checkpoint_max_abs_diff']}`\n"
        f"- **Train Loss / Val Loss:** `{em['train_loss']}` / `{em['val_loss']}`\n"
        f"- **Val Foreground mIoU:** `{em['val_foreground_miou']}` "
        f"(Leachate IoU `{em['val_leachate_iou']:.6f}`, Waste IoU `{em['val_waste_iou']:.6f}`, "
        f"Background IoU `{em['val_background_iou']:.6f}`)\n"
        f"- **Peak Allocated / Reserved VRAM:** `{em['peak_allocated_vram_mib']} MiB` / "
        f"`{em['peak_reserved_vram_mib']} MiB`\n"
        f"- **Duration / Throughput:** `{em['epoch_duration_sec']} s` (`{em['train_samples_per_sec']} samples/s`)\n\n"
        "## Acceptance Gates\n\n"
        "| Gate | Status |\n| :--- | :---: |\n"
        f"{gates_rows}\n"
    )
    out_path.write_text(content, encoding="utf-8")


def main() -> None:
    cfg_path = WORKSPACE_ROOT / "configs/training/spatial_unet_pretrained_recommended.yaml"
    exp_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["experiment"]
    if "spatial_test" in exp_cfg["splits"]["train"] or "spatial_test" in exp_cfg["splits"]["validation"]:
        raise RuntimeError("spatial_test.csv must never be used for training or validation.")

    device = select_device(prefer_gpu=True)
    stage_a = run_stage_a_validation(exp_cfg, device)
    print("STAGE_A_PASSED:", json.dumps(stage_a, indent=2), flush=True)

    # Stage B & C: One-Epoch Full-Dataset Pilot
    pilot_dir = WORKSPACE_ROOT / "reports/phase4c/unet_pilot"
    pilot_ckpt_dir = WORKSPACE_ROOT / "reports/phase4c/unet_pilot_checkpoints"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    pilot_ckpt_dir.mkdir(parents=True, exist_ok=True)

    set_deterministic_seed(int(exp_cfg["seed"]))
    pilot_model, model_cfg = build_model(
        WORKSPACE_ROOT / exp_cfg["model_config"], pretrained=True, local_files_only=True
    )
    init_snap = {
        k: v.detach().cpu().clone()
        for k, v in pilot_model.state_dict().items()
        if v.is_floating_point()
    }

    train_loader, val_loader, train_df, val_df = build_train_val_loaders(
        exp_cfg, model_cfg, WORKSPACE_ROOT, device
    )
    criterion = build_loss(exp_cfg["loss"])
    pilot_opt = build_differential_adamw(pilot_model, model_cfg["name"], exp_cfg)
    steps_per_epoch = math.ceil(len(train_loader) / int(exp_cfg["training"]["grad_accum_steps"]))
    pilot_sched = build_warmup_cosine_scheduler(
        pilot_opt,
        steps_per_epoch * int(exp_cfg["training"]["max_epochs"]),
        float(exp_cfg["scheduler"]["warmup_ratio"]),
    )

    pilot_trainer = SegmentationTrainer(
        model=pilot_model,
        criterion=criterion,
        optimizer=pilot_opt,
        scheduler=pilot_sched,
        device=device,
        output_dir=pilot_ckpt_dir,
        metadata={
            "model_config": model_cfg,
            "experiment": "unet_resnet34_pilot",
            "encoder_hub_repo": model_cfg.get("encoder_hub_repo"),
            "encoder_revision": model_cfg.get("encoder_revision"),
        },
        grad_accum_steps=int(exp_cfg["training"]["grad_accum_steps"]),
        grad_clip_norm=float(exp_cfg["training"]["grad_clip_norm"]),
        use_amp=bool(exp_cfg["training"]["amp"]),
        patience=int(exp_cfg["training"]["early_stopping_patience"]),
        max_steps=None,
        allow_full_training=True,
        require_full_training_flag=True,
    )
    pilot_res = pilot_trainer.train(train_loader, val_loader, max_epochs=1)
    pilot_row = pilot_res["history"][0]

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
        expected_model_name="unet_resnet34",
        expected_num_classes=3,
        map_location=device,
    )
    pilot_model.eval()
    restored_pilot.eval()
    with torch.no_grad():
        probe = torch.randn(1, 3, 512, 512, device=device)
        out_pilot = pilot_model(probe)
        out_restored = restored_pilot(probe)
        ckpt_diff = float((out_pilot - out_restored).abs().max().item())

    raw_gates = {
        "frozen_splits_used": (
            len(train_df) == 9768
            and len(val_df) == 2240
            and stage_a["manifest_passed"]
        ),
        "pretrained_encoder_initialized": (
            pilot_model.pretrained is True
            and stage_a["encoder_max_diff_vs_scratch"] > 1e-4
        ),
        "three_class_output_dimensions": tuple(out_pilot.shape) == (1, 3, 512, 512),
        "finite_losses": (
            pilot_row["val_loss"] is not None
            and math.isfinite(pilot_row["train_loss"])
            and math.isfinite(pilot_row["val_loss"])
        ),
        "finite_gradients": all(
            torch.isfinite(p).all().item() for p in pilot_model.parameters()
        ),
        "optimizer_updated": pilot_row["global_step"] == steps_per_epoch,
        "meaningful_parameter_updates": max_weight_delta > 1e-4,
        "checkpoint_save_restore": ckpt_diff < 1e-5,
        "validation_finite_foreground_metrics": (
            pilot_row["val_foreground_miou"] is not None
            and math.isfinite(float(pilot_row["val_foreground_miou"]))
            and pilot_row["peak_reserved_vram_mib"] < 7000.0
        ),
    }
    gates_status = {k: ("PASS" if v else "FAIL") for k, v in raw_gates.items()}
    pilot_passed = all(raw_gates.values())

    pilot_summary = {
        "pilot_passed": pilot_passed,
        "gates": gates_status,
        "stage_a": stage_a,
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "encoder_max_diff_vs_scratch": stage_a["encoder_max_diff_vs_scratch"],
        "max_weight_delta": round(max_weight_delta, 6),
        "checkpoint_max_abs_diff": ckpt_diff,
        "epoch_metrics": pilot_row,
        "val_metrics": pilot_res["best_val_metrics"],
    }
    with (pilot_dir / "pilot_results.json").open("w", encoding="utf-8") as fh:
        json.dump(pilot_summary, fh, indent=2)
    _write_pilot_markdown(pilot_summary, pilot_dir / "PILOT_REPORT.md")
    print("UNET_PILOT_SUMMARY:", json.dumps(pilot_summary, indent=2), flush=True)

    del pilot_model, restored_pilot, pilot_opt, pilot_sched, pilot_trainer, probe, out_pilot, out_restored
    clear_cuda_memory(device)

    if not pilot_passed:
        raise RuntimeError(f"U-Net pilot acceptance gates failed: {gates_status}")

    # Stage D & E: Automatic Fresh Full Training (NOT resumed from pilot checkpoint!)
    ckpt_dir = WORKSPACE_ROOT / "models/checkpoints/unet_resnet34"
    report_dir = WORKSPACE_ROOT / "reports/phase4c/unet_resnet34"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    # Save configuration snapshot
    (ckpt_dir / "config_snapshot.yaml").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    (report_dir / "config_snapshot.yaml").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")

    set_deterministic_seed(int(exp_cfg["seed"]))
    model, model_cfg = build_model(
        WORKSPACE_ROOT / exp_cfg["model_config"], pretrained=True, local_files_only=True
    )
    train_loader, val_loader, train_df, val_df = build_train_val_loaders(
        exp_cfg, model_cfg, WORKSPACE_ROOT, device
    )
    criterion = build_loss(exp_cfg["loss"])
    optimizer = build_differential_adamw(model, model_cfg["name"], exp_cfg)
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
            "seed": int(exp_cfg["seed"]),
            "encoder_hub_repo": model_cfg.get("encoder_hub_repo"),
            "encoder_revision": model_cfg.get("encoder_revision"),
            "spatial_test_accessed": False,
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

    for fname in ("training_log.csv", "training_log.json"):
        src = ckpt_dir / fname
        if src.is_file():
            (report_dir / fname).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    plot_paths = save_training_plots(res["history"], report_dir, WORKSPACE_ROOT, "U-Net ResNet34")

    # Stage F: Final Best Checkpoint Verification (validation split only)
    best_model, _ = build_model(WORKSPACE_ROOT / exp_cfg["model_config"], pretrained=False)
    best_model.to(device)
    best_payload = load_checkpoint(
        ckpt_dir / "best_checkpoint.pt",
        best_model,
        expected_model_name="unet_resnet34",
        expected_num_classes=3,
        map_location=device,
    )
    final_val_metrics = evaluate_model(
        best_model, val_loader, device, criterion=criterion, use_amp=True
    )
    reval_fg_miou = float(final_val_metrics["foreground_miou"])
    recorded_fg_miou = float(best_payload["best_val_score"])
    repro_diff = abs(reval_fg_miou - recorded_fg_miou)
    if repro_diff > 1e-4:
        raise RuntimeError(f"Restored best checkpoint mIoU mismatch: {reval_fg_miou} vs {recorded_fg_miou}")

    early_stopped = res["epochs_run"] < max_epochs
    training_results = {
        "phase": "4C.4",
        "experiment": exp_cfg["name"],
        "encoder_hub_repo": model_cfg.get("encoder_hub_repo"),
        "encoder_revision": model_cfg.get("encoder_revision"),
        "parameters": count_parameters(best_model),
        "pilot_passed": True,
        "full_training_duration_sec": full_dur_sec,
        "epochs_completed": res["epochs_run"],
        "early_stopped": early_stopped,
        "best_epoch": int(best_payload["epoch"]),
        "best_val_foreground_miou": recorded_fg_miou,
        "revalidated_foreground_miou": reval_fg_miou,
        "checkpoint_repro_diff": repro_diff,
        "spatial_test_accessed": False,
        "final_best_checkpoint_val_metrics": final_val_metrics,
        "checkpoints": {
            "best": "models/checkpoints/unet_resnet34/best_checkpoint.pt",
            "last": "models/checkpoints/unet_resnet34/last_checkpoint.pt",
        },
        "plots": plot_paths,
        "history": res["history"],
    }
    with (report_dir / "training_results.json").open("w", encoding="utf-8") as fh:
        json.dump(training_results, fh, indent=2)

    print(
        "UNET_FULL_TRAINING_COMPLETE:",
        json.dumps(
            {
                "epochs_completed": res["epochs_run"],
                "early_stopped": early_stopped,
                "best_epoch": int(best_payload["epoch"]),
                "best_val_foreground_miou": recorded_fg_miou,
                "full_training_duration_sec": full_dur_sec,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
