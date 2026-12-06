"""Phase 4D.1 Temporal Generalization Experiment (Unseen Sites, 2018-2020 Train -> 2021-2023 Test)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import torch
import yaml
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

os.environ.setdefault("HF_HUB_OFFLINE", "1")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from ml.datasets.image_mask_loader import _extract_rgb_and_valid, load_image_and_mask
from ml.datasets.split_validation import audit_split_leakage, compute_split_statistics
from ml.datasets.torch_dataset import WastePNOATorchDataset
from ml.evaluation.bootstrap_metrics import single_model_group_bootstrap
from ml.evaluation.evaluator import evaluate_model
from ml.evaluation.geographic_metrics import aggregate_confusion_matrices
from ml.evaluation.segmentation_metrics import (
    compute_metrics_from_confusion_matrix,
    update_confusion_matrix,
)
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


TEMPORAL_SPLIT_FILES = {
    "train": "data/splits/temporal_unseen_site_train.csv",
    "validation": "data/splits/temporal_unseen_site_validation.csv",
    "test": "data/splits/temporal_unseen_site_test.csv",
}

EXPECTED_TEMPORAL_COUNTS = {
    "train": {"images": 4298, "leakage_groups": 74, "waste_images": 429, "years": {2018, 2019, 2020}},
    "validation": {"images": 985, "leakage_groups": 22, "waste_images": 100, "years": {2018, 2019, 2020}},
    "test": {"images": 2071, "leakage_groups": 30, "waste_images": 125, "years": {2021, 2022, 2023}},
}

CLASS_COLORS = {
    0: (20, 20, 20),       # Background
    1: (0, 140, 255),      # Leachate pond (blue)
    2: (255, 65, 54),      # Waste pile (red)
    255: (140, 140, 140),  # Ignore (gray)
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_temporal_year_restrictions(splits: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Verify train/validation use 2018-2020 only and test uses 2021-2023 only."""
    train_years = {int(y) for y in splits["train"]["acquisition_year"].unique()}
    val_years = {int(y) for y in splits["validation"]["acquisition_year"].unique()}
    test_years = {int(y) for y in splits["test"]["acquisition_year"].unique()}
    train_ok = train_years.issubset({2018, 2019, 2020}) and bool(train_years)
    val_ok = val_years.issubset({2018, 2019, 2020}) and bool(val_years)
    test_ok = test_years.issubset({2021, 2022, 2023}) and bool(test_years)
    strictly_ordered = max(train_years | val_years) < min(test_years)
    return {
        "passed": bool(train_ok and val_ok and test_ok and strictly_ordered),
        "train_years": sorted(train_years),
        "validation_years": sorted(val_years),
        "test_years": sorted(test_years),
        "train_years_restricted_2018_2020": train_ok,
        "validation_years_restricted_2018_2020": val_ok,
        "test_years_restricted_2021_2023": test_ok,
        "strict_temporal_ordering": strictly_ordered,
    }


def audit_temporal_unseen_site_splits(
    workspace_root: Path,
    report_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all 10 Task A temporal split integrity and anti-leakage verification checks."""
    integrity = verify_integrity_manifest(workspace_root)
    integ_df = pd.read_csv(workspace_root / "data/metadata/dataset_integrity_manifest.csv")
    integ_hashes = dict(zip(integ_df["rel_path"], integ_df["sha256"]))
    split_checksums = {}
    all_manifests_in_integrity = True
    for name, rel_p in TEMPORAL_SPLIT_FILES.items():
        p = workspace_root / rel_p
        if not p.is_file() or rel_p not in integ_hashes:
            all_manifests_in_integrity = False
        else:
            split_checksums[rel_p] = {
                "expected_sha256": str(integ_hashes[rel_p]),
                "actual_raw_sha256": sha256_file(p),
                "matched_in_manifest": bool(integrity["passed"]),
            }

    dfs = {k: pd.read_csv(workspace_root / rel_p) for k, rel_p in TEMPORAL_SPLIT_FILES.items()}
    leakage = audit_split_leakage(dfs, allow_group_overlap=False)
    stats = compute_split_statistics(dfs)
    year_check = verify_temporal_year_restrictions(dfs)

    within_split_unique = {k: bool(df["sample_id"].is_unique) for k, df in dfs.items()}
    all_ids = [set(df["sample_id"].astype(str)) for df in dfs.values()]
    cross_sample_overlap = (
        len(all_ids[0] & all_ids[1])
        + len(all_ids[0] & all_ids[2])
        + len(all_ids[1] & all_ids[2])
    )
    sample_id_uniqueness_ok = all(within_split_unique.values()) and cross_sample_overlap == 0

    missing_files: list[str] = []
    mask_values_seen: set[int] = set()
    invalid_status_rows = 0
    for split_name, df in dfs.items():
        for row in df.itertuples(index=False):
            img_p = workspace_root / str(row.image_path)
            if not img_p.is_file():
                missing_files.append(f"{split_name}:image:{row.image_path}")
            status = str(row.annotation_status)
            if status not in ("valid_foreground_annotation", "valid_background_only"):
                invalid_status_rows += 1
            if pd.notna(row.semantic_mask_path) and str(row.semantic_mask_path):
                m_p = workspace_root / str(row.semantic_mask_path)
                if not m_p.is_file():
                    missing_files.append(f"{split_name}:mask:{row.semantic_mask_path}")
                else:
                    with Image.open(m_p) as m_img:
                        mask_values_seen.update(int(v) for v in np.unique(np.asarray(m_img)))

    # Verify alpha->255 ignore handling using an image containing partial invalid pixels (if any exist)
    loaded_classes_seen: set[int] = set(mask_values_seen)
    partial_rows = pd.concat(dfs.values(), ignore_index=True)
    partial_rows = partial_rows[partial_rows["valid_pixel_count"] < 262144]
    if not partial_rows.empty:
        sample_row = partial_rows.iloc[0]
        loaded = load_image_and_mask(
            image_path=sample_row["image_path"],
            semantic_mask_path=sample_row["semantic_mask_path"] if pd.notna(sample_row["semantic_mask_path"]) else "",
            annotation_status=str(sample_row["annotation_status"]),
            workspace_root=workspace_root,
            expected_shape=(512, 512),
        )
        loaded_classes_seen.update(int(v) for v in np.unique(loaded["mask"]))

    raw_mask_ok = mask_values_seen.issubset({0, 1, 2}) and mask_values_seen == {0, 1, 2}
    loaded_mask_ok = loaded_classes_seen.issubset({0, 1, 2, 255})

    expected_count_checks: dict[str, Any] = {}
    all_expected_match = True
    for split_name, exp in EXPECTED_TEMPORAL_COUNTS.items():
        s = stats[split_name]
        matches = (
            s["total_images"] == exp["images"]
            and s["leakage_groups"] == exp["leakage_groups"]
            and s["waste_images"] == exp["waste_images"]
            and {int(y) for y in s["years"]} == exp["years"]
        )
        if not matches:
            all_expected_match = False
        expected_count_checks[split_name] = {
            "expected": {
                "images": exp["images"],
                "leakage_groups": exp["leakage_groups"],
                "waste_images": exp["waste_images"],
                "years": sorted(exp["years"]),
            },
            "actual": {
                "images": s["total_images"],
                "leakage_groups": s["leakage_groups"],
                "waste_images": s["waste_images"],
                "years": sorted(int(y) for y in s["years"]),
            },
            "matches_expected": matches,
        }

    checks = {
        "1_frozen_split_checksums": bool(integrity["passed"] and all_manifests_in_integrity),
        "2_sample_id_uniqueness": bool(sample_id_uniqueness_ok),
        "3_leakage_group_independence": len(leakage["cross_split_leakage_group_leaks"]) == 0,
        "4_physical_site_independence": len(leakage["cross_split_physical_site_leaks"]) == 0,
        "5_landfill_id_independence": len(leakage["cross_split_landfill_id_leaks"]) == 0,
        "6_duplicate_group_independence": len(leakage["cross_split_duplicate_group_leaks"]) == 0,
        "7_geographic_footprint_leakage_free": leakage["cross_split_footprint_overlaps"] == 0,
        "8_acquisition_year_restrictions": bool(year_check["passed"]),
        "9_all_files_exist": len(missing_files) == 0 and invalid_status_rows == 0,
        "10_annotation_classes_preserved": bool(raw_mask_ok and loaded_mask_ok),
    }

    audit_passed = all(checks.values()) and all_expected_match
    report: dict[str, Any] = {
        "audit_passed": audit_passed,
        "all_expected_counts_match": all_expected_match,
        "checks": checks,
        "expected_vs_actual_counts": expected_count_checks,
        "integrity_manifest": integrity,
        "split_checksums": split_checksums,
        "leakage_audit": leakage,
        "year_restrictions": year_check,
        "split_statistics": stats,
        "sample_id_uniqueness": {"within_split": within_split_unique, "cross_split_overlap": cross_sample_overlap},
        "missing_files_count": len(missing_files),
        "missing_files_sample": missing_files[:10],
        "raw_mask_values_seen": sorted(mask_values_seen),
        "loaded_mask_values_seen": sorted(loaded_classes_seen),
    }

    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        with (report_dir / "split_audit.json").open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        _write_split_audit_markdown(report, report_dir / "SPLIT_AUDIT_REPORT.md")
    return report


def _write_split_audit_markdown(audit: dict[str, Any], out_path: Path) -> None:
    check_rows = "\n".join(
        f"| `{k}` | **{'PASS' if v else 'FAIL'}** |" for k, v in audit["checks"].items()
    )
    stat_rows = []
    for sname in ("train", "validation", "test"):
        s = audit["split_statistics"][sname]
        stat_rows.append(
            f"| `{sname}` | {s['total_images']:,} | {s['leakage_groups']} | {s['physical_sites']} "
            f"| {s['waste_images']} | {s['leachate_images']} | {s['foreground_images']} "
            f"| {', '.join(sorted(s['years'].keys()))} |"
        )
    content = (
        "# Phase 4D.1 Temporal Split Integrity Audit Report\n\n"
        f"- **Overall Verdict:** **{'PASSED' if audit['audit_passed'] else 'FAILED'}**\n"
        f"- **Expected Counts Matched:** `{audit['all_expected_counts_match']}`\n"
        f"- **Manifest Checksums Verified:** `{audit['integrity_manifest']['checked']}` entries, `0` failures\n"
        f"- **Cross-Split Leakage / Footprint Overlaps:** `{audit['leakage_audit']['cross_split_footprint_overlaps']}`\n"
        f"- **Mask Classes Seen:** raw PNGs `{audit['raw_mask_values_seen']}`, loaded with alpha ignore `{audit['loaded_mask_values_seen']}`\n\n"
        "## Mandatory Check Summary\n\n"
        "| Check | Status |\n| :--- | :---: |\n"
        f"{check_rows}\n\n"
        "## Verified Split Statistics\n\n"
        "| Split | Images | Leakage Groups | Physical Sites | Waste Imgs | Leachate Imgs | FG Imgs | Years |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        + "\n".join(stat_rows)
        + "\n"
    )
    out_path.write_text(content, encoding="utf-8")


def run_stage1_preflight(
    exp_cfg: dict[str, Any],
    device: torch.device,
    report_dir: Path,
) -> dict[str, Any]:
    """Stage 1: verify CUDA, split audit, offline pretrained MiT-B0 weights, and train/val loading."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Phase 4D.1 temporal SegFormer-B0 training.")
    gpu_name = torch.cuda.get_device_name(0)

    if "test" in exp_cfg.get("splits", {}):
        raise RuntimeError("Temporal training configuration must NOT reference a test split.")

    split_audit = audit_temporal_unseen_site_splits(WORKSPACE_ROOT, report_dir=report_dir)
    if not split_audit["audit_passed"]:
        raise RuntimeError(f"Temporal split integrity audit failed: {split_audit['checks']}")

    set_deterministic_seed(int(exp_cfg["seed"]))
    pre_model, model_cfg = build_model(
        WORKSPACE_ROOT / exp_cfg["model_config"], pretrained=True, local_files_only=True
    )
    scratch_model, _ = build_model(WORKSPACE_ROOT / "configs/models/segformer_b0.yaml", pretrained=False)
    enc_pre = dict(pre_model.model.segformer.named_parameters())
    enc_scr = dict(scratch_model.model.segformer.named_parameters())
    max_enc_diff = max(
        float((enc_pre[k].detach().cpu() - enc_scr[k].detach().cpu()).abs().max().item())
        for k in enc_pre
    )
    if not (pre_model.pretrained and max_enc_diff > 1e-4):
        raise RuntimeError("Offline pretrained MiT-B0 encoder verification failed.")

    dec_params = list(pre_model.model.decode_head.parameters())
    if not dec_params or not all(p.requires_grad for p in dec_params):
        raise RuntimeError("SegFormer decode_head parameters are not trainable.")

    train_loader, val_loader, train_df, val_df = build_train_val_loaders(
        exp_cfg, model_cfg, WORKSPACE_ROOT, device
    )
    sample_batch = next(iter(val_loader))
    imgs = sample_batch["image"].to(device)
    msks = sample_batch["mask"].to(device)
    if tuple(imgs.shape[1:]) != (3, 512, 512) or tuple(msks.shape[1:]) != (512, 512):
        raise RuntimeError(f"Unexpected tensor dimensions: {imgs.shape}, {msks.shape}")

    pre_model.to(device).eval()
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
        out = pre_model(imgs[:1])
    if tuple(out.shape) != (1, 3, 512, 512) or not torch.isfinite(out).all():
        raise RuntimeError(f"Invalid 3-class AMP output: {out.shape}")

    crit = build_loss(exp_cfg["loss"]).to(device)
    test_mask = msks[:1].clone()
    test_mask[0, 0, :4] = 255
    with torch.amp.autocast("cuda", enabled=True):
        l_test = crit(out, test_mask)
    if not torch.isfinite(l_test):
        raise RuntimeError("Non-finite loss on ignore_index=255 probe.")

    del pre_model, scratch_model, enc_pre, enc_scr, imgs, msks, out, l_test, train_loader, val_loader
    clear_cuda_memory(device)
    return {
        "gpu_name": gpu_name,
        "gpu_total_vram_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 2),
        "split_audit_passed": split_audit["audit_passed"],
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "encoder_max_diff_vs_scratch": round(max_enc_diff, 6),
        "decode_head_trainable_params": int(sum(p.numel() for p in dec_params)),
        "pretrained_checkpoint": model_cfg.get("pretrained_checkpoint"),
        "pretrained_revision": model_cfg.get("pretrained_revision"),
        "no_test_split_loaded": True,
    }


def _check_one_batch_grad_finiteness(
    model: torch.nn.Module,
    batch: dict[str, Any],
    criterion: torch.nn.Module,
    device: torch.device,
) -> bool:
    """Verify backward gradients are finite on an actual training batch without stepping optimizer."""
    model.train()
    model.zero_grad(set_to_none=True)
    imgs = batch["image"].to(device)
    msks = batch["mask"].to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        logits = model(imgs)
        loss = criterion(logits, msks)
    loss.backward()
    finite = all(
        torch.isfinite(p.grad).all().item()
        for p in model.parameters()
        if p.grad is not None
    )
    model.zero_grad(set_to_none=True)
    return bool(math.isfinite(float(loss.item())) and finite)


def run_stage2_3_pilot(
    exp_cfg: dict[str, Any],
    stage1: dict[str, Any],
    device: torch.device,
    report_dir: Path,
) -> dict[str, Any]:
    """Stage 2 & 3: one-epoch full temporal-train/val pilot and 12 acceptance gates."""
    pilot_ckpt_dir = report_dir / "pilot_checkpoints"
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

    # Probe exact gradient finiteness on one real temporal batch before 1-epoch pilot starts
    probe_batch = next(iter(train_loader))
    pilot_model.to(device)
    single_batch_grads_finite = _check_one_batch_grad_finiteness(pilot_model, probe_batch, criterion, device)

    optimizer = build_differential_adamw(pilot_model, model_cfg["name"], exp_cfg)
    steps_per_epoch = math.ceil(len(train_loader) / int(exp_cfg["training"]["grad_accum_steps"]))
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        steps_per_epoch * int(exp_cfg["training"]["max_epochs"]),
        float(exp_cfg["scheduler"]["warmup_ratio"]),
    )

    trainer = SegmentationTrainer(
        model=pilot_model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        output_dir=pilot_ckpt_dir,
        metadata={
            "model_config": model_cfg,
            "experiment": "temporal_unseen_site_segformer_b0_pilot",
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
    pilot_res = trainer.train(train_loader, val_loader, max_epochs=1)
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
        expected_model_name="segformer_b0",
        expected_num_classes=3,
        map_location=device,
    )
    pilot_model.eval()
    restored_pilot.eval()
    with torch.no_grad():
        probe_x = torch.randn(1, 3, 512, 512, device=device)
        out_pilot = pilot_model(probe_x)
        out_restored = restored_pilot(probe_x)
        ckpt_diff = float((out_pilot - out_restored).abs().max().item())

    params_finite = all(torch.isfinite(p).all().item() for p in pilot_model.parameters())
    raw_gates = {
        "1_split_integrity_passed": bool(stage1["split_audit_passed"]),
        "2_all_training_samples_loaded": (
            len(train_df) == 4298
            and len(train_loader.sampler) == 4298
            and pilot_row["global_step"] == steps_per_epoch
        ),
        "3_all_validation_samples_loaded": (
            len(val_df) == 985 and len(val_loader.dataset) == 985
        ),
        "4_pretrained_encoder_weights_loaded": bool(
            pilot_model.pretrained is True and stage1["encoder_max_diff_vs_scratch"] > 1e-4
        ),
        "5_three_class_output_shape_correct": tuple(out_pilot.shape) == (1, 3, 512, 512),
        "6_all_losses_finite": bool(
            pilot_row["val_loss"] is not None
            and math.isfinite(float(pilot_row["train_loss"]))
            and math.isfinite(float(pilot_row["val_loss"]))
        ),
        "7_gradients_finite": bool(single_batch_grads_finite and params_finite),
        "8_optimizer_updates_parameters": bool(
            pilot_row["global_step"] == steps_per_epoch and max_weight_delta > 1e-4
        ),
        "9_checkpoint_save_and_restore": bool(ckpt_diff < 1e-5),
        "10_validation_inference_succeeded": bool(
            pilot_row["val_foreground_miou"] is not None
            and math.isfinite(float(pilot_row["val_foreground_miou"]))
        ),
        "11_no_cuda_oom": bool(float(pilot_row["peak_reserved_vram_mib"]) < 7500.0),
        "12_no_temporal_test_data_access": bool(stage1["no_test_split_loaded"] and "test" not in exp_cfg["splits"]),
    }

    gates_status = {k: ("PASS" if v else "FAIL") for k, v in raw_gates.items()}
    pilot_passed = all(raw_gates.values())
    pilot_summary = {
        "pilot_passed": pilot_passed,
        "gates": gates_status,
        "stage1_preflight": stage1,
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "max_weight_delta": round(max_weight_delta, 6),
        "checkpoint_max_abs_diff": ckpt_diff,
        "epoch_metrics": pilot_row,
        "val_metrics": pilot_res["best_val_metrics"],
    }
    with (report_dir / "pilot_results.json").open("w", encoding="utf-8") as fh:
        json.dump(pilot_summary, fh, indent=2)

    del pilot_model, restored_pilot, optimizer, scheduler, trainer, probe_x, out_pilot, out_restored
    clear_cuda_memory(device)

    if not pilot_passed:
        raise RuntimeError(f"Phase 4D.1 pilot acceptance gates failed: {gates_status}")
    return pilot_summary


def run_task_d_full_training(
    cfg_path: Path,
    exp_cfg: dict[str, Any],
    device: torch.device,
    ckpt_dir: Path,
    report_dir: Path,
) -> dict[str, Any]:
    """Task D: launch a completely fresh full SegFormer-B0 temporal training run."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config_snapshot.yaml").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")
    (report_dir / "config_snapshot.yaml").write_text(cfg_path.read_text(encoding="utf-8"), encoding="utf-8")

    # Fresh deterministic initialization — never resumed from pilot checkpoint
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
    steps_per_epoch = math.ceil(len(train_loader) / int(exp_cfg["training"]["grad_accum_steps"]))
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
            "pretrained_checkpoint": model_cfg.get("pretrained_checkpoint"),
            "pretrained_revision": model_cfg.get("pretrained_revision"),
            "temporal_test_accessed": False,
        },
        grad_accum_steps=int(exp_cfg["training"]["grad_accum_steps"]),
        grad_clip_norm=float(exp_cfg["training"]["grad_clip_norm"]),
        use_amp=bool(exp_cfg["training"]["amp"]),
        patience=int(exp_cfg["training"]["early_stopping_patience"]),
        max_steps=None,
        allow_full_training=True,
        require_full_training_flag=True,
    )

    t0 = time.perf_counter()
    res = trainer.train(train_loader, val_loader, max_epochs=max_epochs)
    dur_sec = round(time.perf_counter() - t0, 2)

    plot_dir = report_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = save_training_plots(
        res["history"], plot_dir, WORKSPACE_ROOT, "Temporal SegFormer-B0 (2018-2020)"
    )

    best_epoch = int(res["best_epoch"])
    best_row = next((r for r in res["history"] if int(r["epoch"]) == best_epoch), res["history"][-1])
    params = count_parameters(model)

    training_summary = {
        "experiment": exp_cfg["name"],
        "seed": int(exp_cfg["seed"]),
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "total_parameters": int(params["total_parameters"]),
        "trainable_parameters": int(params["trainable_parameters"]),
        "completed_epochs": len(res["history"]),
        "best_epoch": best_epoch,
        "best_val_foreground_miou": float(res["best_val_foreground_miou"]),
        "best_val_metrics": res["best_val_metrics"],
        "best_epoch_telemetry": best_row,
        "training_duration_sec": dur_sec,
        "gpu_memory_summary": {
            "max_peak_allocated_vram_mib": max(float(r["peak_allocated_vram_mib"]) for r in res["history"]),
            "max_peak_reserved_vram_mib": max(float(r["peak_reserved_vram_mib"]) for r in res["history"]),
            "mean_gpu_utilization_pct": round(
                float(np.mean([r["gpu_utilization_pct"] for r in res["history"] if r["gpu_utilization_pct"] is not None])),
                2,
            )
            if any(r["gpu_utilization_pct"] is not None for r in res["history"])
            else None,
        },
        "training_plots": plot_paths,
        "history": res["history"],
    }
    with (report_dir / "training_results.json").open("w", encoding="utf-8") as fh:
        json.dump(training_summary, fh, indent=2)

    del model, optimizer, scheduler, trainer, train_loader, val_loader
    clear_cuda_memory(device)
    return training_summary


def freeze_task_e_model_selection(
    cfg_path: Path,
    exp_cfg: dict[str, Any],
    training_summary: dict[str, Any],
    ckpt_dir: Path,
) -> dict[str, Any]:
    """Task E: record frozen validation-only checkpoint metadata before touching temporal test."""
    best_ckpt = ckpt_dir / "best_checkpoint.pt"
    model_cfg = yaml.safe_load((WORKSPACE_ROOT / exp_cfg["model_config"]).read_text(encoding="utf-8"))["model"]
    best_val = training_summary["best_val_metrics"]
    per_cls = best_val["per_class"]

    record = {
        "phase": "4D.1",
        "experiment": exp_cfg["name"],
        "selection_policy": "Checkpoint selected exclusively using temporal validation foreground mIoU (data/splits/temporal_unseen_site_validation.csv). Frozen strictly before accessing data/splits/temporal_unseen_site_test.csv.",
        "selected_model": {
            "architecture": "SegFormer-B0",
            "model_name": "segformer_b0",
            "encoder": model_cfg["encoder"],
            "pretrained_checkpoint": model_cfg["pretrained_checkpoint"],
            "pretrained_revision": model_cfg["pretrained_revision"],
            "parameters": training_summary["total_parameters"],
            "best_checkpoint_path": best_ckpt.relative_to(WORKSPACE_ROOT).as_posix(),
            "best_checkpoint_sha256": sha256_file(best_ckpt),
            "training_config_path": cfg_path.relative_to(WORKSPACE_ROOT).as_posix(),
            "training_config_sha256": sha256_file(cfg_path),
            "model_config_path": str(exp_cfg["model_config"]),
            "model_config_sha256": sha256_file(WORKSPACE_ROOT / exp_cfg["model_config"]),
            "seed": training_summary["seed"],
        },
        "validation_results": {
            "split_used": exp_cfg["splits"]["validation"],
            "best_epoch": training_summary["best_epoch"],
            "completed_epochs": training_summary["completed_epochs"],
            "training_duration_sec": training_summary["training_duration_sec"],
            "best_val_foreground_miou": training_summary["best_val_foreground_miou"],
            "all_class_miou": best_val["all_class_miou"],
            "overall_pixel_accuracy": best_val["overall_pixel_accuracy"],
            "val_loss": best_val.get("val_loss"),
            "waste": per_cls["waste"],
            "leachate": per_cls["leachate"],
            "background": per_cls["background"],
        },
        "frozen_manifest_checksums": {
            rel_p: sha256_file(WORKSPACE_ROOT / rel_p) for rel_p in TEMPORAL_SPLIT_FILES.values()
        },
        "gpu_memory_statistics": training_summary["gpu_memory_summary"],
    }
    out_path = WORKSPACE_ROOT / "data/metadata/temporal_model_selection.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    return record


def _colorize_mask(mask: np.ndarray) -> np.ndarray:
    vis = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for cid, col in CLASS_COLORS.items():
        vis[mask == cid] = col
    return vis


def _overlay_mask(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    for cid in (1, 2):
        sel = mask == cid
        if sel.any():
            out[sel] = (1.0 - alpha) * out[sel] + alpha * np.asarray(CLASS_COLORS[cid], dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _error_vis(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    # Green = FG TP, Magenta = FG FP, Yellow = FG FN, Dark Gray = TN/Ignore
    vis = np.full((gt.shape[0], gt.shape[1], 3), 25, dtype=np.uint8)
    valid = gt != 255
    gt_fg = (gt > 0) & valid
    pr_fg = (pred > 0) & valid
    vis[gt_fg & (gt == pred) & valid] = (46, 204, 113)
    vis[(~gt_fg) & pr_fg & valid] = (232, 62, 140)
    vis[gt_fg & (pred != gt) & valid] = (255, 220, 0)
    return vis


def evaluate_task_f_temporal_test(
    selection_record: dict[str, Any],
    device: torch.device,
    report_dir: Path,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Task F: one-shot independent evaluation on data/splits/temporal_unseen_site_test.csv."""
    test_df = pd.read_csv(WORKSPACE_ROOT / TEMPORAL_SPLIT_FILES["test"])
    model_cfg_path = WORKSPACE_ROOT / selection_record["selected_model"]["model_config_path"]
    ckpt_path = WORKSPACE_ROOT / selection_record["selected_model"]["best_checkpoint_path"]

    model, model_cfg = build_model(model_cfg_path, pretrained=False)
    payload = load_checkpoint(
        ckpt_path,
        model,
        expected_model_name="segformer_b0",
        expected_num_classes=3,
        map_location="cpu",
        restore_rng=False,
    )
    model.to(device).eval()
    norm = model_cfg["normalization"]

    ds = WastePNOATorchDataset(
        test_df,
        workspace_root=WORKSPACE_ROOT,
        mean=norm["mean"],
        std=norm["std"],
        augment=False,
        seed=42,
        target_size=None,
        expected_shape=(512, 512),
    )
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    global_cm = np.zeros((3, 3), dtype=np.int64)
    bg_baseline_cm = np.zeros((3, 3), dtype=np.int64)
    per_rows: list[dict[str, Any]] = []
    ignored_pixels = 0
    bg_only_images = 0
    bg_only_waste_fp_images = 0
    bg_only_leachate_fp_images = 0

    clear_cuda_memory(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        row_offset = 0
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].cpu().numpy()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                preds = torch.argmax(model(images), dim=1).cpu().numpy().astype(np.uint8)

            bsz = len(masks)
            for i in range(bsz):
                row = test_df.iloc[row_offset + i]
                yt = masks[i]
                yp = preds[i]
                valid = yt != 255
                ignored_pixels += int((~valid).sum())

                img_cm = update_confusion_matrix(np.zeros((3, 3), dtype=np.int64), yt, yp, num_classes=3, ignore_index=255)
                global_cm += img_cm

                yt_bg_pred = np.zeros_like(yp)
                bg_baseline_cm = update_confusion_matrix(bg_baseline_cm, yt, yt_bg_pred, num_classes=3, ignore_index=255)

                w_gt = int(img_cm[2, :].sum())
                w_pr = int(img_cm[:, 2].sum())
                w_tp = int(img_cm[2, 2])
                w_fp = w_pr - w_tp
                w_fn = w_gt - w_tp
                l_gt = int(img_cm[1, :].sum())
                l_tp = int(img_cm[1, 1])
                w_iou = float(w_tp / (w_tp + w_fp + w_fn)) if (w_tp + w_fp + w_fn) > 0 else None
                l_union = l_tp + (int(img_cm[:, 1].sum()) - l_tp) + (l_gt - l_tp)
                l_iou = float(l_tp / l_union) if l_union > 0 else None

                if not bool(row["has_foreground"]):
                    bg_only_images += 1
                    if w_fp > 0:
                        bg_only_waste_fp_images += 1
                    if int(img_cm[:, 1].sum()) > 0:
                        bg_only_leachate_fp_images += 1

                per_rows.append(
                    {
                        "sample_id": str(row["sample_id"]),
                        "image_path": str(row["image_path"]),
                        "semantic_mask_path": str(row["semantic_mask_path"]) if pd.notna(row["semantic_mask_path"]) else "",
                        "annotation_status": str(row["annotation_status"]),
                        "leakage_group_id": str(row["leakage_group_id"]),
                        "physical_site_id": str(row["physical_site_id"]),
                        "acquisition_year": int(row["acquisition_year"]),
                        "has_foreground": bool(row["has_foreground"]),
                        "has_waste": bool(row["has_waste"]),
                        "has_leachate": bool(row["has_leachate"]),
                        "waste_gt_px": w_gt,
                        "waste_pred_px": w_pr,
                        "waste_tp_px": w_tp,
                        "waste_fp_px": w_fp,
                        "waste_fn_px": w_fn,
                        "leachate_gt_px": l_gt,
                        "leachate_tp_px": l_tp,
                        "waste_iou_img": w_iou,
                        "leachate_iou_img": l_iou,
                        "seg_cm": img_cm.reshape(-1).tolist(),
                    }
                )
            row_offset += bsz

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        peak_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)
    else:
        peak_alloc_mib, peak_res_mib = 0.0, 0.0
    eval_dur = round(time.perf_counter() - t0, 2)

    del model, ds, loader
    clear_cuda_memory(device)

    per_image_df = pd.DataFrame(per_rows)
    per_image_df.to_parquet(report_dir / "per_image_metrics.parquet", index=False)

    metrics = compute_metrics_from_confusion_matrix(global_cm)
    bg_baseline = compute_metrics_from_confusion_matrix(bg_baseline_cm)
    pc = metrics["per_class"]

    total_valid = int(global_cm.sum())
    waste_fp = int(pc["waste"]["fp"])
    non_waste_gt = total_valid - int(pc["waste"]["support_pixels"])
    waste_fpr_pixel = float(waste_fp / non_waste_gt) if non_waste_gt > 0 else 0.0
    bg_gt = int(pc["background"]["support_pixels"])
    bg_fg_fp = int(global_cm[0, 1] + global_cm[0, 2])
    bg_fpr = float(bg_fg_fp / bg_gt) if bg_gt > 0 else 0.0

    year_rows = aggregate_confusion_matrices(per_image_df, "seg_cm", "acquisition_year")
    group_rows = aggregate_confusion_matrices(per_image_df, "seg_cm", "leakage_group_id")
    site_rows = aggregate_confusion_matrices(per_image_df, "seg_cm", "physical_site_id")
    pd.DataFrame(year_rows).to_csv(report_dir / "per_year_metrics.csv", index=False)
    pd.DataFrame(group_rows).to_csv(report_dir / "per_geographic_group_metrics.csv", index=False)
    pd.DataFrame(site_rows).to_csv(report_dir / "per_physical_site_metrics.csv", index=False)

    ci_report = single_model_group_bootstrap(
        per_image_df, cm_col="seg_cm", group_col="leakage_group_id", n_replicates=2000, seed=42
    )
    with (report_dir / "confidence_intervals.json").open("w", encoding="utf-8") as fh:
        json.dump(ci_report, fh, indent=2)

    test_report = {
        **metrics,
        "ignored_pixels": int(ignored_pixels),
        "num_images": int(len(per_image_df)),
        "waste_false_positive_rate_pixel": waste_fpr_pixel,
        "background_false_positive_rate_pixel": bg_fpr,
        "background_only_images": int(bg_only_images),
        "background_only_waste_fp_images": int(bg_only_waste_fp_images),
        "background_only_waste_fp_pct": round(100.0 * bg_only_waste_fp_images / max(1, bg_only_images), 4),
        "background_only_leachate_fp_images": int(bg_only_leachate_fp_images),
        "all_background_baseline": bg_baseline,
        "restored_epoch": int(payload["epoch"]),
        "restored_best_val_score": float(payload["best_val_score"]),
        "inference_duration_sec": eval_dur,
        "peak_allocated_vram_mib": peak_alloc_mib,
        "peak_reserved_vram_mib": peak_res_mib,
        "year_wise_metrics": year_rows,
        "geographic_group_summary": {
            "num_groups": len(group_rows),
            "foreground_groups": sum(1 for r in group_rows if r["foreground_images"] > 0),
            "median_group_fg_miou": float(np.median([r["foreground_miou"] for r in group_rows if r["foreground_images"] > 0])),
            "min_group_fg_miou": float(np.min([r["foreground_miou"] for r in group_rows if r["foreground_images"] > 0])),
            "max_group_fg_miou": float(np.max([r["foreground_miou"] for r in group_rows if r["foreground_images"] > 0])),
        },
    }
    with (report_dir / "test_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(test_report, fh, indent=2)

    _save_temporal_test_plots(test_report, selection_record, year_rows, group_rows, report_dir / "plots")
    return test_report, per_image_df, ci_report


def _save_temporal_test_plots(
    test_report: dict[str, Any],
    selection_record: dict[str, Any],
    year_rows: list[dict[str, Any]],
    group_rows: list[dict[str, Any]],
    plot_dir: Path,
) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)

    # 1. Row-normalized confusion matrix
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    cm = np.asarray(test_report["confusion_matrix"], dtype=np.float64)
    rn = cm / np.maximum(1.0, cm.sum(axis=1, keepdims=True))
    ax.imshow(rn, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(["BG", "Leachate", "Waste"])
    ax.set_yticklabels(["BG", "Leachate", "Waste"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title("Temporal Test Confusion Matrix (2021-2023, Unseen Sites)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{rn[i, j]:.3f}\n({int(cm[i, j]):,})", ha="center", va="center",
                    color=("white" if rn[i, j] > 0.5 else "black"), fontsize=7.5)
    fig.tight_layout()
    fig.savefig(plot_dir / "temporal_test_confusion_matrix.png", dpi=130)
    plt.close(fig)

    # 2. Year-wise performance
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    yrs = [int(r["group_value"]) for r in year_rows]
    ax.plot(yrs, [r["foreground_miou"] for r in year_rows], marker="o", linewidth=2, label="Foreground mIoU")
    ax.plot(yrs, [r["waste_iou"] for r in year_rows], marker="s", linewidth=2, label="Waste IoU")
    ax.plot(yrs, [r["leachate_iou"] for r in year_rows], marker="^", linewidth=2, label="Leachate IoU")
    ax.set_xticks(yrs)
    ax.set_ylim(0, 1.0)
    ax.set_title("Temporal Test Performance by Year (2021-2023)")
    ax.set_xlabel("Acquisition Year")
    ax.set_ylabel("IoU / mIoU")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "temporal_year_wise_performance.png", dpi=130)
    plt.close(fig)

    # 3. Validation vs Temporal Test bar chart
    val = selection_record["validation_results"]
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    labels = ["Foreground mIoU", "Waste IoU", "Leachate IoU"]
    x = np.arange(3)
    v_vals = [val["best_val_foreground_miou"], val["waste"]["iou"], val["leachate"]["iou"]]
    t_vals = [test_report["foreground_miou"], test_report["per_class"]["waste"]["iou"], test_report["per_class"]["leachate"]["iou"]]
    ax.bar(x - 0.18, v_vals, 0.35, label="Temporal Val (2018-2020)")
    ax.bar(x + 0.18, t_vals, 0.35, label="Temporal Test (2021-2023)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.0)
    ax.set_title("Temporal SegFormer-B0: 2018-2020 Val vs 2021-2023 Unseen-Site Test")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "temporal_val_vs_test.png", dpi=130)
    plt.close(fig)

    # 4. Geographic group distribution
    fg_scores = sorted([r["foreground_miou"] for r in group_rows if r["foreground_images"] > 0])
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    ax.bar(range(len(fg_scores)), fg_scores, color="#1f77b4")
    ax.axhline(test_report["foreground_miou"], color="red", linestyle="--", label=f"Dataset FG mIoU ({test_report['foreground_miou']:.3f})")
    ax.set_ylim(0, 1.05)
    ax.set_title("Unseen-Site Temporal Generalization Across Geographic Leakage Groups")
    ax.set_xlabel("Leakage Groups (Sorted by Group FG mIoU)")
    ax.set_ylabel("Group Foreground mIoU")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "temporal_geographic_distribution.png", dpi=130)
    plt.close(fig)


def render_task_g_galleries(
    per_image_df: pd.DataFrame,
    selection_record: dict[str, Any],
    device: torch.device,
    report_dir: Path,
) -> dict[str, Any]:
    """Task G: generate deterministic 5-panel galleries covering all 7 required categories."""
    df = per_image_df.copy()
    used: set[str] = set()

    def _pick(sub: pd.DataFrame, sort_col: str, ascending: bool, k: int) -> pd.DataFrame:
        cand = sub[~sub["sample_id"].isin(used)].sort_values([sort_col, "sample_id"], ascending=[ascending, True]).head(k)
        used.update(cand["sample_id"].tolist())
        return cand

    categories = [
        ("correct_waste", _pick(df[df["has_waste"] & (df["waste_gt_px"] >= 500)], "waste_iou_img", False, 3)),
        ("missed_waste", _pick(df[df["has_waste"]], "waste_fn_px", False, 3)),
        ("fp_waste", _pick(df[~df["has_foreground"]], "waste_fp_px", False, 3)),
        ("leachate_detection", _pick(df[df["has_leachate"] & (df["leachate_gt_px"] >= 500)], "leachate_iou_img", False, 3)),
        ("mixed_foreground", _pick(df[df["has_waste"] & df["has_leachate"]], "waste_tp_px", False, 3)),
        ("small_waste", _pick(df[df["has_waste"] & (df["waste_gt_px"] > 0)], "waste_gt_px", True, 3)),
        ("large_waste", _pick(df[df["has_waste"]], "waste_gt_px", False, 3)),
    ]

    selected_df = pd.concat([sub for _, sub in categories], ignore_index=True).drop_duplicates("sample_id")
    model_cfg_path = WORKSPACE_ROOT / selection_record["selected_model"]["model_config_path"]
    ckpt_path = WORKSPACE_ROOT / selection_record["selected_model"]["best_checkpoint_path"]
    model, model_cfg = build_model(model_cfg_path, pretrained=False)
    load_checkpoint(ckpt_path, model, expected_model_name="segformer_b0", expected_num_classes=3, map_location="cpu", restore_rng=False)
    model.to(device).eval()
    norm = model_cfg["normalization"]
    ds = WastePNOATorchDataset(selected_df, WORKSPACE_ROOT, mean=norm["mean"], std=norm["std"], augment=False)

    preds_by_id: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for i in range(len(ds)):
            item = ds[i]
            x = item["image"].unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                p = torch.argmax(model(x), dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
            preds_by_id[item["sample_id"]] = p
    del model
    clear_cuda_memory(device)

    gal_dir = report_dir / "galleries"
    gal_dir.mkdir(parents=True, exist_ok=True)
    saved_by_cat: dict[str, list[str]] = {}
    labels = [
        "1. Aerial RGB",
        "2. Ground Truth",
        "3. SegFormer Pred",
        "4. Transparent Overlay",
        "5. Error (G=TP, M=FP, Y=FN)",
    ]
    w, h = 512, 512
    for cat_name, sub_df in categories:
        saved_by_cat[cat_name] = []
        for idx, row in enumerate(sub_df.itertuples(index=False), start=1):
            sid = str(row.sample_id)
            with rasterio.open(WORKSPACE_ROOT / row.image_path) as src:
                rgb, valid = _extract_rgb_and_valid(src)
            if row.semantic_mask_path:
                with Image.open(WORKSPACE_ROOT / row.semantic_mask_path) as m_img:
                    gt = np.asarray(m_img).astype(np.uint8)
            else:
                gt = np.zeros((h, w), dtype=np.uint8)
            gt[~valid] = 255
            pred = preds_by_id[sid].copy()
            pred[~valid] = 255

            tiles = [
                rgb,
                _colorize_mask(gt),
                _colorize_mask(pred),
                _overlay_mask(rgb, pred),
                _error_vis(gt, pred),
            ]
            canvas = Image.new("RGB", (w * 5, h + 44), (245, 245, 245))
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (8, 4),
                f"{cat_name} #{idx:02d} | {sid} | grp={row.leakage_group_id} | yr={row.acquisition_year} | w_gt={row.waste_gt_px} | w_fp={row.waste_fp_px} | w_fn={row.waste_fn_px}",
                fill=(10, 10, 10),
            )
            for t_i, (tile, lbl) in enumerate(zip(tiles, labels)):
                canvas.paste(Image.fromarray(tile), (t_i * w, 44))
                draw.text((t_i * w + 8, 24), lbl, fill=(30, 30, 30))

            out_p = gal_dir / f"{cat_name}_{idx:02d}_{sid}.png"
            canvas.save(out_p)
            saved_by_cat[cat_name].append(out_p.relative_to(WORKSPACE_ROOT).as_posix())

    gallery_summary = {"total_images": sum(len(v) for v in saved_by_cat.values()), "categories": saved_by_cat}
    with (report_dir / "gallery_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(gallery_summary, fh, indent=2)
    return gallery_summary


def main() -> None:
    cfg_path = WORKSPACE_ROOT / "configs/training/temporal_unseen_site_segformer_pretrained.yaml"
    exp_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["experiment"]
    report_dir = WORKSPACE_ROOT / "reports/phase4d/temporal_unseen_site"
    ckpt_dir = WORKSPACE_ROOT / "models/checkpoints/temporal_unseen_site_segformer_b0"
    report_dir.mkdir(parents=True, exist_ok=True)

    device = select_device(prefer_gpu=True)
    stage1 = run_stage1_preflight(exp_cfg, device, report_dir)
    print("PHASE_4D1_STAGE1_PASSED:", json.dumps(stage1, indent=2), flush=True)

    pilot = run_stage2_3_pilot(exp_cfg, stage1, device, report_dir)
    print("PHASE_4D1_PILOT_PASSED:", json.dumps(pilot["gates"], indent=2), flush=True)

    training_summary = run_task_d_full_training(cfg_path, exp_cfg, device, ckpt_dir, report_dir)
    selection_record = freeze_task_e_model_selection(cfg_path, exp_cfg, training_summary, ckpt_dir)
    print(
        "PHASE_4D1_TRAINING_FROZEN:",
        json.dumps(
            {
                "best_epoch": training_summary["best_epoch"],
                "completed_epochs": training_summary["completed_epochs"],
                "best_val_foreground_miou": training_summary["best_val_foreground_miou"],
                "checkpoint_sha256": selection_record["selected_model"]["best_checkpoint_sha256"],
            },
            indent=2,
        ),
        flush=True,
    )

    test_report, per_image_df, ci_report = evaluate_task_f_temporal_test(selection_record, device, report_dir)
    gallery_summary = render_task_g_galleries(per_image_df, selection_record, device, report_dir)
    print(
        json.dumps(
            {
                "temporal_test_foreground_miou": test_report["foreground_miou"],
                "waste_iou": test_report["per_class"]["waste"]["iou"],
                "leachate_iou": test_report["per_class"]["leachate"]["iou"],
                "bootstrap_fg_miou_ci": ci_report["metrics"]["foreground_miou"],
                "gallery_images": gallery_summary["total_images"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
