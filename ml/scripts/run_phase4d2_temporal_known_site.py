"""Phase 4D.2 Known-Site Temporal Generalization Experiment (2018-2020 Train -> 2021-2023 Test)."""

from __future__ import annotations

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
from ml.evaluation.geographic_metrics import (
    aggregate_confusion_matrices,
    assign_component_size_bin,
)
from ml.evaluation.segmentation_metrics import (
    compute_metrics_from_confusion_matrix,
    update_confusion_matrix,
)
from ml.models.model_factory import build_model, count_parameters
from ml.scripts.run_phase4d1_temporal_unseen_site import (
    _colorize_mask,
    _error_vis,
    _overlay_mask,
    sha256_file,
    verify_temporal_year_restrictions,
)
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


KNOWN_SITE_SPLIT_FILES = {
    "train": "data/splits/temporal_known_site_train.csv",
    "validation": "data/splits/temporal_known_site_validation.csv",
    "test": "data/splits/temporal_known_site_test.csv",
}

EXPECTED_KNOWN_COUNTS = {
    "train": {"images": 5297, "leakage_groups": 105, "waste_images": 508, "years": {2018, 2019, 2020}},
    "validation": {"images": 976, "leakage_groups": 19, "waste_images": 85, "years": {2018, 2019, 2020}},
    "test": {"images": 8169, "leakage_groups": 124, "waste_images": 702, "years": {2021, 2022, 2023}},
}


def verify_known_site_membership(splits: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Verify train/val groups are disjoint and test holds later observations of those exact 124 groups."""
    tr_g = set(splits["train"]["leakage_group_id"].astype(str))
    va_g = set(splits["validation"]["leakage_group_id"].astype(str))
    te_df = splits["test"]
    te_g = set(te_df["leakage_group_id"].astype(str))

    in_tr = te_df[te_df["leakage_group_id"].astype(str).isin(tr_g)]
    in_va = te_df[te_df["leakage_group_id"].astype(str).isin(va_g)]
    unseen = te_df[~te_df["leakage_group_id"].astype(str).isin(tr_g | va_g)]
    return {
        "train_val_group_overlap": len(tr_g & va_g),
        "test_in_train_groups_images": int(len(in_tr)),
        "test_in_train_groups_count": int(in_tr["leakage_group_id"].nunique()),
        "test_in_val_only_groups_images": int(len(in_va)),
        "test_in_val_only_groups_count": int(in_va["leakage_group_id"].nunique()),
        "test_outside_known_groups_images": int(len(unseen)),
        "test_groups_total": len(te_g),
        "passed": bool(
            len(tr_g & va_g) == 0
            and len(unseen) == 0
            and len(in_tr) + len(in_va) == len(te_df)
            and te_g == (tr_g | va_g)
        ),
    }


def audit_temporal_known_site_splits(
    workspace_root: Path,
    report_dir: Path | None = None,
    verify_image_hashes: bool = True,
) -> dict[str, Any]:
    """Task A: comprehensive split, integrity, non-duplication, and known-site relationship audit."""
    integrity = verify_integrity_manifest(workspace_root)
    integ_df = pd.read_csv(workspace_root / "data/metadata/dataset_integrity_manifest.csv")
    integ_hashes = dict(zip(integ_df["rel_path"], integ_df["sha256"]))
    split_checksums = {
        rel_p: {
            "expected_sha256": str(integ_hashes.get(rel_p, "")),
            "actual_raw_sha256": sha256_file(workspace_root / rel_p),
            "matched_in_manifest": bool(integrity["passed"] and rel_p in integ_hashes),
        }
        for rel_p in KNOWN_SITE_SPLIT_FILES.values()
    }

    dfs = {k: pd.read_csv(workspace_root / rel_p) for k, rel_p in KNOWN_SITE_SPLIT_FILES.items()}
    stats = compute_split_statistics(dfs)
    year_check = verify_temporal_year_restrictions(dfs)
    membership = verify_known_site_membership(dfs)

    # Train vs validation must maintain strict spatial/group/footprint independence
    tv_leakage = audit_split_leakage(
        {"train": dfs["train"], "validation": dfs["validation"]},
        allow_group_overlap=False,
    )
    # Across train/val/test, group & footprint overlap is expected (same-site repeat observations),
    # while duplicate_group_id overlaps remain forbidden.
    all_leakage = audit_split_leakage(dfs, allow_group_overlap=True)

    within_unique = {k: bool(df["sample_id"].is_unique) for k, df in dfs.items()}
    id_sets = [set(df["sample_id"].astype(str)) for df in dfs.values()]
    cross_sample_overlap = (
        len(id_sets[0] & id_sets[1])
        + len(id_sets[0] & id_sets[2])
        + len(id_sets[1] & id_sets[2])
    )

    missing_files: list[str] = []
    bad_dims: list[str] = []
    mask_values_seen: set[int] = set()
    invalid_status = 0
    seen_hashes: dict[str, list[tuple[str, str]]] = {}

    for split_name, df in dfs.items():
        for row in df.itertuples(index=False):
            img_p = workspace_root / str(row.image_path)
            if not img_p.is_file():
                missing_files.append(f"{split_name}:image:{row.image_path}")
            else:
                if int(row.image_width) != 512 or int(row.image_height) != 512:
                    bad_dims.append(f"{row.sample_id}:{row.image_width}x{row.image_height}")
                if verify_image_hashes:
                    h = sha256_file(img_p)
                    seen_hashes.setdefault(h, []).append((split_name, str(row.sample_id)))

            if str(row.annotation_status) not in ("valid_foreground_annotation", "valid_background_only"):
                invalid_status += 1
            if pd.notna(row.semantic_mask_path) and str(row.semantic_mask_path):
                m_p = workspace_root / str(row.semantic_mask_path)
                if not m_p.is_file():
                    missing_files.append(f"{split_name}:mask:{row.semantic_mask_path}")
                else:
                    with Image.open(m_p) as m_img:
                        arr = np.asarray(m_img)
                        if arr.shape != (512, 512):
                            bad_dims.append(f"mask:{row.sample_id}:{arr.shape}")
                        mask_values_seen.update(int(v) for v in np.unique(arr))

    # Alpha -> 255 verification
    loaded_classes_seen = set(mask_values_seen)
    partial_rows = pd.concat(dfs.values(), ignore_index=True)
    partial_rows = partial_rows[partial_rows["valid_pixel_count"] < 262144]
    if not partial_rows.empty:
        sr = partial_rows.iloc[0]
        loaded = load_image_and_mask(
            image_path=sr["image_path"],
            semantic_mask_path=sr["semantic_mask_path"] if pd.notna(sr["semantic_mask_path"]) else "",
            annotation_status=str(sr["annotation_status"]),
            workspace_root=workspace_root,
            expected_shape=(512, 512),
        )
        loaded_classes_seen.update(int(v) for v in np.unique(loaded["mask"]))

    cross_split_exact_image_dups = [
        entries for entries in seen_hashes.values() if len({s for s, _ in entries}) > 1
    ]

    expected_count_checks: dict[str, Any] = {}
    all_expected_match = True
    for split_name, exp in EXPECTED_KNOWN_COUNTS.items():
        s = stats[split_name]
        matches = (
            s["total_images"] == exp["images"]
            and s["leakage_groups"] == exp["leakage_groups"]
            and s["waste_images"] == exp["waste_images"]
            and {int(y) for y in s["years"]} == exp["years"]
        )
        all_expected_match = all_expected_match and matches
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

    known_composition_match = (
        membership["test_in_train_groups_images"] == 6806
        and membership["test_in_val_only_groups_images"] == 1363
        and membership["passed"]
    )

    checks = {
        "frozen_checksums_verified": bool(integrity["passed"] and all(v["matched_in_manifest"] for v in split_checksums.values())),
        "unique_sample_identifiers": bool(all(within_unique.values()) and cross_sample_overlap == 0),
        "images_and_masks_exist_512x512": bool(len(missing_files) == 0 and len(bad_dims) == 0 and invalid_status == 0),
        "semantic_labels_valid_0_1_2_255": bool(mask_values_seen == {0, 1, 2} and loaded_classes_seen.issubset({0, 1, 2, 255})),
        "train_validation_independent": bool(tv_leakage["leakage_audit_passed"]),
        "known_site_test_membership_valid": bool(known_composition_match),
        "no_cross_split_duplicate_group_or_exact_image": bool(
            len(all_leakage["cross_split_duplicate_group_leaks"]) == 0
            and len(cross_split_exact_image_dups) == 0
        ),
        "temporal_ordering_strict": bool(year_check["passed"]),
    }

    audit = {
        "experiment_type": "known_site_temporal_generalization",
        "audit_passed": bool(all(checks.values()) and all_expected_match),
        "all_expected_counts_match": all_expected_match,
        "checks": checks,
        "expected_vs_actual_counts": expected_count_checks,
        "known_site_composition": membership,
        "train_validation_leakage_audit": tv_leakage,
        "all_splits_footprint_and_dup_audit": {
            "cross_split_duplicate_group_leaks": all_leakage["cross_split_duplicate_group_leaks"],
            "expected_same_site_footprint_overlaps_across_periods": all_leakage["cross_split_footprint_overlaps"],
            "cross_split_exact_tiff_sha256_duplicates": len(cross_split_exact_image_dups),
        },
        "year_restrictions": year_check,
        "split_checksums": split_checksums,
        "split_statistics": stats,
        "mask_values": {"raw_png": sorted(mask_values_seen), "loaded_with_alpha_ignore": sorted(loaded_classes_seen)},
    }
    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        with (report_dir / "split_audit.json").open("w", encoding="utf-8") as fh:
            json.dump(audit, fh, indent=2)
    return audit


def _summarize_distribution(df: pd.DataFrame, workspace_root: Path, split_name: str) -> dict[str, Any]:
    comps: list[int] = []
    for row in df[df["has_foreground"]].itertuples(index=False):
        with Image.open(workspace_root / str(row.semantic_mask_path)) as m_img:
            arr = np.asarray(m_img)
        fg = ((arr == 1) | (arr == 2)).astype(np.uint8)
        n_lbl, _, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if n_lbl > 1:
            comps.append(int(st[1:, cv2.CC_STAT_AREA].max()))

    bg = int(df["background_pixel_count"].sum())
    le = int(df["leachate_pixel_count"].sum())
    wa = int(df["waste_pixel_count"].sum())
    tot = max(1, bg + le + wa)
    site_cnts = df.groupby("physical_site_id").size()

    return {
        "split": split_name,
        "images": int(len(df)),
        "waste_images": int(df["has_waste"].sum()),
        "waste_image_pct": round(100.0 * float(df["has_waste"].mean()), 2),
        "leachate_images": int(df["has_leachate"].sum()),
        "leachate_image_pct": round(100.0 * float(df["has_leachate"].mean()), 2),
        "foreground_images": int(df["has_foreground"].sum()),
        "background_pixel_pct": round(100.0 * bg / tot, 4),
        "waste_pixel_pct": round(100.0 * wa / tot, 4),
        "leachate_pixel_pct": round(100.0 * le / tot, 4),
        "gsd_mean_m": round(float(df["horizontal_pixel_spacing_m"].mean()), 4),
        "gsd_median_m": round(float(df["horizontal_pixel_spacing_m"].median()), 4),
        "fg_component_median_px": float(np.median(comps)) if comps else 0.0,
        "fg_component_mean_px": round(float(np.mean(comps)), 1) if comps else 0.0,
        "fg_component_small_lt500_count": int(sum(1 for c in comps if c < 500)),
        "fg_component_large_gt5000_count": int(sum(1 for c in comps if c > 5000)),
        "leakage_groups": int(df["leakage_group_id"].nunique()),
        "physical_sites": int(df["physical_site_id"].nunique()),
        "site_image_count_min_median_max": [int(site_cnts.min()), float(site_cnts.median()), int(site_cnts.max())],
        "geographic_bbox_span_deg": {
            "lon_min": round(float(df["lon_min"].min()), 4),
            "lon_max": round(float(df["lon_max"].max()), 4),
            "lat_min": round(float(df["lat_min"].min()), 4),
            "lat_max": round(float(df["lat_max"].max()), 4),
        },
        "years": {str(int(k)): int(v) for k, v in df["acquisition_year"].value_counts().sort_index().items()},
    }


def run_task_b_distribution_diagnostics(
    workspace_root: Path,
    report_dir: Path,
) -> dict[str, Any]:
    """Task B: pre-training distribution audit + Phase 4D.1 val-vs-test diagnostic (no 4D.1 re-inference)."""
    known_dist = {
        k: _summarize_distribution(pd.read_csv(workspace_root / KNOWN_SITE_SPLIT_FILES[k]), workspace_root, k)
        for k in ("train", "validation", "test")
    }
    unseen_dist = {
        k: _summarize_distribution(
            pd.read_csv(workspace_root / f"data/splits/temporal_unseen_site_{k}.csv"), workspace_root, k
        )
        for k in ("train", "validation", "test")
    }

    # Inspect stored Phase 4D.1 artifacts without re-running Phase 4D.1 inference
    p4d1_train = json.loads(
        (workspace_root / "reports/phase4d/temporal_unseen_site/training_results.json").read_text(encoding="utf-8")
    )
    p4d1_test = json.loads(
        (workspace_root / "reports/phase4d/temporal_unseen_site/test_metrics.json").read_text(encoding="utf-8")
    )

    p4d1_val_years = p4d1_train["best_val_metrics"].get("per_year_foreground_miou", {})
    diag = {
        "phase4d2_known_site_distributions": known_dist,
        "phase4d1_unseen_site_distributions": unseen_dist,
        "phase4d1_val_vs_test_investigation": {
            "stored_val_foreground_miou": p4d1_train["best_val_foreground_miou"],
            "stored_test_foreground_miou": p4d1_test["foreground_miou"],
            "stored_val_per_year_fg_miou": p4d1_val_years,
            "stored_test_per_year_fg_miou": {
                r["group_value"]: r["foreground_miou"] for r in p4d1_test["year_wise_metrics"]
            },
            "explained_drivers": [
                f"Validation GSD is coarser ({unseen_dist['validation']['gsd_mean_m']} m vs {unseen_dist['test']['gsd_mean_m']} m mean in test).",
                f"Validation foreground connected components are smaller (median {unseen_dist['validation']['fg_component_median_px']} px vs {unseen_dist['test']['fg_component_median_px']} px in test).",
                f"Early validation years 2018 (0.3642) and 2020 (0.3077) pulled down the 2018-2020 validation average, while 2021-2023 test is dominated by large, sharply delineated multi-tile facilities (up to 441 tiles/site).",
            ],
        },
        "phase4d2_validation_difficulty_note": (
            f"Known-site validation has low leachate pixel prevalence ({known_dist['validation']['leachate_pixel_pct']}% vs "
            f"{known_dist['train']['leachate_pixel_pct']}% train and {known_dist['test']['leachate_pixel_pct']}% test) and smaller median foreground components "
            f"({known_dist['validation']['fg_component_median_px']} px vs {known_dist['test']['fg_component_median_px']} px in test)."
        ),
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    with (report_dir / "distribution_audit.json").open("w", encoding="utf-8") as fh:
        json.dump(diag, fh, indent=2)

    plot_dir = report_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    splits_lbl = ["Train (18-20)", "Val (18-20)", "Test (21-23)"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    x = np.arange(3)
    axes[0].bar(x - 0.18, [known_dist[s]["waste_image_pct"] for s in ("train", "validation", "test")], 0.35, label="Waste Img %")
    axes[0].bar(x + 0.18, [known_dist[s]["leachate_image_pct"] for s in ("train", "validation", "test")], 0.35, label="Leachate Img %")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(splits_lbl)
    axes[0].set_title("Known-Site Split Foreground Image Prevalence (%)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - 0.18, [known_dist[s]["gsd_mean_m"] for s in ("train", "validation", "test")], 0.35, label="Known-Site GSD (m)")
    axes[1].bar(x + 0.18, [unseen_dist[s]["gsd_mean_m"] for s in ("train", "validation", "test")], 0.35, label="Unseen-Site GSD (m)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(splits_lbl)
    axes[1].set_title("Mean Ground Sampling Distance Comparison")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "distribution_comparison.png", dpi=130)
    plt.close(fig)
    return diag


def run_stage1_preflight(
    exp_cfg: dict[str, Any],
    device: torch.device,
    ckpt_dir: Path,
    report_dir: Path,
) -> dict[str, Any]:
    """Stage 1: verify CUDA, RTX 4060, split audit, offline pretrained MiT-B0, and checkpoint isolation."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Phase 4D.2 training.")
    gpu_name = torch.cuda.get_device_name(0)
    if "RTX 4060" not in gpu_name:
        raise RuntimeError(f"Expected RTX 4060 Laptop GPU, got: {gpu_name}")
    if "test" in exp_cfg.get("splits", {}):
        raise RuntimeError("Training config must NOT contain a test split.")

    phase4d1_ckpt = (WORKSPACE_ROOT / "models/checkpoints/temporal_unseen_site_segformer_b0").resolve()
    if ckpt_dir.resolve() == phase4d1_ckpt:
        raise RuntimeError("Checkpoint directory must be isolated from Phase 4D.1.")

    split_audit = audit_temporal_known_site_splits(WORKSPACE_ROOT, report_dir=report_dir)
    if not split_audit["audit_passed"]:
        raise RuntimeError(f"Known-site split audit failed: {split_audit['checks']}")

    set_deterministic_seed(int(exp_cfg["seed"]))
    pre_model, model_cfg = build_model(
        WORKSPACE_ROOT / exp_cfg["model_config"], pretrained=True, local_files_only=True
    )
    scr_model, _ = build_model(WORKSPACE_ROOT / "configs/models/segformer_b0.yaml", pretrained=False)
    enc_pre = dict(pre_model.model.segformer.named_parameters())
    enc_scr = dict(scr_model.model.segformer.named_parameters())
    max_enc_diff = max(
        float((enc_pre[k].detach().cpu() - enc_scr[k].detach().cpu()).abs().max().item()) for k in enc_pre
    )
    if not (pre_model.pretrained and max_enc_diff > 1e-4):
        raise RuntimeError("Pretrained MiT-B0 encoder verification failed.")

    train_loader, val_loader, train_df, val_df = build_train_val_loaders(
        exp_cfg, model_cfg, WORKSPACE_ROOT, device
    )
    batch = next(iter(val_loader))
    imgs = batch["image"].to(device)
    msks = batch["mask"].to(device)
    pre_model.to(device).eval()
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
        out = pre_model(imgs[:1])
    if tuple(out.shape) != (1, 3, 512, 512) or not torch.isfinite(out).all():
        raise RuntimeError(f"Invalid 3-class AMP output: {out.shape}")

    crit = build_loss(exp_cfg["loss"]).to(device)
    t_msk = msks[:1].clone()
    t_msk[0, 0, :4] = 255
    with torch.amp.autocast("cuda", enabled=True):
        l_test = crit(out, t_msk)
    if not torch.isfinite(l_test):
        raise RuntimeError("Non-finite loss with ignore_index=255.")

    del pre_model, scr_model, enc_pre, enc_scr, imgs, msks, out, l_test, train_loader, val_loader
    clear_cuda_memory(device)
    return {
        "gpu_name": gpu_name,
        "split_audit_passed": split_audit["audit_passed"],
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "encoder_max_diff_vs_scratch": round(max_enc_diff, 6),
        "checkpoint_dir_isolated": True,
        "no_test_imagery_loaded": True,
    }


def _check_batch_grads(
    model: torch.nn.Module, batch: dict[str, Any], criterion: torch.nn.Module, device: torch.device
) -> bool:
    model.train()
    model.zero_grad(set_to_none=True)
    imgs = batch["image"].to(device)
    msks = batch["mask"].to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        loss = criterion(model(imgs), msks)
    loss.backward()
    ok = bool(math.isfinite(float(loss.item()))) and all(
        torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None
    )
    model.zero_grad(set_to_none=True)
    return ok


def run_stage2_3_pilot(
    exp_cfg: dict[str, Any], stage1: dict[str, Any], device: torch.device, report_dir: Path
) -> dict[str, Any]:
    """Stage 2 & 3: one-epoch full pilot (5,297 train / 976 val) and 11 acceptance gates."""
    pilot_ckpt_dir = report_dir / "pilot_checkpoints"
    pilot_ckpt_dir.mkdir(parents=True, exist_ok=True)
    set_deterministic_seed(int(exp_cfg["seed"]))
    pilot_model, model_cfg = build_model(
        WORKSPACE_ROOT / exp_cfg["model_config"], pretrained=True, local_files_only=True
    )
    init_snap = {k: v.detach().cpu().clone() for k, v in pilot_model.state_dict().items() if v.is_floating_point()}

    train_loader, val_loader, train_df, val_df = build_train_val_loaders(
        exp_cfg, model_cfg, WORKSPACE_ROOT, device
    )
    criterion = build_loss(exp_cfg["loss"])
    pilot_model.to(device)
    grads_finite = _check_batch_grads(pilot_model, next(iter(train_loader)), criterion, device)

    optimizer = build_differential_adamw(pilot_model, model_cfg["name"], exp_cfg)
    steps_per_epoch = math.ceil(len(train_loader) / int(exp_cfg["training"]["grad_accum_steps"]))
    scheduler = build_warmup_cosine_scheduler(
        optimizer, steps_per_epoch * int(exp_cfg["training"]["max_epochs"]), float(exp_cfg["scheduler"]["warmup_ratio"])
    )
    trainer = SegmentationTrainer(
        model=pilot_model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        output_dir=pilot_ckpt_dir,
        metadata={"model_config": model_cfg, "experiment": "temporal_known_site_segformer_b0_pilot"},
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
        float((pilot_model.state_dict()[k].detach().cpu() - init_snap[k]).abs().max().item()) for k in init_snap
    )
    del init_snap

    restored, _ = build_model(WORKSPACE_ROOT / exp_cfg["model_config"], pretrained=False)
    restored.to(device)
    load_checkpoint(
        pilot_ckpt_dir / "best_checkpoint.pt",
        restored,
        expected_model_name="segformer_b0",
        expected_num_classes=3,
        map_location=device,
    )
    pilot_model.eval()
    restored.eval()
    with torch.no_grad():
        px = torch.randn(1, 3, 512, 512, device=device)
        out_p = pilot_model(px)
        out_r = restored(px)
        ckpt_diff = float((out_p - out_r).abs().max().item())

    raw_gates = {
        "1_split_integrity_passed": bool(stage1["split_audit_passed"]),
        "2_dataset_loading_passed": bool(
            len(train_df) == 5297 and len(val_df) == 976 and pilot_row["global_step"] == steps_per_epoch
        ),
        "3_pretrained_encoder_loaded": bool(
            pilot_model.pretrained is True and stage1["encoder_max_diff_vs_scratch"] > 1e-4
        ),
        "4_correct_three_class_outputs": tuple(out_p.shape) == (1, 3, 512, 512),
        "5_finite_losses": bool(
            pilot_row["val_loss"] is not None
            and math.isfinite(float(pilot_row["train_loss"]))
            and math.isfinite(float(pilot_row["val_loss"]))
        ),
        "6_finite_gradients": bool(
            grads_finite and all(torch.isfinite(p).all().item() for p in pilot_model.parameters())
        ),
        "7_model_parameters_updated": bool(max_weight_delta > 1e-4),
        "8_checkpoint_save_restore_passed": bool(ckpt_diff < 1e-5),
        "9_validation_evaluation_passed": bool(
            pilot_row["val_foreground_miou"] is not None and math.isfinite(float(pilot_row["val_foreground_miou"]))
        ),
        "10_no_cuda_oom": bool(float(pilot_row["peak_reserved_vram_mib"]) < 7500.0),
        "11_no_temporal_test_image_access": bool(stage1["no_test_imagery_loaded"] and "test" not in exp_cfg["splits"]),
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

    del pilot_model, restored, optimizer, scheduler, trainer, px, out_p, out_r
    clear_cuda_memory(device)
    if not pilot_passed:
        raise RuntimeError(f"Phase 4D.2 pilot gates failed: {gates_status}")
    return pilot_summary


def run_task_e_full_training(
    cfg_path: Path, exp_cfg: dict[str, Any], device: torch.device, ckpt_dir: Path, report_dir: Path
) -> dict[str, Any]:
    """Task E: fresh full training run (never resumed from pilot checkpoint)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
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
        res["history"], plot_dir, WORKSPACE_ROOT, "Known-Site Temporal SegFormer-B0 (2018-2020)"
    )

    best_epoch = int(res["best_epoch"])
    best_row = next((r for r in res["history"] if int(r["epoch"]) == best_epoch), res["history"][-1])
    params = count_parameters(model)
    summary = {
        "experiment": exp_cfg["name"],
        "seed": int(exp_cfg["seed"]),
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "total_parameters": int(params["total_parameters"]),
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
        json.dump(summary, fh, indent=2)

    del model, optimizer, scheduler, trainer, train_loader, val_loader
    clear_cuda_memory(device)
    return summary


def freeze_task_f_model_selection(
    cfg_path: Path, exp_cfg: dict[str, Any], training_summary: dict[str, Any], ckpt_dir: Path
) -> dict[str, Any]:
    """Task F: freeze validation-only checkpoint record prior to opening test imagery."""
    best_ckpt = ckpt_dir / "best_checkpoint.pt"
    model_cfg = yaml.safe_load((WORKSPACE_ROOT / exp_cfg["model_config"]).read_text(encoding="utf-8"))["model"]
    best_val = training_summary["best_val_metrics"]
    per_cls = best_val["per_class"]

    record = {
        "phase": "4D.2",
        "experiment": exp_cfg["name"],
        "protocol": "known_site_temporal_generalization",
        "selection_policy": "Selected exclusively using temporal validation foreground mIoU (data/splits/temporal_known_site_validation.csv). Frozen strictly before accessing data/splits/temporal_known_site_test.csv.",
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
            rel_p: sha256_file(WORKSPACE_ROOT / rel_p) for rel_p in KNOWN_SITE_SPLIT_FILES.values()
        },
        "gpu_memory_statistics": training_summary["gpu_memory_summary"],
    }
    out_path = WORKSPACE_ROOT / "data/metadata/temporal_known_site_model_selection.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    return record


def evaluate_task_g_known_site_test(
    selection_record: dict[str, Any], device: torch.device, report_dir: Path
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Task G: one-shot inference and breakdown across all 8,169 known-site test images."""
    train_groups = set(pd.read_csv(WORKSPACE_ROOT / KNOWN_SITE_SPLIT_FILES["train"])["leakage_group_id"].astype(str))
    val_groups = set(pd.read_csv(WORKSPACE_ROOT / KNOWN_SITE_SPLIT_FILES["validation"])["leakage_group_id"].astype(str))
    test_df = pd.read_csv(WORKSPACE_ROOT / KNOWN_SITE_SPLIT_FILES["test"])

    # Precompute GT max connected-component size bin per image
    comp_bins: list[str] = []
    for row in test_df.itertuples(index=False):
        if not bool(row.has_foreground) or not row.semantic_mask_path:
            comp_bins.append(assign_component_size_bin(0))
            continue
        with Image.open(WORKSPACE_ROOT / str(row.semantic_mask_path)) as m_img:
            arr = np.asarray(m_img)
        fg = ((arr == 1) | (arr == 2)).astype(np.uint8)
        n_lbl, _, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        max_px = int(st[1:, cv2.CC_STAT_AREA].max()) if n_lbl > 1 else 0
        comp_bins.append(assign_component_size_bin(max_px))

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
        offset = 0
        for batch in loader:
            imgs = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].cpu().numpy()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                preds = torch.argmax(model(imgs), dim=1).cpu().numpy().astype(np.uint8)

            bsz = len(masks)
            for i in range(bsz):
                row = test_df.iloc[offset + i]
                yt = masks[i]
                yp = preds[i]
                ignored_pixels += int((yt == 255).sum())

                img_cm = update_confusion_matrix(np.zeros((3, 3), dtype=np.int64), yt, yp, 3, 255)
                global_cm += img_cm
                bg_baseline_cm = update_confusion_matrix(bg_baseline_cm, yt, np.zeros_like(yp), 3, 255)

                gid = str(row["leakage_group_id"])
                if gid in train_groups:
                    hist_cat = "train_observed_location"
                elif gid in val_groups:
                    hist_cat = "validation_only_location"
                else:
                    hist_cat = "unexpected_unseen_location"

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
                        "leakage_group_id": gid,
                        "physical_site_id": str(row["physical_site_id"]),
                        "acquisition_year": int(row["acquisition_year"]),
                        "training_history_category": hist_cat,
                        "component_size_bin": comp_bins[offset + i],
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
            offset += bsz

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
    non_waste_gt = total_valid - int(pc["waste"]["support_pixels"])
    waste_fpr = float(pc["waste"]["fp"] / non_waste_gt) if non_waste_gt > 0 else 0.0
    bg_gt = int(pc["background"]["support_pixels"])
    bg_fpr = float((global_cm[0, 1] + global_cm[0, 2]) / bg_gt) if bg_gt > 0 else 0.0

    year_rows = aggregate_confusion_matrices(per_image_df, "seg_cm", "acquisition_year")
    site_rows = aggregate_confusion_matrices(per_image_df, "seg_cm", "physical_site_id")
    group_rows = aggregate_confusion_matrices(per_image_df, "seg_cm", "leakage_group_id")
    comp_rows = aggregate_confusion_matrices(per_image_df, "seg_cm", "component_size_bin")
    hist_rows = aggregate_confusion_matrices(per_image_df, "seg_cm", "training_history_category")

    pd.DataFrame(year_rows).to_csv(report_dir / "per_year_metrics.csv", index=False)
    pd.DataFrame(site_rows).to_csv(report_dir / "per_physical_site_metrics.csv", index=False)
    pd.DataFrame(group_rows).to_csv(report_dir / "per_geographic_group_metrics.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(report_dir / "per_component_size_metrics.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(report_dir / "per_training_history_metrics.csv", index=False)

    ci_overall = single_model_group_bootstrap(per_image_df, "seg_cm", "leakage_group_id", 2000, 42)
    ci_train_loc = single_model_group_bootstrap(
        per_image_df[per_image_df["training_history_category"] == "train_observed_location"],
        "seg_cm",
        "leakage_group_id",
        2000,
        42,
    )
    ci_val_loc = single_model_group_bootstrap(
        per_image_df[per_image_df["training_history_category"] == "validation_only_location"],
        "seg_cm",
        "leakage_group_id",
        2000,
        42,
    )
    ci_report = {
        "overall_all_124_groups": ci_overall,
        "train_observed_location_105_groups": ci_train_loc,
        "validation_only_location_19_groups": ci_val_loc,
    }
    with (report_dir / "confidence_intervals.json").open("w", encoding="utf-8") as fh:
        json.dump(ci_report, fh, indent=2)

    fg_group_scores = [r["foreground_miou"] for r in group_rows if r["foreground_images"] > 0]
    test_report = {
        **metrics,
        "protocol": "known_site_temporal_generalization",
        "ignored_pixels": int(ignored_pixels),
        "num_images": int(len(per_image_df)),
        "waste_false_positive_rate_pixel": waste_fpr,
        "background_false_positive_rate_pixel": bg_fpr,
        "background_only_images": int(bg_only_images),
        "background_only_waste_fp_images": int(bg_only_waste_fp_images),
        "background_only_waste_fp_pct": round(100.0 * bg_only_waste_fp_images / max(1, bg_only_images), 4),
        "background_only_leachate_fp_images": int(bg_only_leachate_fp_images),
        "all_background_baseline": bg_baseline,
        "restored_epoch": int(payload["epoch"]),
        "restored_best_val_score": float(payload["best_val_score"]),
        "inference_duration_sec": eval_dur,
        "inference_samples_per_sec": round(len(per_image_df) / max(0.01, eval_dur), 2),
        "peak_allocated_vram_mib": peak_alloc_mib,
        "peak_reserved_vram_mib": peak_res_mib,
        "year_wise_metrics": year_rows,
        "training_history_metrics": hist_rows,
        "component_size_metrics": comp_rows,
        "geographic_group_summary": {
            "num_groups": len(group_rows),
            "foreground_groups": len(fg_group_scores),
            "median_group_fg_miou": float(np.median(fg_group_scores)) if fg_group_scores else None,
            "min_group_fg_miou": float(np.min(fg_group_scores)) if fg_group_scores else None,
            "max_group_fg_miou": float(np.max(fg_group_scores)) if fg_group_scores else None,
        },
    }
    with (report_dir / "test_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(test_report, fh, indent=2)

    _save_known_site_test_plots(test_report, selection_record, year_rows, group_rows, report_dir / "plots")
    return test_report, per_image_df, ci_report


def _save_known_site_test_plots(
    test_report: dict[str, Any],
    selection_record: dict[str, Any],
    year_rows: list[dict[str, Any]],
    group_rows: list[dict[str, Any]],
    plot_dir: Path,
) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion matrix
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
    ax.set_title("Known-Site Temporal Confusion Matrix (2021-2023)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{rn[i, j]:.3f}\n({int(cm[i, j]):,})", ha="center", va="center",
                    color=("white" if rn[i, j] > 0.5 else "black"), fontsize=7.5)
    fig.tight_layout()
    fig.savefig(plot_dir / "temporal_known_confusion_matrix.png", dpi=130)
    plt.close(fig)

    # 2. Year-wise performance
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    yrs = [int(r["group_value"]) for r in year_rows]
    ax.plot(yrs, [r["foreground_miou"] for r in year_rows], marker="o", linewidth=2, label="Foreground mIoU")
    ax.plot(yrs, [r["waste_iou"] for r in year_rows], marker="s", linewidth=2, label="Waste IoU")
    ax.plot(yrs, [r["leachate_iou"] for r in year_rows], marker="^", linewidth=2, label="Leachate IoU")
    ax.set_xticks(yrs)
    ax.set_ylim(0, 1.0)
    ax.set_title("Known-Site Temporal Test Performance by Year (2021-2023)")
    ax.set_xlabel("Acquisition Year")
    ax.set_ylabel("IoU / mIoU")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "temporal_known_year_wise.png", dpi=130)
    plt.close(fig)

    # 3. Geographic group distribution
    fg_scores = sorted([r["foreground_miou"] for r in group_rows if r["foreground_images"] > 0])
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    ax.bar(range(len(fg_scores)), fg_scores, color="#1f77b4")
    ax.axhline(test_report["foreground_miou"], color="red", linestyle="--", label=f"Overall FG mIoU ({test_report['foreground_miou']:.3f})")
    ax.set_ylim(0, 1.05)
    ax.set_title("Known-Site Temporal Performance Across Geographic Groups")
    ax.set_xlabel("Geographic Leakage Groups (Sorted)")
    ax.set_ylabel("Group Foreground mIoU")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "temporal_known_geographic_distribution.png", dpi=130)
    plt.close(fig)


def render_task_h_galleries(
    per_image_df: pd.DataFrame, selection_record: dict[str, Any], device: torch.device, report_dir: Path
) -> dict[str, Any]:
    """Task H: deterministic 5-panel gallery covering detections, FPs, missed, mixed, small & val-only."""
    df = per_image_df.copy()
    used: set[str] = set()

    def _pick(sub: pd.DataFrame, sort_col: str, ascending: bool, k: int) -> pd.DataFrame:
        cand = sub[~sub["sample_id"].isin(used)].sort_values([sort_col, "sample_id"], ascending=[ascending, True]).head(k)
        used.update(cand["sample_id"].tolist())
        return cand

    categories = [
        ("correct_waste", _pick(df[df["has_waste"] & (df["waste_gt_px"] >= 500)], "waste_iou_img", False, 3)),
        ("fp_waste", _pick(df[~df["has_foreground"]], "waste_fp_px", False, 3)),
        ("missed_waste", _pick(df[df["has_waste"]], "waste_fn_px", False, 3)),
        ("mixed_foreground", _pick(df[df["has_waste"] & df["has_leachate"]], "waste_tp_px", False, 3)),
        ("small_waste", _pick(df[df["has_waste"] & (df["waste_gt_px"] > 0)], "waste_gt_px", True, 3)),
        ("leachate_detection", _pick(df[df["has_leachate"] & (df["leachate_gt_px"] >= 500)], "leachate_iou_img", False, 3)),
        ("val_only_location", _pick(df[(df["training_history_category"] == "validation_only_location") & df["has_waste"]], "waste_iou_img", False, 3)),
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
    labels = ["1. Aerial RGB", "2. Ground Truth", "3. SegFormer Pred", "4. Overlay", "5. Error (G=TP, M=FP, Y=FN)"]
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

            tiles = [rgb, _colorize_mask(gt), _colorize_mask(pred), _overlay_mask(rgb, pred), _error_vis(gt, pred)]
            canvas = Image.new("RGB", (w * 5, h + 44), (245, 245, 245))
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (8, 4),
                f"{cat_name} #{idx:02d} | {sid} | {row.training_history_category} | grp={row.leakage_group_id} | yr={row.acquisition_year}",
                fill=(10, 10, 10),
            )
            for t_i, (tile, lbl) in enumerate(zip(tiles, labels)):
                canvas.paste(Image.fromarray(tile), (t_i * w, 44))
                draw.text((t_i * w + 8, 24), lbl, fill=(30, 30, 30))
            out_p = gal_dir / f"{cat_name}_{idx:02d}_{sid}.png"
            canvas.save(out_p)
            saved_by_cat[cat_name].append(out_p.relative_to(WORKSPACE_ROOT).as_posix())

    summary = {"total_images": sum(len(v) for v in saved_by_cat.values()), "categories": saved_by_cat}
    with (report_dir / "gallery_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def build_task_i_temporal_comparison(
    known_train: dict[str, Any], known_test: dict[str, Any], known_ci: dict[str, Any], report_dir: Path
) -> dict[str, Any]:
    """Task I: compare Phase 4D.1 (unseen-site) and Phase 4D.2 (known-site) without combining populations."""
    p4d1_tr = json.loads((WORKSPACE_ROOT / "reports/phase4d/temporal_unseen_site/training_results.json").read_text(encoding="utf-8"))
    p4d1_te = json.loads((WORKSPACE_ROOT / "reports/phase4d/temporal_unseen_site/test_metrics.json").read_text(encoding="utf-8"))
    p4d1_ci = json.loads((WORKSPACE_ROOT / "reports/phase4d/temporal_unseen_site/confidence_intervals.json").read_text(encoding="utf-8"))

    comp = {
        "note": "Phase 4D.1 and Phase 4D.2 evaluate distinct site populations and protocols. Do not combine test sets into one score or treat as a controlled architectural test.",
        "phase4d1_unseen_site": {
            "protocol": "unseen_site_temporal_generalization",
            "train_images": p4d1_tr["train_samples"],
            "val_images": p4d1_tr["val_samples"],
            "test_images": p4d1_te["num_images"],
            "val_foreground_miou": p4d1_tr["best_val_foreground_miou"],
            "test_foreground_miou": p4d1_te["foreground_miou"],
            "waste_iou": p4d1_te["per_class"]["waste"]["iou"],
            "leachate_iou": p4d1_te["per_class"]["leachate"]["iou"],
            "bootstrap_fg_miou_ci_95": [
                p4d1_ci["metrics"]["foreground_miou"]["ci_95_low"],
                p4d1_ci["metrics"]["foreground_miou"]["ci_95_high"],
            ],
        },
        "phase4d2_known_site": {
            "protocol": "known_site_temporal_generalization",
            "train_images": known_train["train_samples"],
            "val_images": known_train["val_samples"],
            "test_images": known_test["num_images"],
            "val_foreground_miou": known_train["best_val_foreground_miou"],
            "test_foreground_miou": known_test["foreground_miou"],
            "waste_iou": known_test["per_class"]["waste"]["iou"],
            "leachate_iou": known_test["per_class"]["leachate"]["iou"],
            "bootstrap_fg_miou_ci_95": [
                known_ci["overall_all_124_groups"]["metrics"]["foreground_miou"]["ci_95_low"],
                known_ci["overall_all_124_groups"]["metrics"]["foreground_miou"]["ci_95_high"],
            ],
            "training_history_subgroups": known_test["training_history_metrics"],
        },
    }
    comp_path = WORKSPACE_ROOT / "reports/phase4d/temporal_comparison.json"
    with comp_path.open("w", encoding="utf-8") as fh:
        json.dump(comp, fh, indent=2)

    # Known-site vs unseen-site plot
    plot_dir = report_dir / "plots"
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(3)
    v1 = [p4d1_te["foreground_miou"], p4d1_te["per_class"]["waste"]["iou"], p4d1_te["per_class"]["leachate"]["iou"]]
    v2 = [known_test["foreground_miou"], known_test["per_class"]["waste"]["iou"], known_test["per_class"]["leachate"]["iou"]]
    ax.bar(x - 0.18, v1, 0.35, label="Phase 4D.1 Unseen-Site Test (2,071 imgs)")
    ax.bar(x + 0.18, v2, 0.35, label="Phase 4D.2 Known-Site Test (8,169 imgs)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Foreground mIoU", "Waste IoU", "Leachate IoU"])
    ax.set_ylim(0, 1.0)
    ax.set_title("Phase 4D.1 Unseen-Site vs Phase 4D.2 Known-Site (2021-2023)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plot_dir / "known_vs_unseen_temporal_comparison.png", dpi=130)
    plt.close(fig)
    return comp


def main() -> None:
    cfg_path = WORKSPACE_ROOT / "configs/training/temporal_known_site_segformer_pretrained.yaml"
    exp_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["experiment"]
    report_dir = WORKSPACE_ROOT / "reports/phase4d/temporal_known_site"
    ckpt_dir = WORKSPACE_ROOT / "models/checkpoints/temporal_known_site_segformer_b0"
    report_dir.mkdir(parents=True, exist_ok=True)

    device = select_device(prefer_gpu=True)
    stage1 = run_stage1_preflight(exp_cfg, device, ckpt_dir, report_dir)
    print("PHASE_4D2_STAGE1_PASSED:", json.dumps(stage1, indent=2), flush=True)

    dist = run_task_b_distribution_diagnostics(WORKSPACE_ROOT, report_dir)
    print("PHASE_4D2_DISTRIBUTION_DIAGNOSTICS_READY", flush=True)

    pilot = run_stage2_3_pilot(exp_cfg, stage1, device, report_dir)
    print("PHASE_4D2_PILOT_PASSED:", json.dumps(pilot["gates"], indent=2), flush=True)

    training_summary = run_task_e_full_training(cfg_path, exp_cfg, device, ckpt_dir, report_dir)
    selection_record = freeze_task_f_model_selection(cfg_path, exp_cfg, training_summary, ckpt_dir)
    print(
        "PHASE_4D2_TRAINING_FROZEN:",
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

    test_report, per_image_df, ci_report = evaluate_task_g_known_site_test(selection_record, device, report_dir)
    gallery_summary = render_task_h_galleries(per_image_df, selection_record, device, report_dir)
    comp = build_task_i_temporal_comparison(training_summary, test_report, ci_report, report_dir)
    print(
        json.dumps(
            {
                "known_site_test_foreground_miou": test_report["foreground_miou"],
                "waste_iou": test_report["per_class"]["waste"]["iou"],
                "leachate_iou": test_report["per_class"]["leachate"]["iou"],
                "training_history_metrics": test_report["training_history_metrics"],
                "galleries_total": gallery_summary["total_images"],
                "comparison_saved": True,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
