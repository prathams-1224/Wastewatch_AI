"""Phase 4C.5 model comparison and independent spatial test evaluation."""

from __future__ import annotations

import gc
import hashlib
import json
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

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from ml.datasets.image_mask_loader import _extract_rgb_and_valid
from ml.datasets.torch_dataset import WastePNOATorchDataset
from ml.evaluation.area_metrics import (
    compute_image_area_errors,
    compute_patch_pixel_area_m2,
    summarize_patch_area_errors,
)
from ml.evaluation.bootstrap_metrics import paired_group_bootstrap
from ml.evaluation.geographic_metrics import (
    aggregate_confusion_matrices,
    assign_component_size_bin,
    assign_foreground_coverage_bin,
    assign_pixel_spacing_bin,
)
from ml.evaluation.model_comparison import (
    build_comparison_rows,
    compute_bg_only_and_error_stats,
    summarize_rgb_cues_for_error_patches,
)
from ml.evaluation.segmentation_metrics import compute_metrics_from_confusion_matrix, update_confusion_matrix
from ml.models.model_factory import build_model, count_parameters
from ml.training.checkpointing import load_checkpoint
from ml.training.device import select_device
from ml.training.orchestration import verify_integrity_manifest


CLASS_COLORS = {
    0: (20, 20, 20),       # Background (dark)
    1: (0, 140, 255),      # Leachate pond (blue)
    2: (255, 65, 54),      # Waste pile (red)
    255: (140, 140, 140),  # Ignore (gray)
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _clear_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _compute_gt_max_component(test_df: pd.DataFrame) -> list[int]:
    """Compute max GT foreground connected-component pixel area per test image."""
    max_comps: list[int] = []
    for row in test_df.itertuples(index=False):
        if not row.has_foreground or not row.semantic_mask_path:
            max_comps.append(0)
            continue
        mask_p = WORKSPACE_ROOT / str(row.semantic_mask_path)
        with Image.open(mask_p) as img:
            arr = np.asarray(img)
        fg = ((arr == 1) | (arr == 2)).astype(np.uint8)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if n_lbl <= 1:
            max_comps.append(0)
        else:
            max_comps.append(int(stats[1:, cv2.CC_STAT_AREA].max()))
    return max_comps


def _evaluate_model_on_test(
    model_name: str,
    model_cfg_path: str,
    ckpt_path: Path,
    test_df: pd.DataFrame,
    mt_prefixes: set[str],
    mt_cache_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a frozen checkpoint on spatial_test.csv and cache lossless multitemporal masks."""
    model, mcfg = build_model(WORKSPACE_ROOT / model_cfg_path, pretrained=False)
    payload = load_checkpoint(
        ckpt_path,
        model,
        expected_model_name=model_name,
        expected_num_classes=3,
        map_location="cpu",
        restore_rng=False,
    )
    model.to(device)
    model.eval()
    norm = mcfg["normalization"]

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

    mt_cache_dir.mkdir(parents=True, exist_ok=True)
    global_cm = np.zeros((3, 3), dtype=np.int64)
    per_image_cms: list[list[list[int]]] = []
    per_image_stats: list[dict[str, Any]] = []
    ignored_pixels_total = 0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            imgs = batch["image"].to(device, non_blocking=(device.type == "cuda"))
            masks_np = batch["mask"].numpy()
            sample_ids = batch["sample_id"]
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
            preds_np = torch.argmax(logits, dim=1).cpu().numpy().astype(np.uint8)

            for i in range(len(sample_ids)):
                sid = str(sample_ids[i])
                yt = masks_np[i]
                yp = preds_np[i]
                ignored_pixels_total += int((yt == 255).sum())

                cm_i = update_confusion_matrix(
                    np.zeros((3, 3), dtype=np.int64), yt, yp, num_classes=3, ignore_index=255
                )
                global_cm += cm_i
                per_image_cms.append(cm_i.tolist())

                valid = yt != 255
                yp_valid = yp[valid]
                per_image_stats.append(
                    {
                        "pred_waste_px": int((yp_valid == 2).sum()),
                        "pred_leachate_px": int((yp_valid == 1).sum()),
                        "waste_tp_px": int(cm_i[2, 2]),
                        "waste_fp_px": int(cm_i[0, 2] + cm_i[1, 2]),
                        "waste_fn_px": int(cm_i[2, 0] + cm_i[2, 1]),
                        "leachate_tp_px": int(cm_i[1, 1]),
                        "leachate_fp_px": int(cm_i[0, 1] + cm_i[2, 1]),
                        "leachate_fn_px": int(cm_i[1, 0] + cm_i[1, 2]),
                        "waste_as_leachate_px": int(cm_i[2, 1]),
                        "leachate_as_waste_px": int(cm_i[1, 2]),
                    }
                )

                # Cache lossless uint8 mask for unique multitemporal_test_pairs observations
                if sid in mt_prefixes:
                    out_mask = yp.copy()
                    out_mask[~valid] = 255
                    Image.fromarray(out_mask, mode="L").save(mt_cache_dir / f"{sid}.png")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        peak_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)
    else:
        peak_alloc_mib = 0.0
        peak_res_mib = 0.0
    total_sec = round(time.perf_counter() - t0, 2)

    metrics = compute_metrics_from_confusion_matrix(global_cm)
    metrics["ignored_pixels"] = int(ignored_pixels_total)
    metrics["restored_epoch"] = int(payload["epoch"])
    metrics["restored_best_val_score"] = float(payload["best_val_score"])
    metrics["inference_duration_sec"] = total_sec
    metrics["peak_allocated_vram_mib"] = peak_alloc_mib
    metrics["peak_reserved_vram_mib"] = peak_res_mib

    del model, loader, ds
    _clear_cuda(device)
    return {
        "metrics": metrics,
        "per_image_cms": per_image_cms,
        "per_image_stats": per_image_stats,
    }


def _benchmark_efficiency(
    model_name: str,
    model_cfg_path: str,
    ckpt_path: Path,
    sample_df: pd.DataFrame,
    device: torch.device,
) -> dict[str, Any]:
    """Measure model-only GPU latency/throughput, end-to-end throughput, VRAM, and bounded CPU latency."""
    model, mcfg = build_model(WORKSPACE_ROOT / model_cfg_path, pretrained=False)
    load_checkpoint(ckpt_path, model, expected_model_name=model_name, expected_num_classes=3, map_location="cpu", restore_rng=False)
    params = count_parameters(model)
    ckpt_bytes = ckpt_path.stat().st_size
    norm = mcfg["normalization"]

    # Bounded CPU benchmark on 4 samples
    model_cpu = model.to("cpu").eval()
    cpu_in = torch.randn(1, 3, 512, 512)
    with torch.inference_mode():
        _ = model_cpu(cpu_in)
        t_c0 = time.perf_counter()
        for _ in range(4):
            _ = model_cpu(cpu_in)
        cpu_bs1_ms = (time.perf_counter() - t_c0) * 1000.0 / 4.0

    # GPU benchmarks
    model.to(device).eval()
    _clear_cuda(device)
    x1 = torch.randn(1, 3, 512, 512, device=device)
    x8 = torch.randn(8, 3, 512, 512, device=device)
    with torch.inference_mode():
        for _ in range(3):
            with torch.amp.autocast("cuda", enabled=True):
                _ = model(x1)
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        for _ in range(20):
            with torch.amp.autocast("cuda", enabled=True):
                _ = model(x1)
        torch.cuda.synchronize(device)
        gpu_bs1_ms = (time.perf_counter() - t1) * 1000.0 / 20.0

        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(2):
            with torch.amp.autocast("cuda", enabled=True):
                _ = model(x8)
        torch.cuda.synchronize(device)
        t8 = time.perf_counter()
        for _ in range(10):
            with torch.amp.autocast("cuda", enabled=True):
                _ = model(x8)
        torch.cuda.synchronize(device)
        gpu_bs8_sec = (time.perf_counter() - t8) / 10.0
        peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        peak_res_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)

    # End-to-end raster load + preprocess + GPU inference on 32 real samples (4 batches of 8)
    e2e_df = pd.concat([sample_df] * 4, ignore_index=True).head(32)
    ds = WastePNOATorchDataset(e2e_df, WORKSPACE_ROOT, mean=norm["mean"], std=norm["std"], augment=False)
    loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
    t_e0 = time.perf_counter()
    with torch.inference_mode():
        for b in loader:
            imgs = b["image"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=True):
                _ = model(imgs)
        torch.cuda.synchronize(device)
    e2e_dur = time.perf_counter() - t_e0

    del model, x1, x8, ds, loader
    _clear_cuda(device)
    return {
        "model_name": model_name,
        "total_parameters": params["total_parameters"],
        "checkpoint_size_bytes": int(ckpt_bytes),
        "checkpoint_size_mib": round(ckpt_bytes / (1024 ** 2), 2),
        "gpu_bs1_latency_ms": round(gpu_bs1_ms, 2),
        "gpu_bs8_batch_latency_ms": round(gpu_bs8_sec * 1000.0, 2),
        "gpu_bs8_model_only_samples_per_sec": round(8.0 / gpu_bs8_sec, 2),
        "gpu_e2e_loading_and_inference_samples_per_sec": round(32.0 / e2e_dur, 2),
        "gpu_inference_peak_allocated_mib": peak_alloc_mib,
        "gpu_inference_peak_reserved_mib": peak_res_mib,
        "cpu_bs1_latency_ms_bounded_4samples": round(cpu_bs1_ms, 2),
    }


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
            col = np.asarray(CLASS_COLORS[cid], dtype=np.float32)
            out[sel] = (1.0 - alpha) * out[sel] + alpha * col
    return np.clip(out, 0, 255).astype(np.uint8)


def _error_vis(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    # Green = FG TP, Magenta = FG FP, Yellow = FG FN, Dark Gray = TN/Ignore
    vis = np.full((gt.shape[0], gt.shape[1], 3), 25, dtype=np.uint8)
    valid = gt != 255
    gt_fg = (gt > 0) & valid
    pr_fg = (pred > 0) & valid
    vis[gt_fg & pr_fg & (gt == pred)] = (46, 204, 113)
    vis[~gt_fg & pr_fg] = (255, 0, 255)
    vis[gt_fg & ~pr_fg] = (255, 220, 0)
    vis[gt_fg & pr_fg & (gt != pred)] = (0, 255, 255)
    return vis


def _generate_galleries(
    per_image_df: pd.DataFrame,
    seg_ckpt: Path,
    unet_ckpt: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Select deterministic representative (24) and failure-case (12) samples and render 7-panel strips."""
    df = per_image_df.copy()
    df["seg_fg_tp"] = df["seg_waste_tp_px"] + df["seg_leachate_tp_px"]
    df["seg_fg_union"] = df["seg_fg_tp"] + df["seg_waste_fp_px"] + df["seg_leachate_fp_px"] + df["seg_waste_fn_px"] + df["seg_leachate_fn_px"]
    df["seg_fg_iou_img"] = np.where(df["seg_fg_union"] > 0, df["seg_fg_tp"] / df["seg_fg_union"], 1.0)

    # Deterministic representative selection (24 samples)
    rep_parts = [
        df[df["has_waste"]].sort_values("seg_waste_tp_px", ascending=False).head(5),
        df[df["has_leachate"]].sort_values("seg_leachate_tp_px", ascending=False).head(4),
        df[df["has_waste"] & df["has_leachate"]].sort_values("seg_fg_iou_img", ascending=False).head(4),
        df[df["component_size_bin"] == "small_<500px"].sort_values("sample_id").head(4),
        df[df["component_size_bin"] == "large_>5000px"].sort_values("sample_id").head(3),
        df[~df["has_foreground"]].sort_values("seg_pred_waste_px", ascending=True).head(4),
    ]
    rep_df = pd.concat(rep_parts, ignore_index=True).drop_duplicates("sample_id").head(24)

    # Deterministic failure-case selection (12 samples, disjoint from rep_df where possible)
    used_ids = set(rep_df["sample_id"])
    rem_df = df[~df["sample_id"].isin(used_ids)]
    fail_parts = [
        rem_df[rem_df["has_waste"]].sort_values("seg_waste_fn_px", ascending=False).head(4),
        rem_df[~rem_df["has_foreground"]].sort_values("seg_pred_waste_px", ascending=False).head(4),
        rem_df[rem_df["has_foreground"]].sort_values("seg_waste_as_leachate_px", ascending=False).head(2),
        rem_df[rem_df["has_foreground"]].sort_values("seg_fg_iou_img", ascending=True).head(2),
    ]
    fail_df = pd.concat(fail_parts, ignore_index=True).drop_duplicates("sample_id").head(12)

    all_selected = pd.concat([rep_df, fail_df], ignore_index=True).drop_duplicates("sample_id")

    # Run inference on selected samples for both models
    preds_by_model: dict[str, dict[str, np.ndarray]] = {"segformer_b0": {}, "unet_resnet34": {}}
    for mname, cfg_p, ckpt_p in (
        ("segformer_b0", "configs/models/segformer_b0_pretrained.yaml", seg_ckpt),
        ("unet_resnet34", "configs/models/unet_resnet34_pretrained.yaml", unet_ckpt),
    ):
        model, mcfg = build_model(WORKSPACE_ROOT / cfg_p, pretrained=False)
        load_checkpoint(ckpt_p, model, expected_model_name=mname, expected_num_classes=3, map_location="cpu", restore_rng=False)
        model.to(device).eval()
        norm = mcfg["normalization"]
        ds = WastePNOATorchDataset(all_selected, WORKSPACE_ROOT, mean=norm["mean"], std=norm["std"], augment=False)
        with torch.inference_mode():
            for idx in range(len(ds)):
                item = ds[idx]
                x = item["image"].unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    p = torch.argmax(model(x), dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
                preds_by_model[mname][item["sample_id"]] = p
        del model
        _clear_cuda(device)

    rep_dir = WORKSPACE_ROOT / "reports/phase4c/comparison/galleries/representative"
    fail_dir = WORKSPACE_ROOT / "reports/phase4c/comparison/galleries/failure_cases"
    rep_dir.mkdir(parents=True, exist_ok=True)
    fail_dir.mkdir(parents=True, exist_ok=True)

    def _render_set(sub_df: pd.DataFrame, out_dir: Path, tag: str) -> list[str]:
        saved: list[str] = []
        for idx, row in enumerate(sub_df.itertuples(index=False), start=1):
            sid = str(row.sample_id)
            with rasterio.open(WORKSPACE_ROOT / row.image_path) as src:
                rgb, valid = _extract_rgb_and_valid(src)
            if row.semantic_mask_path:
                with Image.open(WORKSPACE_ROOT / row.semantic_mask_path) as m_img:
                    gt = np.asarray(m_img).astype(np.uint8)
            else:
                gt = np.zeros((512, 512), dtype=np.uint8)
            gt[~valid] = 255
            p_seg = preds_by_model["segformer_b0"][sid].copy()
            p_unet = preds_by_model["unet_resnet34"][sid].copy()
            p_seg[~valid] = 255
            p_unet[~valid] = 255

            tiles = [
                rgb,
                _colorize_mask(gt),
                _colorize_mask(p_seg),
                _colorize_mask(p_unet),
                _overlay_mask(rgb, p_seg),
                _overlay_mask(rgb, p_unet),
                _error_vis(gt, p_seg),
            ]
            labels = [
                "1. Aerial RGB",
                "2. GT Mask",
                "3. SegFormer Pred",
                "4. U-Net Pred",
                "5. SegFormer Overlay",
                "6. U-Net Overlay",
                "7. SegFormer Error",
            ]
            w, h = 512, 512
            canvas = Image.new("RGB", (w * 7, h + 44), (245, 245, 245))
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 4), f"{tag} #{idx:02d} | {sid} | grp={row.leakage_group_id} | site={row.physical_site_id} | yr={row.acquisition_year}", fill=(10, 10, 10))
            for t_idx, (tile, lbl) in enumerate(zip(tiles, labels)):
                canvas.paste(Image.fromarray(tile), (t_idx * w, 44))
                draw.text((t_idx * w + 8, 24), lbl, fill=(30, 30, 30))
            out_p = out_dir / f"{tag}_{idx:02d}_{sid}.png"
            canvas.save(out_p)
            saved.append(out_p.relative_to(WORKSPACE_ROOT).as_posix())
        return saved

    rep_paths = _render_set(rep_df, rep_dir, "rep")
    fail_paths = _render_set(fail_df, fail_dir, "fail")
    return {"representative_count": len(rep_paths), "failure_count": len(fail_paths), "representative_paths": rep_paths, "failure_paths": fail_paths}


def _save_comparison_plots(
    val_metrics: dict[str, Any],
    seg_m: dict[str, Any],
    unet_m: dict[str, Any],
    group_df: pd.DataFrame,
    year_df: pd.DataFrame,
    per_image_df: pd.DataFrame,
    bench_seg: dict[str, Any],
    bench_unet: dict[str, Any],
) -> list[str]:
    plot_dir = WORKSPACE_ROOT / "reports/phase4c/comparison/plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    def _finish(fig: plt.Figure, name: str) -> None:
        p = plot_dir / name
        fig.tight_layout()
        fig.savefig(p, dpi=130)
        plt.close(fig)
        saved.append(p.relative_to(WORKSPACE_ROOT).as_posix())

    # 1. Validation vs Test performance
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(3)
    w = 0.25
    seg_v = [val_metrics["segformer_b0"]["val_foreground_miou"], val_metrics["segformer_b0"]["waste_iou"], val_metrics["segformer_b0"]["leachate_iou"]]
    seg_t = [seg_m["foreground_miou"], seg_m["per_class"]["waste"]["iou"], seg_m["per_class"]["leachate"]["iou"]]
    un_v = [val_metrics["unet_resnet34"]["val_foreground_miou"], val_metrics["unet_resnet34"]["waste_iou"], val_metrics["unet_resnet34"]["leachate_iou"]]
    un_t = [unet_m["foreground_miou"], unet_m["per_class"]["waste"]["iou"], unet_m["per_class"]["leachate"]["iou"]]
    ax.bar(x - 1.5 * w, seg_v, w, label="SegFormer Val")
    ax.bar(x - 0.5 * w, seg_t, w, label="SegFormer Test")
    ax.bar(x + 0.5 * w, un_v, w, label="U-Net Val")
    ax.bar(x + 1.5 * w, un_t, w, label="U-Net Test")
    ax.set_xticks(x)
    ax.set_xticklabels(["Foreground mIoU", "Waste IoU", "Leachate IoU"])
    ax.set_ylim(0, 0.85)
    ax.set_title("Validation vs Independent Test Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _finish(fig, "validation_vs_test.png")

    # 2. Per-class IoU comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    cls_labels = ["Background", "Leachate", "Waste", "FG mIoU"]
    xc = np.arange(4)
    ax.bar(xc - 0.18, [seg_m["per_class"]["background"]["iou"], seg_m["per_class"]["leachate"]["iou"], seg_m["per_class"]["waste"]["iou"], seg_m["foreground_miou"]], 0.35, label="SegFormer-B0")
    ax.bar(xc + 0.18, [unet_m["per_class"]["background"]["iou"], unet_m["per_class"]["leachate"]["iou"], unet_m["per_class"]["waste"]["iou"], unet_m["foreground_miou"]], 0.35, label="U-Net ResNet34")
    ax.set_xticks(xc)
    ax.set_xticklabels(cls_labels)
    ax.set_ylim(0, 1.05)
    ax.set_title("Spatial Test Per-Class IoU Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _finish(fig, "per_class_iou_comparison.png")

    # 3. Per-class precision & recall comparison
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pr_labels = ["Leachate Prec", "Leachate Rec", "Waste Prec", "Waste Rec"]
    xp = np.arange(4)
    ax.bar(xp - 0.18, [seg_m["per_class"]["leachate"]["precision"], seg_m["per_class"]["leachate"]["recall"], seg_m["per_class"]["waste"]["precision"], seg_m["per_class"]["waste"]["recall"]], 0.35, label="SegFormer-B0")
    ax.bar(xp + 0.18, [unet_m["per_class"]["leachate"]["precision"], unet_m["per_class"]["leachate"]["recall"], unet_m["per_class"]["waste"]["precision"], unet_m["per_class"]["waste"]["recall"]], 0.35, label="U-Net ResNet34")
    ax.set_xticks(xp)
    ax.set_xticklabels(pr_labels)
    ax.set_ylim(0, 1.05)
    ax.set_title("Spatial Test Foreground Precision & Recall")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    _finish(fig, "per_class_precision_recall.png")

    # 4. Confusion matrices (row-normalized)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, title, m in ((axes[0], "SegFormer-B0 (Row-Norm)", seg_m), (axes[1], "U-Net ResNet34 (Row-Norm)", unet_m)):
        cm = np.asarray(m["confusion_matrix"], dtype=np.float64)
        row_norm = cm / np.maximum(1.0, cm.sum(axis=1, keepdims=True))
        im = ax.imshow(row_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(["BG", "Leachate", "Waste"])
        ax.set_yticklabels(["BG", "Leachate", "Waste"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")
        ax.set_title(title)
        for r in range(3):
            for c in range(3):
                ax.text(c, r, f"{row_norm[r, c]:.3f}", ha="center", va="center", color="white" if row_norm[r, c] > 0.5 else "black", fontsize=9)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    p = plot_dir / "confusion_matrices.png"
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    saved.append(p.relative_to(WORKSPACE_ROOT).as_posix())

    # 5. Geographic performance distribution across leakage groups
    fig, ax = plt.subplots(figsize=(8, 4.5))
    seg_g = group_df[group_df["model"] == "segformer_b0"]["foreground_miou"].dropna()
    un_g = group_df[group_df["model"] == "unet_resnet34"]["foreground_miou"].dropna()
    ax.boxplot([seg_g.to_numpy(), un_g.to_numpy()], tick_labels=["SegFormer-B0", "U-Net ResNet34"])
    ax.set_title("Foreground mIoU Distribution Across 30 Test Leakage Groups")
    ax.set_ylabel("Group Foreground mIoU")
    ax.grid(axis="y", alpha=0.3)
    _finish(fig, "geographic_performance_distribution.png")

    # 6. Performance by acquisition year
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for mname, lbl in (("segformer_b0", "SegFormer-B0"), ("unet_resnet34", "U-Net ResNet34")):
        sub = year_df[year_df["model"] == mname].sort_values("group_value")
        ax.plot(sub["group_value"], sub["foreground_miou"], marker="o", label=lbl)
    ax.set_title("Spatial Test Foreground mIoU by Acquisition Year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Foreground mIoU")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _finish(fig, "performance_by_year.png")

    # 7. Waste-area error distribution (patches with nonzero GT waste)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    nz = per_image_df[per_image_df["ref_waste_area_m2"] > 0]
    ax.hist(nz["seg_waste_signed_error_m2"], bins=30, alpha=0.55, label="SegFormer-B0")
    ax.hist(nz["unet_waste_signed_error_m2"], bins=30, alpha=0.55, label="U-Net ResNet34")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("Patch-Level Signed Waste Area Error (GT Waste > 0)")
    ax.set_xlabel("Predicted - Reference Waste Area (m^2)")
    ax.set_ylabel("Patch Count")
    ax.legend()
    ax.grid(True, alpha=0.3)
    _finish(fig, "waste_area_error_distribution.png")

    # 8. Inference efficiency comparison
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    models = ["SegFormer-B0", "U-Net ResNet34"]
    axes[0].bar(models, [bench_seg["gpu_bs8_model_only_samples_per_sec"], bench_unet["gpu_bs8_model_only_samples_per_sec"]], color=["#2b7bba", "#d95f02"])
    axes[0].set_title("GPU Throughput (BS=8, samples/s)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(models, [bench_seg["gpu_inference_peak_reserved_mib"], bench_unet["gpu_inference_peak_reserved_mib"]], color=["#2b7bba", "#d95f02"])
    axes[1].set_title("Peak Reserved VRAM (BS=8, MiB)")
    axes[1].grid(axis="y", alpha=0.3)
    _finish(fig, "inference_efficiency_comparison.png")

    return saved


def main() -> None:
    device = select_device(prefer_gpu=True)
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for Phase 4C.5 evaluation.")

    comp_dir = WORKSPACE_ROOT / "reports/phase4c/comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)

    # Task 1 verification: model_selection.json must already be frozen
    sel_path = WORKSPACE_ROOT / "data/metadata/model_selection.json"
    if not sel_path.is_file():
        raise FileNotFoundError("data/metadata/model_selection.json must be frozen before test evaluation.")
    selection = json.loads(sel_path.read_text(encoding="utf-8"))

    # Task 3: Verify integrity manifest & spatial_test.csv properties
    manifest_check = verify_integrity_manifest(WORKSPACE_ROOT)
    if not manifest_check["passed"]:
        raise RuntimeError(f"Integrity manifest verification failed: {manifest_check['failures']}")

    test_df = pd.read_csv(WORKSPACE_ROOT / "data/splits/spatial_test.csv")
    train_df = pd.read_csv(WORKSPACE_ROOT / "data/splits/spatial_train.csv")
    val_df = pd.read_csv(WORKSPACE_ROOT / "data/splits/spatial_validation.csv")
    mt_df = pd.read_csv(WORKSPACE_ROOT / "data/splits/multitemporal_test_pairs.csv")
    mt_prefixes = set(mt_df["earlier_prefix"].astype(str)).union(set(mt_df["later_prefix"].astype(str)))

    overlap_tr = len(set(test_df["leakage_group_id"]) & set(train_df["leakage_group_id"]))
    overlap_va = len(set(test_df["leakage_group_id"]) & set(val_df["leakage_group_id"]))
    if overlap_tr != 0 or overlap_va != 0:
        raise RuntimeError(f"Geographic group leakage detected: train={overlap_tr}, val={overlap_va}")

    assert len(test_df) == 3061
    assert test_df["leakage_group_id"].nunique() == 30
    assert test_df["physical_site_id"].nunique() == 35
    assert int(test_df["has_waste"].sum()) == 189
    assert int(test_df["has_leachate"].sum()) == 129

    seg_ckpt = WORKSPACE_ROOT / "models/checkpoints/segformer_b0/best_checkpoint.pt"
    unet_ckpt = WORKSPACE_ROOT / "models/checkpoints/unet_resnet34/best_checkpoint.pt"
    assert _sha256_file(seg_ckpt) == selection["selected_model"]["best_checkpoint_sha256"]
    assert _sha256_file(unet_ckpt) == selection["comparative_baseline"]["best_checkpoint_sha256"]

    # Task 4 & 11: Evaluate both models sequentially & cache multitemporal predictions
    mt_root = WORKSPACE_ROOT / "data/interim/multitemporal_predictions"
    seg_eval = _evaluate_model_on_test(
        "segformer_b0", "configs/models/segformer_b0_pretrained.yaml", seg_ckpt, test_df, mt_prefixes, mt_root / "segformer_b0", device
    )
    unet_eval = _evaluate_model_on_test(
        "unet_resnet34", "configs/models/unet_resnet34_pretrained.yaml", unet_ckpt, test_df, mt_prefixes, mt_root / "unet_resnet34", device
    )

    with (comp_dir / "segformer_test_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(seg_eval["metrics"], fh, indent=2)
    with (comp_dir / "unet_test_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(unet_eval["metrics"], fh, indent=2)

    baseline_all = json.loads((WORKSPACE_ROOT / "data/metadata/background_baseline_metrics.json").read_text(encoding="utf-8"))
    comp_rows = build_comparison_rows(baseline_all["spatial_test"], seg_eval["metrics"], unet_eval["metrics"])
    pd.DataFrame(comp_rows).to_csv(comp_dir / "model_comparison.csv", index=False)
    with (comp_dir / "model_comparison.json").open("w", encoding="utf-8") as fh:
        json.dump({"comparison": comp_rows, "validation_selection": selection["validation_metrics"]}, fh, indent=2)

    # Task 5 & 7: Per-image dataframe, bins, and geodesic physical area metrics
    max_comps = _compute_gt_max_component(test_df)
    per_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(test_df.itertuples(index=False)):
        s_st = seg_eval["per_image_stats"][idx]
        u_st = unet_eval["per_image_stats"][idx]
        px_area = compute_patch_pixel_area_m2(row)
        ref_w_px = int(row.waste_pixel_count)
        ref_l_px = int(row.leachate_pixel_count)
        s_area = compute_image_area_errors(ref_w_px, s_st["pred_waste_px"], ref_l_px, s_st["pred_leachate_px"], px_area)
        u_area = compute_image_area_errors(ref_w_px, u_st["pred_waste_px"], ref_l_px, u_st["pred_leachate_px"], px_area)
        per_rows.append(
            {
                "sample_id": str(row.sample_id),
                "image_path": str(row.image_path),
                "semantic_mask_path": str(row.semantic_mask_path) if pd.notna(row.semantic_mask_path) else "",
                "annotation_status": str(row.annotation_status),
                "acquisition_year": int(row.acquisition_year),
                "leakage_group_id": str(row.leakage_group_id),
                "physical_site_id": str(row.physical_site_id),
                "horizontal_pixel_spacing_m": float(row.horizontal_pixel_spacing_m),
                "pixel_spacing_bin": assign_pixel_spacing_bin(float(row.horizontal_pixel_spacing_m)),
                "foreground_fraction": float(row.foreground_fraction),
                "foreground_coverage_bin": assign_foreground_coverage_bin(float(row.foreground_fraction)),
                "max_gt_component_px": int(max_comps[idx]),
                "component_size_bin": assign_component_size_bin(int(max_comps[idx])),
                "has_foreground": bool(row.has_foreground),
                "has_waste": bool(row.has_waste),
                "has_leachate": bool(row.has_leachate),
                "pixel_area_m2": px_area,
                "ref_waste_area_m2": s_area["ref_waste_area_m2"],
                "ref_leachate_area_m2": s_area["ref_leachate_area_m2"],
                "seg_cm": seg_eval["per_image_cms"][idx],
                "unet_cm": unet_eval["per_image_cms"][idx],
                **{f"seg_{k}": v for k, v in s_st.items()},
                **{f"unet_{k}": v for k, v in u_st.items()},
                "seg_pred_waste_area_m2": s_area["pred_waste_area_m2"],
                "seg_waste_signed_error_m2": s_area["waste_signed_error_m2"],
                "seg_waste_abs_error_m2": s_area["waste_abs_error_m2"],
                "seg_waste_rel_error": s_area["waste_rel_error"],
                "seg_pred_leachate_area_m2": s_area["pred_leachate_area_m2"],
                "seg_leachate_signed_error_m2": s_area["leachate_signed_error_m2"],
                "seg_leachate_abs_error_m2": s_area["leachate_abs_error_m2"],
                "seg_leachate_rel_error": s_area["leachate_rel_error"],
                "unet_pred_waste_area_m2": u_area["pred_waste_area_m2"],
                "unet_waste_signed_error_m2": u_area["waste_signed_error_m2"],
                "unet_waste_abs_error_m2": u_area["waste_abs_error_m2"],
                "unet_waste_rel_error": u_area["waste_rel_error"],
                "unet_pred_leachate_area_m2": u_area["pred_leachate_area_m2"],
                "unet_leachate_signed_error_m2": u_area["leachate_signed_error_m2"],
                "unet_leachate_abs_error_m2": u_area["leachate_abs_error_m2"],
                "unet_leachate_rel_error": u_area["leachate_rel_error"],
            }
        )

    per_image_df = pd.DataFrame(per_rows)
    per_image_df.to_parquet(comp_dir / "per_image_metrics.parquet", index=False)

    # Geographic / year / bin breakdowns
    grp_rows = []
    for mname, col in (("segformer_b0", "seg_cm"), ("unet_resnet34", "unet_cm")):
        for r in aggregate_confusion_matrices(per_image_df, col, "leakage_group_id"):
            grp_rows.append({"model": mname, **r})
    group_df = pd.DataFrame(grp_rows)
    group_df.to_csv(comp_dir / "per_geographic_group_metrics.csv", index=False)

    yr_rows = []
    for mname, col in (("segformer_b0", "seg_cm"), ("unet_resnet34", "unet_cm")):
        for r in aggregate_confusion_matrices(per_image_df, col, "acquisition_year"):
            yr_rows.append({"model": mname, **r})
    year_df = pd.DataFrame(yr_rows)
    year_df.to_csv(comp_dir / "per_year_metrics.csv", index=False)

    stratified = {}
    for gcol in ("physical_site_id", "pixel_spacing_bin", "foreground_coverage_bin", "component_size_bin"):
        stratified[gcol] = {
            "segformer_b0": aggregate_confusion_matrices(per_image_df, "seg_cm", gcol),
            "unet_resnet34": aggregate_confusion_matrices(per_image_df, "unet_cm", gcol),
        }

    area_summary = {
        "segformer_b0": summarize_patch_area_errors(per_image_df, "seg"),
        "unet_resnet34": summarize_patch_area_errors(per_image_df, "unet"),
        "stratified_metrics": stratified,
    }
    with (comp_dir / "area_error_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(area_summary, fh, indent=2)

    # Task 6: False-positive / false-negative error analysis & image RGB cues
    seg_bg_fp_df = per_image_df[~per_image_df["has_foreground"] & (per_image_df["seg_pred_waste_px"] > 0)].sort_values("seg_pred_waste_px", ascending=False)
    seg_missed_w_df = per_image_df[per_image_df["has_waste"]].sort_values("seg_waste_fn_px", ascending=False)
    error_analysis = {
        "segformer_b0": compute_bg_only_and_error_stats(per_image_df, "seg"),
        "unet_resnet34": compute_bg_only_and_error_stats(per_image_df, "unet"),
        "segformer_bg_fp_image_cues": summarize_rgb_cues_for_error_patches(seg_bg_fp_df, WORKSPACE_ROOT, max_samples=24),
        "segformer_missed_waste_image_cues": summarize_rgb_cues_for_error_patches(seg_missed_w_df, WORKSPACE_ROOT, max_samples=24),
    }
    with (comp_dir / "error_analysis.json").open("w", encoding="utf-8") as fh:
        json.dump(error_analysis, fh, indent=2)

    # Task 8: 2,000-replicate paired cluster bootstrap CIs
    ci_summary = paired_group_bootstrap(per_image_df, n_replicates=2000, seed=42)
    with (comp_dir / "confidence_intervals.json").open("w", encoding="utf-8") as fh:
        json.dump(ci_summary, fh, indent=2)

    # Task 9: Efficiency benchmarks
    sample_8_df = test_df.head(8)
    bench_seg = _benchmark_efficiency("segformer_b0", "configs/models/segformer_b0_pretrained.yaml", seg_ckpt, sample_8_df, device)
    bench_unet = _benchmark_efficiency("unet_resnet34", "configs/models/unet_resnet34_pretrained.yaml", unet_ckpt, sample_8_df, device)
    with (comp_dir / "inference_benchmark.json").open("w", encoding="utf-8") as fh:
        json.dump({"segformer_b0": bench_seg, "unet_resnet34": bench_unet}, fh, indent=2)

    # Task 10: Representative (24) & Failure-case (12) galleries
    galleries = _generate_galleries(per_image_df, seg_ckpt, unet_ckpt, device)

    # Task 11: Multitemporal prediction cache manifest
    mt_rows = test_df[test_df["sample_id"].isin(mt_prefixes)].copy()
    mt_rows["segformer_mask_path"] = mt_rows["sample_id"].apply(lambda s: f"data/interim/multitemporal_predictions/segformer_b0/{s}.png")
    mt_rows["unet_mask_path"] = mt_rows["sample_id"].apply(lambda s: f"data/interim/multitemporal_predictions/unet_resnet34/{s}.png")
    mt_rows.to_parquet(mt_root / "multitemporal_prediction_manifest.parquet", index=False)
    mt_cache_status = {
        "multitemporal_pairs_total": int(len(mt_df)),
        "unique_samples_cached": int(len(mt_rows)),
        "segformer_masks_saved": int(sum((WORKSPACE_ROOT / p).is_file() for p in mt_rows["segformer_mask_path"])),
        "unet_masks_saved": int(sum((WORKSPACE_ROOT / p).is_file() for p in mt_rows["unet_mask_path"])),
        "manifest_path": "data/interim/multitemporal_predictions/multitemporal_prediction_manifest.parquet",
        "lossless_format": "uint8 PNG with 0=Background, 1=Leachate, 2=Waste, 255=Invalid/Ignore",
    }
    with (comp_dir / "multitemporal_cache_status.json").open("w", encoding="utf-8") as fh:
        json.dump(mt_cache_status, fh, indent=2)

    # Plots
    plots = _save_comparison_plots(
        selection["validation_metrics"],
        seg_eval["metrics"],
        unet_eval["metrics"],
        group_df,
        year_df,
        per_image_df,
        bench_seg,
        bench_unet,
    )

    print(json.dumps({
        "segformer_test_fg_miou": seg_eval["metrics"]["foreground_miou"],
        "unet_test_fg_miou": unet_eval["metrics"]["foreground_miou"],
        "galleries": {"rep": galleries["representative_count"], "fail": galleries["failure_count"]},
        "mt_cache": mt_cache_status,
        "plots_count": len(plots),
    }, indent=2))


if __name__ == "__main__":
    main()
