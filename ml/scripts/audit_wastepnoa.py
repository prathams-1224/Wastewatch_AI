"""Phase 1 reproducible integrity, annotation, footprint, and statistical audit for WastePNOA."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw
from shapely.geometry import box, mapping
from shapely.strtree import STRtree
from tqdm import tqdm

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from geospatial.indexing.raster_metadata import (
    WGS84_GEOD,
    compute_file_sha256,
    compute_footprint_overlap,
    inspect_raster_metadata,
    parse_wastepnoa_filename,
)
from ml.datasets.wastepnoa import (
    audit_annotation_triplet,
    classify_image_mask_status,
    decode_png_array,
    load_dataset_config,
    parse_annotation_filename,
)


def _compute_stats(values: list[float] | np.ndarray) -> dict[str, float | int | None]:
    if len(values) == 0:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "std": None,
            "p10": None,
            "p25": None,
            "p75": None,
            "p90": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
    }


def _audit_single_image(
    tif_path: Path,
    expected_year: int,
    workspace_root: Path,
) -> dict[str, Any]:
    rel_path = tif_path.relative_to(workspace_root).as_posix()
    file_size = tif_path.stat().st_size
    file_sha256 = compute_file_sha256(tif_path)
    parsed = parse_wastepnoa_filename(tif_path.name)
    meta = inspect_raster_metadata(tif_path, decode_pixels=True)

    rec: dict[str, Any] = {
        "filename": tif_path.name,
        "prefix": parsed.prefix if parsed else tif_path.stem,
        "expected_year": int(expected_year),
        "year": parsed.year if parsed else int(expected_year),
        "landfill_id": parsed.landfill_id if parsed else None,
        "polygon_id": parsed.polygon_id if parsed else None,
        "tile_id": parsed.tile_id if parsed else None,
        "filename_parsed": parsed is not None,
        "year_matches_folder": (parsed.year == expected_year) if parsed else False,
        "image_rel_path": rel_path,
        "file_size_bytes": int(file_size),
        "file_sha256": file_sha256,
    }
    rec.update(meta)
    return rec


def _audit_single_annotation_prefix(
    prefix: str,
    files_by_kind: dict[str, Path],
    workspace_root: Path,
    selected_years: set[int],
) -> dict[str, Any]:
    rec = audit_annotation_triplet(prefix, files_by_kind, decode_masks=True)
    year_info = parse_annotation_filename(f"{prefix}_gtFine_labelIds.png")
    year = year_info["year"] if year_info else None
    rec["year"] = year
    rec["in_selected_period"] = year in selected_years if year is not None else False
    rec["color_rel_path"] = (
        files_by_kind["color"].relative_to(workspace_root).as_posix()
        if "color" in files_by_kind
        else None
    )
    rec["instance_rel_path"] = (
        files_by_kind["instanceIds"].relative_to(workspace_root).as_posix()
        if "instanceIds" in files_by_kind
        else None
    )
    rec["label_rel_path"] = (
        files_by_kind["labelIds"].relative_to(workspace_root).as_posix()
        if "labelIds" in files_by_kind
        else None
    )

    # Connected component sizes for valid label masks in selected period
    rec["waste_cc_areas"] = []
    rec["leachate_cc_areas"] = []
    if (
        rec["in_selected_period"]
        and rec["presence_category"] in ("waste_only", "leachate_only", "both_waste_and_leachate")
        and "labelIds" in files_by_kind
    ):
        ok, arr, _ = decode_png_array(files_by_kind["labelIds"])
        if ok and arr is not None and arr.ndim == 2:
            if rec["waste_pixels"] > 0:
                num_w, _, stats_w, _ = cv2.connectedComponentsWithStats(
                    (arr == 2).astype(np.uint8), connectivity=8
                )
                if num_w > 1:
                    rec["waste_cc_areas"] = [int(a) for a in stats_w[1:, cv2.CC_STAT_AREA]]
            if rec["leachate_pixels"] > 0:
                num_l, _, stats_l, _ = cv2.connectedComponentsWithStats(
                    (arr == 1).astype(np.uint8), connectivity=8
                )
                if num_l > 1:
                    rec["leachate_cc_areas"] = [int(a) for a in stats_l[1:, cv2.CC_STAT_AREA]]
    return rec


def _compute_valid_masked_class_pixels(
    tif_path: Path,
    label_path: Path,
) -> tuple[int, int, int]:
    """Compute (bg, leachate, waste) pixel counts restricted to valid (non-alpha-0, non-nodata) pixels."""
    with rasterio.open(tif_path) as src:
        arr = src.read()
        has_alpha = any(ci == rasterio.enums.ColorInterp.alpha for ci in src.colorinterp) or (
            src.count == 4
        )
        invalid_mask = np.zeros((src.height, src.width), dtype=bool)
        if np.issubdtype(arr.dtype, np.floating):
            invalid_mask |= ~np.isfinite(arr).all(axis=0)
        if has_alpha and src.count >= 4:
            invalid_mask |= arr[3] == 0
        if src.nodata is not None:
            if math.isnan(src.nodata):
                invalid_mask |= np.isnan(arr[: min(3, src.count)]).any(axis=0)
            else:
                invalid_mask |= (arr[: min(3, src.count)] == src.nodata).all(axis=0)

    ok, mask_arr, _ = decode_png_array(label_path)
    if not ok or mask_arr is None:
        return 0, 0, 0
    valid_pixels = mask_arr[~invalid_mask]
    bg = int((valid_pixels == 0).sum())
    leach = int((valid_pixels == 1).sum())
    waste = int((valid_pixels == 2).sum())
    return bg, leach, waste


def _render_color_mask(label_arr: np.ndarray) -> np.ndarray:
    """Render class IDs {0,1,2} into an RGB visualization."""
    rgb = np.zeros((label_arr.shape[0], label_arr.shape[1], 3), dtype=np.uint8)
    rgb[label_arr == 1] = [0, 140, 255]   # Leachate pond: cyan-blue
    rgb[label_arr == 2] = [255, 65, 54]   # Waste pile: red-orange
    return rgb


def _create_sample_triplet_panel(
    tif_path: Path,
    label_path: Path | None,
    color_path: Path | None,
    title_lines: list[str],
    out_path: Path,
) -> None:
    """Save native-resolution side-by-side panel (RGB | Mask | Overlay) for one sample."""
    with rasterio.open(tif_path) as src:
        arr = src.read()
    rgb = np.transpose(arr[:3], (1, 2, 0)).astype(np.uint8)
    h, w, _ = rgb.shape

    if label_path is not None and label_path.is_file():
        ok, mask_arr, _ = decode_png_array(label_path)
        if not ok or mask_arr is None:
            mask_arr = np.zeros((h, w), dtype=np.uint8)
    else:
        mask_arr = np.zeros((h, w), dtype=np.uint8)

    if color_path is not None and color_path.is_file():
        ok_c, color_arr, _ = decode_png_array(color_path)
        if ok_c and color_arr is not None and color_arr.ndim == 3:
            mask_vis = color_arr[:, :, :3].astype(np.uint8)
        else:
            mask_vis = _render_color_mask(mask_arr)
    else:
        mask_vis = _render_color_mask(mask_arr)

    fg_mask = (mask_arr > 0)[:, :, None]
    overlay_vis = np.where(
        fg_mask,
        (0.55 * rgb + 0.45 * _render_color_mask(mask_arr)).astype(np.uint8),
        rgb,
    )

    header_h = 56
    canvas = Image.new("RGB", (w * 3, h + header_h), (245, 245, 245))
    canvas.paste(Image.fromarray(rgb), (0, header_h))
    canvas.paste(Image.fromarray(mask_vis), (w, header_h))
    canvas.paste(Image.fromarray(overlay_vis), (w * 2, header_h))

    draw = ImageDraw.Draw(canvas)
    y_cursor = 6
    for line in title_lines[:3]:
        draw.text((8, y_cursor), line, fill=(20, 20, 20))
        y_cursor += 16

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _save_contact_sheet(panel_paths: list[Path], out_path: Path, cols: int = 2) -> None:
    """Combine native panels into a clean contact sheet."""
    if not panel_paths:
        return
    imgs = [Image.open(p) for p in panel_paths]
    w, h = imgs[0].size
    # Resize panels slightly for contact sheet readability if huge, preserving aspect
    scale = 0.5
    tw, th = int(w * scale), int(h * scale)
    rows = math.ceil(len(imgs) / cols)
    sheet = Image.new("RGB", (cols * tw, rows * th), (255, 255, 255))
    for idx, im in enumerate(imgs):
        r, c = divmod(idx, cols)
        sheet.paste(im.resize((tw, th), Image.Resampling.BILINEAR), (c * tw, r * th))
        im.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def run_audit(
    config_path: Path,
    workspace_root: Path,
    workers: int = 4,
    batch_size: int = 500,
    resume: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = load_dataset_config(config_path)
    year_dirs: dict[int, Path] = {
        int(y): workspace_root / rel for y, rel in cfg["paths"]["year_dirs"].items()
    }
    selected_years = set(year_dirs.keys())
    ann_dir = workspace_root / cfg["paths"]["annotations_dir"]

    meta_dir = workspace_root / "data/metadata"
    reports_dir = workspace_root / "reports/phase1"
    galleries_dir = reports_dir / "galleries"
    fullres_dir = reports_dir / "full_resolution_examples"
    for d in (meta_dir, reports_dir, galleries_dir, fullres_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. File inventory scan
    tif_entries: list[tuple[int, Path]] = []
    unexpected_image_files: list[dict[str, Any]] = []
    image_ext_counts: Counter[str] = Counter()
    filename_counts: Counter[str] = Counter()
    total_image_bytes = 0

    for year, ydir in sorted(year_dirs.items()):
        for p in sorted(ydir.rglob("*")):
            if not p.is_file():
                continue
            ext = p.suffix.lower()
            image_ext_counts[ext] += 1
            if ext == ".tif":
                tif_entries.append((year, p))
                filename_counts[p.name] += 1
                total_image_bytes += p.stat().st_size
            else:
                unexpected_image_files.append(
                    {"year": year, "rel_path": p.relative_to(workspace_root).as_posix(), "ext": ext}
                )

    duplicate_filenames = [name for name, cnt in filename_counts.items() if cnt > 1]

    ann_files_by_prefix: dict[str, dict[str, Path]] = defaultdict(dict)
    ann_ext_counts: Counter[str] = Counter()
    ann_suffix_counts: Counter[str] = Counter()
    unexpected_ann_files: list[str] = []
    duplicate_ann_files: list[str] = []
    total_ann_bytes = 0

    for p in sorted(ann_dir.rglob("*")):
        if not p.is_file():
            continue
        ann_ext_counts[p.suffix.lower()] += 1
        total_ann_bytes += p.stat().st_size
        parsed_ann = parse_annotation_filename(p.name)
        if parsed_ann is None:
            unexpected_ann_files.append(p.relative_to(workspace_root).as_posix())
            continue
        ann_suffix_counts[parsed_ann["kind"]] += 1
        if parsed_ann["kind"] in ann_files_by_prefix[parsed_ann["prefix"]]:
            duplicate_ann_files.append(p.relative_to(workspace_root).as_posix())
        else:
            ann_files_by_prefix[parsed_ann["prefix"]][parsed_ann["kind"]] = p

    # 2. Resumable TIFF integrity & metadata audit
    img_ckpt = meta_dir / ".audit_checkpoint_images.jsonl"
    img_records_by_path: dict[str, dict[str, Any]] = {}
    if resume and img_ckpt.is_file():
        with img_ckpt.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    img_records_by_path[rec["image_rel_path"]] = rec

    pending_tifs = [
        (y, p)
        for y, p in tif_entries
        if p.relative_to(workspace_root).as_posix() not in img_records_by_path
    ]

    if pending_tifs:
        with img_ckpt.open("a", encoding="utf-8") as ckpt_fh:
            for start in range(0, len(pending_tifs), batch_size):
                batch = pending_tifs[start : start + batch_size]
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futures = [
                        ex.submit(_audit_single_image, p, y, workspace_root) for y, p in batch
                    ]
                    for fut in tqdm(
                        as_completed(futures),
                        total=len(futures),
                        desc=f"Auditing TIFFs ({start + 1}-{min(start + len(batch), len(pending_tifs))}/{len(pending_tifs)})",
                    ):
                        rec = fut.result()
                        img_records_by_path[rec["image_rel_path"]] = rec
                        ckpt_fh.write(json.dumps(rec) + "\n")
                ckpt_fh.flush()

    # 3. Resumable annotation archive audit
    ann_ckpt = meta_dir / ".audit_checkpoint_annotations.jsonl"
    ann_records_by_prefix: dict[str, dict[str, Any]] = {}
    if resume and ann_ckpt.is_file():
        with ann_ckpt.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    ann_records_by_prefix[rec["prefix"]] = rec

    pending_prefixes = [
        prefix for prefix in sorted(ann_files_by_prefix.keys()) if prefix not in ann_records_by_prefix
    ]
    if pending_prefixes:
        with ann_ckpt.open("a", encoding="utf-8") as ckpt_fh:
            for start in range(0, len(pending_prefixes), batch_size):
                batch = pending_prefixes[start : start + batch_size]
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    futures = [
                        ex.submit(
                            _audit_single_annotation_prefix,
                            prefix,
                            ann_files_by_prefix[prefix],
                            workspace_root,
                            selected_years,
                        )
                        for prefix in batch
                    ]
                    for fut in tqdm(
                        as_completed(futures),
                        total=len(futures),
                        desc=f"Auditing Annotations ({start + 1}-{min(start + len(batch), len(pending_prefixes))}/{len(pending_prefixes)})",
                    ):
                        rec = fut.result()
                        ann_records_by_prefix[rec["prefix"]] = rec
                        ckpt_fh.write(json.dumps(rec) + "\n")
                ckpt_fh.flush()

    # Summarize annotation archive integrity
    selected_ann_records = {
        k: v for k, v in ann_records_by_prefix.items() if v.get("in_selected_period")
    }
    out_of_scope_ann_records = {
        k: v for k, v in ann_records_by_prefix.items() if not v.get("in_selected_period")
    }

    incomplete_ann_count = sum(1 for v in selected_ann_records.values() if not v["triplet_complete"])
    corrupt_ann_count = sum(1 for v in selected_ann_records.values() if v["corrupt_files"])
    invalid_cls_ann_count = sum(1 for v in selected_ann_records.values() if v["invalid_classes"])
    archive_integrity_verified = (len(unexpected_ann_files) == 0 and corrupt_ann_count == 0)

    # 4. Image-Mask correspondence & valid pixel masking
    inventory_rows: list[dict[str, Any]] = []
    issues_rows: list[dict[str, Any]] = []
    matched_prefixes: set[str] = set()

    for _, p in tif_entries:
        rel_path = p.relative_to(workspace_root).as_posix()
        img_rec = dict(img_records_by_path[rel_path])
        prefix = img_rec["prefix"]
        ann_rec = ann_records_by_prefix.get(prefix)
        if ann_rec is not None:
            matched_prefixes.add(prefix)

        status = classify_image_mask_status(
            image_readable=bool(img_rec["readable"]),
            image_width=img_rec["width"],
            image_height=img_rec["height"],
            ann_record=ann_rec,
            archive_integrity_verified=archive_integrity_verified,
        )
        img_rec["audit_status"] = status
        img_rec["color_mask_rel_path"] = ann_rec["color_rel_path"] if ann_rec else None
        img_rec["instance_mask_rel_path"] = ann_rec["instance_rel_path"] if ann_rec else None
        img_rec["label_mask_rel_path"] = ann_rec["label_rel_path"] if ann_rec else None
        img_rec["presence_category"] = (
            ann_rec["presence_category"] if ann_rec else ("background_only" if status == "valid_background_only" else "unresolved")
        )

        # Pixel counts excluding invalid/transparent pixels
        if status == "valid_background_only":
            valid_px = int(img_rec["valid_pixel_count"] or 0)
            img_rec["valid_bg_pixels"] = valid_px
            img_rec["valid_leachate_pixels"] = 0
            img_rec["valid_waste_pixels"] = 0
        elif status == "valid_foreground_annotation" and ann_rec is not None:
            if (img_rec["invalid_pixel_count"] or 0) > 0:
                bg_v, leach_v, waste_v = _compute_valid_masked_class_pixels(
                    p, workspace_root / ann_rec["label_rel_path"]
                )
            else:
                bg_v = int(ann_rec["bg_pixels"])
                leach_v = int(ann_rec["leachate_pixels"])
                waste_v = int(ann_rec["waste_pixels"])
            img_rec["valid_bg_pixels"] = bg_v
            img_rec["valid_leachate_pixels"] = leach_v
            img_rec["valid_waste_pixels"] = waste_v
        else:
            img_rec["valid_bg_pixels"] = 0
            img_rec["valid_leachate_pixels"] = 0
            img_rec["valid_waste_pixels"] = 0

        valid_denom = (
            img_rec["valid_bg_pixels"]
            + img_rec["valid_leachate_pixels"]
            + img_rec["valid_waste_pixels"]
        )
        img_rec["valid_class_denominator"] = valid_denom
        img_rec["waste_fraction"] = (
            img_rec["valid_waste_pixels"] / valid_denom if valid_denom > 0 else 0.0
        )
        img_rec["leachate_fraction"] = (
            img_rec["valid_leachate_pixels"] / valid_denom if valid_denom > 0 else 0.0
        )
        img_rec["foreground_fraction"] = (
            (img_rec["valid_waste_pixels"] + img_rec["valid_leachate_pixels"]) / valid_denom
            if valid_denom > 0
            else 0.0
        )

        if status not in ("valid_foreground_annotation", "valid_background_only"):
            issues_rows.append(
                {
                    "issue_type": status,
                    "prefix": prefix,
                    "year": img_rec["year"],
                    "rel_path": rel_path,
                    "detail": img_rec.get("error") or (ann_rec.get("corrupt_files") if ann_rec else ""),
                }
            )
        if img_rec["readable"] and not img_rec["plausible_spain"]:
            issues_rows.append(
                {
                    "issue_type": "implausible_spain_footprint",
                    "prefix": prefix,
                    "year": img_rec["year"],
                    "rel_path": rel_path,
                    "detail": f"bbox=({img_rec['lon_min']}, {img_rec['lat_min']}, {img_rec['lon_max']}, {img_rec['lat_max']})",
                }
            )
        inventory_rows.append(img_rec)

    # Selected-period annotations without corresponding TIFF files
    missing_image_prefixes = sorted(set(selected_ann_records.keys()) - matched_prefixes)
    for mp in missing_image_prefixes:
        ann_rec = selected_ann_records[mp]
        issues_rows.append(
            {
                "issue_type": "missing_image_for_annotation",
                "prefix": mp,
                "year": ann_rec["year"],
                "rel_path": ann_rec.get("label_rel_path") or "",
                "detail": "Annotation exists in selected 2018-2023 period without matching TIFF.",
            }
        )

    df = pd.DataFrame(inventory_rows)
    df.to_parquet(meta_dir / "wastepnoa_inventory.parquet", index=False)
    df.to_csv(meta_dir / "wastepnoa_inventory.csv", index=False)
    pd.DataFrame(issues_rows).to_csv(meta_dir / "wastepnoa_issues.csv", index=False)

    # 5. Class statistics & connected components
    valid_df = df[df["audit_status"].isin(["valid_foreground_annotation", "valid_background_only"])]
    fg_df = df[df["audit_status"] == "valid_foreground_annotation"]

    waste_cc_all: list[int] = []
    leachate_cc_all: list[int] = []
    for pfx in fg_df["prefix"]:
        ann_rec = ann_records_by_prefix.get(pfx)
        if ann_rec:
            waste_cc_all.extend(ann_rec.get("waste_cc_areas", []))
            leachate_cc_all.extend(ann_rec.get("leachate_cc_areas", []))

    per_year_stats: dict[str, Any] = {}
    for year, ygrp in df.groupby("year"):
        y_valid = ygrp[ygrp["audit_status"].isin(["valid_foreground_annotation", "valid_background_only"])]
        y_fg = ygrp[ygrp["audit_status"] == "valid_foreground_annotation"]
        bg_px = int(y_valid["valid_bg_pixels"].sum())
        l_px = int(y_valid["valid_leachate_pixels"].sum())
        w_px = int(y_valid["valid_waste_pixels"].sum())
        inv_px = int(y_valid["invalid_pixel_count"].fillna(0).sum())
        denom = bg_px + l_px + w_px
        per_year_stats[str(year)] = {
            "total_tifs": int(len(ygrp)),
            "usable_images": int(len(y_valid)),
            "foreground_images": int(len(y_fg)),
            "background_only_images": int((y_valid["audit_status"] == "valid_background_only").sum()),
            "waste_containing_images": int((y_valid["valid_waste_pixels"] > 0).sum()),
            "leachate_containing_images": int((y_valid["valid_leachate_pixels"] > 0).sum()),
            "both_classes_images": int(
                ((y_valid["valid_waste_pixels"] > 0) & (y_valid["valid_leachate_pixels"] > 0)).sum()
            ),
            "invalid_or_unresolved": int(len(ygrp) - len(y_valid)),
            "background_pixels": bg_px,
            "leachate_pixels": l_px,
            "waste_pixels": w_px,
            "invalid_transparent_pixels": inv_px,
            "valid_pixel_denominator": denom,
            "background_pct": (100.0 * bg_px / denom) if denom else 0.0,
            "leachate_pct": (100.0 * l_px / denom) if denom else 0.0,
            "waste_pct": (100.0 * w_px / denom) if denom else 0.0,
        }

    total_bg = int(valid_df["valid_bg_pixels"].sum())
    total_l = int(valid_df["valid_leachate_pixels"].sum())
    total_w = int(valid_df["valid_waste_pixels"].sum())
    total_inv = int(valid_df["invalid_pixel_count"].fillna(0).sum())
    total_denom = total_bg + total_l + total_w

    waste_cov_fg = valid_df.loc[valid_df["valid_waste_pixels"] > 0, "waste_fraction"].tolist()
    leach_cov_fg = valid_df.loc[valid_df["valid_leachate_pixels"] > 0, "leachate_fraction"].tolist()
    fg_cov_all = fg_df["foreground_fraction"].tolist()

    class_statistics = {
        "overall": {
            "total_tifs": int(len(df)),
            "usable_images": int(len(valid_df)),
            "foreground_images": int(len(fg_df)),
            "background_only_images": int((valid_df["audit_status"] == "valid_background_only").sum()),
            "waste_containing_images": int((valid_df["valid_waste_pixels"] > 0).sum()),
            "leachate_containing_images": int((valid_df["valid_leachate_pixels"] > 0).sum()),
            "both_classes_images": int(
                ((valid_df["valid_waste_pixels"] > 0) & (valid_df["valid_leachate_pixels"] > 0)).sum()
            ),
            "invalid_or_unresolved": int(len(df) - len(valid_df)),
            "background_pixels": total_bg,
            "leachate_pixels": total_l,
            "waste_pixels": total_w,
            "invalid_transparent_pixels": total_inv,
            "valid_pixel_denominator": total_denom,
            "background_pct": (100.0 * total_bg / total_denom) if total_denom else 0.0,
            "leachate_pct": (100.0 * total_l / total_denom) if total_denom else 0.0,
            "waste_pct": (100.0 * total_w / total_denom) if total_denom else 0.0,
        },
        "per_year": per_year_stats,
        "coverage_stats_foreground_images": {
            "foreground_fraction": _compute_stats(fg_cov_all),
            "waste_fraction_where_present": _compute_stats(waste_cov_fg),
            "leachate_fraction_where_present": _compute_stats(leach_cov_fg),
        },
        "connected_component_pixel_areas": {
            "waste": _compute_stats(waste_cc_all),
            "leachate": _compute_stats(leachate_cc_all),
        },
    }
    with (meta_dir / "class_statistics.json").open("w", encoding="utf-8") as fh:
        json.dump(class_statistics, fh, indent=2)

    # 6. Geographic Footprints GeoJSON
    footprint_features = []
    valid_geo_df = valid_df[valid_df["plausible_spain"] == True]
    for row in valid_geo_df.itertuples(index=False):
        poly = box(row.lon_min, row.lat_min, row.lon_max, row.lat_max)
        footprint_features.append(
            {
                "type": "Feature",
                "geometry": mapping(poly),
                "properties": {
                    "prefix": row.prefix,
                    "year": int(row.year),
                    "landfill_id": row.landfill_id,
                    "polygon_id": row.polygon_id,
                    "tile_id": row.tile_id,
                    "audit_status": row.audit_status,
                    "crs": row.crs,
                    "pixel_spacing_x_m": row.pixel_spacing_x_m,
                    "pixel_spacing_y_m": row.pixel_spacing_y_m,
                    "area_m2": row.area_m2,
                },
            }
        )
    with (meta_dir / "image_footprints.geojson").open("w", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection", "features": footprint_features}, fh)

    # 7. Landfill site inventory & GeoJSON
    site_rows = []
    site_features = []
    for lid, grp in valid_geo_df.groupby("landfill_id"):
        years_present = sorted({int(y) for y in grp["year"].tolist()})
        fg_grp = grp[grp["audit_status"] == "valid_foreground_annotation"]
        fg_years = sorted({int(y) for y in fg_grp["year"].tolist()})
        lon_min, lat_min = float(grp["lon_min"].min()), float(grp["lat_min"].min())
        lon_max, lat_max = float(grp["lon_max"].max()), float(grp["lat_max"].max())
        _, _, diag_m = WGS84_GEOD.inv(lon_min, lat_min, lon_max, lat_max)
        diag_km = abs(diag_m) / 1000.0
        site_rows.append(
            {
                "landfill_id": str(lid),
                "image_count": int(len(grp)),
                "foreground_image_count": int(len(fg_grp)),
                "waste_image_count": int((grp["valid_waste_pixels"] > 0).sum()),
                "leachate_image_count": int((grp["valid_leachate_pixels"] > 0).sum()),
                "year_count": len(years_present),
                "years": ",".join(map(str, years_present)),
                "foreground_year_count": len(fg_years),
                "foreground_years": ",".join(map(str, fg_years)),
                "lon_min": lon_min,
                "lat_min": lat_min,
                "lon_max": lon_max,
                "lat_max": lat_max,
                "bbox_diagonal_km": round(diag_km, 3),
                "geographically_inconsistent_flag": bool(diag_km > 15.0),
            }
        )
        site_features.append(
            {
                "type": "Feature",
                "geometry": mapping(box(lon_min, lat_min, lon_max, lat_max)),
                "properties": site_rows[-1],
            }
        )

    site_df = pd.DataFrame(site_rows).sort_values("image_count", ascending=False)
    site_df.to_csv(meta_dir / "landfill_site_inventory.csv", index=False)
    with (meta_dir / "landfill_sites.geojson").open("w", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection", "features": site_features}, fh)

    # 8. Preliminary Temporal Feasibility & Bounded Footprint Overlap Check
    temporal_key_groups = defaultdict(list)
    for row in valid_geo_df.itertuples(index=False):
        if row.landfill_id and row.polygon_id and row.tile_id:
            key = (str(row.landfill_id), str(row.polygon_id), str(row.tile_id))
            temporal_key_groups[key].append(row)

    matching_keys = {k: v for k, v in temporal_key_groups.items() if len({r.year for r in v}) >= 2}
    sorted_keys = sorted(matching_keys.keys())
    sampled_keys = sorted_keys[:200]
    temporal_rows = []
    for k in sampled_keys:
        rows_k = sorted(matching_keys[k], key=lambda r: r.year)
        base = rows_k[0]
        base_poly = box(base.lon_min, base.lat_min, base.lon_max, base.lat_max)
        for other in rows_k[1:]:
            other_poly = box(other.lon_min, other.lat_min, other.lon_max, other.lat_max)
            ov = compute_footprint_overlap(base_poly, other_poly)
            grid_aligned = (
                abs(base.transform_a - other.transform_a) < 1e-12
                and abs(base.transform_e - other.transform_e) < 1e-12
                and abs(base.transform_c - other.transform_c) < 1e-9
                and abs(base.transform_f - other.transform_f) < 1e-9
            )
            temporal_rows.append(
                {
                    "landfill_id": k[0],
                    "polygon_id": k[1],
                    "tile_id": k[2],
                    "year_a": int(base.year),
                    "year_b": int(other.year),
                    "iou": round(ov["iou"], 6),
                    "intersection_area_m2": round(ov["intersection_area_m2"], 2),
                    "exact_grid_aligned": bool(grid_aligned),
                }
            )
    pd.DataFrame(temporal_rows).to_csv(meta_dir / "temporal_candidates.csv", index=False)

    # 9. Duplication and Data Leakage Investigation (O(N log N) via hashes + STRtree)
    file_hash_dups = df[df["file_sha256"].duplicated(keep=False)]
    rgb_hash_dups = df[df["rgb_sha256"].notna() & df["rgb_sha256"].duplicated(keep=False)]

    same_year_overlap_pairs = 0
    same_year_identical_fp_pairs = 0
    cross_year_overlap_pairs = 0

    polys = [box(r.lon_min, r.lat_min, r.lon_max, r.lat_max) for r in valid_geo_df.itertuples(index=False)]
    years_arr = valid_geo_df["year"].to_numpy()
    if polys:
        tree = STRtree(polys)
        for i, p in enumerate(polys):
            cand_indices = tree.query(p)
            for j in cand_indices:
                if j <= i:
                    continue
                inter = p.intersection(polys[j])
                if inter.is_empty or inter.area <= 0:
                    continue
                if years_arr[i] == years_arr[j]:
                    same_year_overlap_pairs += 1
                    if p.equals_exact(polys[j], tolerance=1e-7):
                        same_year_identical_fp_pairs += 1
                else:
                    cross_year_overlap_pairs += 1

    # 10. Plots
    years_sorted = sorted(per_year_stats.keys())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(years_sorted, [per_year_stats[y]["usable_images"] for y in years_sorted], color="#2b6cb0")
    ax.set_title("Usable WastePNOA Images per Acquisition Year (2018-2023)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Image Count")
    fig.tight_layout()
    fig.savefig(reports_dir / "images_per_year.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fg_counts = [per_year_stats[y]["foreground_images"] for y in years_sorted]
    bg_counts = [per_year_stats[y]["background_only_images"] for y in years_sorted]
    ax.bar(years_sorted, fg_counts, label="Foreground-Annotated", color="#e53e3e")
    ax.bar(years_sorted, bg_counts, bottom=fg_counts, label="Background-Only", color="#a0aec0")
    ax.set_title("Foreground vs Background-Only Images per Year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Image Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports_dir / "foreground_background_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    cls_labels = ["Background (0)", "Leachate pond (1)", "Waste pile (2)"]
    cls_pcts = [
        class_statistics["overall"]["background_pct"],
        class_statistics["overall"]["leachate_pct"],
        class_statistics["overall"]["waste_pct"],
    ]
    ax.bar(cls_labels, cls_pcts, color=["#718096", "#3182ce", "#e53e3e"])
    ax.set_yscale("log")
    ax.set_title("Pixel-Level Class Distribution (% of Valid Pixels, Log Scale)")
    ax.set_ylabel("Percentage (%)")
    fig.tight_layout()
    fig.savefig(reports_dir / "class_pixel_distribution.png", dpi=150)
    plt.close(fig)

    if waste_cov_fg:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(np.asarray(waste_cov_fg) * 100.0, bins=40, color="#dd6b20", edgecolor="white")
        ax.set_title("Waste Coverage Distribution (% of Valid Pixels where Present)")
        ax.set_xlabel("Waste Coverage (%)")
        ax.set_ylabel("Image Count")
        fig.tight_layout()
        fig.savefig(reports_dir / "waste_coverage_distribution.png", dpi=150)
        plt.close(fig)

    if leach_cov_fg:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(np.asarray(leach_cov_fg) * 100.0, bins=40, color="#3182ce", edgecolor="white")
        ax.set_title("Leachate Coverage Distribution (% of Valid Pixels where Present)")
        ax.set_xlabel("Leachate Coverage (%)")
        ax.set_ylabel("Image Count")
        fig.tight_layout()
        fig.savefig(reports_dir / "leachate_coverage_distribution.png", dpi=150)
        plt.close(fig)

    spacings_x = valid_geo_df["pixel_spacing_x_m"].dropna().to_numpy()
    if spacings_x.size > 0:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(spacings_x, bins=40, color="#38a169", edgecolor="white")
        ax.set_title("Approximate Horizontal Ground Pixel Spacing Distribution")
        ax.set_xlabel("Pixel Spacing X (metres)")
        ax.set_ylabel("Image Count")
        fig.tight_layout()
        fig.savefig(reports_dir / "ground_pixel_spacing_distribution.png", dpi=150)
        plt.close(fig)

    if not site_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        yr_counts = site_df["year_count"].value_counts().sort_index()
        ax.bar([str(k) for k in yr_counts.index], yr_counts.values, color="#805ad5")
        ax.set_title("Landfill IDs by Number of Available Acquisition Years")
        ax.set_xlabel("Acquisition Years Present")
        ax.set_ylabel("Unique Landfill ID Count")
        fig.tight_layout()
        fig.savefig(reports_dir / "landfill_site_distribution.png", dpi=150)
        plt.close(fig)

    # 11. Visual Quality and Annotation Review Galleries (reproducible seed=42)
    rng = np.random.default_rng(42)

    def _sample_rows(sub_df: pd.DataFrame, n: int) -> pd.DataFrame:
        if len(sub_df) <= n:
            return sub_df
        idx = rng.choice(len(sub_df), size=n, replace=False)
        return sub_df.iloc[sorted(idx)]

    gallery_specs: dict[str, pd.DataFrame] = {}
    waste_frames = [
        _sample_rows(valid_df[(valid_df["year"] == y) & (valid_df["valid_waste_pixels"] > 0)], 4)
        for y in sorted(selected_years)
    ]
    gallery_specs["A_waste_samples"] = pd.concat(waste_frames, ignore_index=True)

    leach_frames = [
        _sample_rows(valid_df[(valid_df["year"] == y) & (valid_df["valid_leachate_pixels"] > 0)], 4)
        for y in sorted(selected_years)
    ]
    gallery_specs["B_leachate_samples"] = pd.concat(leach_frames, ignore_index=True)

    bg_frames = [
        _sample_rows(
            valid_df[(valid_df["audit_status"] == "valid_background_only") & (valid_df["year"] == y)],
            4,
        )
        for y in sorted(selected_years)
    ]
    gallery_specs["C_background_only_samples"] = pd.concat(bg_frames, ignore_index=True)

    mixed_df = valid_df[(valid_df["valid_waste_pixels"] > 0) & (valid_df["valid_leachate_pixels"] > 0)]
    gallery_specs["D_mixed_foreground_samples"] = _sample_rows(mixed_df, 8)

    small_fg = fg_df.sort_values("foreground_fraction", ascending=True).head(8)
    gallery_specs["E_small_foreground_samples"] = small_fg

    large_fg = fg_df.sort_values("foreground_fraction", ascending=False).head(8)
    gallery_specs["F_large_foreground_samples"] = large_fg

    unusual_df = df[~df["audit_status"].isin(["valid_foreground_annotation", "valid_background_only"])]
    if len(unusual_df) == 0:
        unusual_df = df[df["band_count"] != 4].head(8)
    gallery_specs["G_unusual_or_invalid_samples"] = unusual_df.head(8)

    gallery_paths: dict[str, str] = {}
    for gname, gdf in gallery_specs.items():
        if gdf.empty:
            continue
        panel_paths: list[Path] = []
        g_full_dir = fullres_dir / gname
        for row in gdf.itertuples(index=False):
            tif_p = workspace_root / row.image_rel_path
            lbl_p = (
                (workspace_root / row.label_mask_rel_path)
                if isinstance(row.label_mask_rel_path, str) and row.label_mask_rel_path
                else None
            )
            col_p = (
                (workspace_root / row.color_mask_rel_path)
                if isinstance(row.color_mask_rel_path, str) and row.color_mask_rel_path
                else None
            )
            sx = f"{row.pixel_spacing_x_m:.3f}m" if pd.notna(row.pixel_spacing_x_m) else "N/A"
            sy = f"{row.pixel_spacing_y_m:.3f}m" if pd.notna(row.pixel_spacing_y_m) else "N/A"
            title_lines = [
                f"{row.filename} | Year: {row.year} | Landfill: {row.landfill_id}",
                f"Status: {row.audit_status} | Spacing: {sx} x {sy}",
                f"Valid px -> BG: {row.valid_bg_pixels}, Leachate: {row.valid_leachate_pixels}, Waste: {row.valid_waste_pixels}",
            ]
            out_panel = g_full_dir / f"{row.prefix}_panel.png"
            _create_sample_triplet_panel(tif_p, lbl_p, col_p, title_lines, out_panel)
            panel_paths.append(out_panel)
        sheet_path = galleries_dir / f"{gname}.png"
        _save_contact_sheet(panel_paths, sheet_path, cols=2)
        gallery_paths[gname] = sheet_path.relative_to(workspace_root).as_posix()

    # 12. Save summary JSONs
    duration_sec = time.perf_counter() - t0
    annotation_audit_summary = {
        "total_png_files_in_annotations_dir": int(sum(ann_ext_counts.values())),
        "total_annotation_bytes": int(total_ann_bytes),
        "suffix_counts": dict(ann_suffix_counts),
        "unexpected_files": unexpected_ann_files,
        "duplicate_annotation_files": duplicate_ann_files,
        "selected_period_prefixes_2018_2023": int(len(selected_ann_records)),
        "out_of_scope_prefixes_2013_2017": int(len(out_of_scope_ann_records)),
        "selected_period_incomplete_triplets": int(incomplete_ann_count),
        "selected_period_corrupt_annotations": int(corrupt_ann_count),
        "selected_period_invalid_classes": int(invalid_cls_ann_count),
        "selected_period_missing_images": missing_image_prefixes,
        "archive_integrity_verified": bool(archive_integrity_verified),
    }
    with (meta_dir / "wastepnoa_annotation_audit.json").open("w", encoding="utf-8") as fh:
        json.dump(annotation_audit_summary, fh, indent=2)

    audit_summary = {
        "duration_seconds": round(duration_sec, 2),
        "total_tif_count": int(len(df)),
        "total_image_storage_bytes": int(total_image_bytes),
        "total_dataset_storage_bytes": int(total_image_bytes + total_ann_bytes),
        "unexpected_image_files": unexpected_image_files,
        "duplicate_filenames": duplicate_filenames,
        "audit_status_counts": {str(k): int(v) for k, v in df["audit_status"].value_counts().items()},
        "crs_distribution": {str(k): int(v) for k, v in df["crs"].fillna("missing").value_counts().items()},
        "band_count_distribution": {str(k): int(v) for k, v in df["band_count"].fillna(-1).astype(int).value_counts().items()},
        "dimension_distribution": {
            f"{int(w)}x{int(h)}": int(c)
            for (w, h), c in df.groupby(["width", "height"], dropna=False).size().items()
        },
        "pixel_spacing_x_m_stats": _compute_stats(valid_geo_df["pixel_spacing_x_m"].dropna().tolist()),
        "pixel_spacing_y_m_stats": _compute_stats(valid_geo_df["pixel_spacing_y_m"].dropna().tolist()),
        "alpha_and_nodata": {
            "images_with_alpha_band": int(df["has_alpha"].sum()),
            "images_with_nodata_tag": int(df["nodata"].notna().sum()),
            "images_with_transparent_or_invalid_pixels": int((df["invalid_pixel_count"].fillna(0) > 0).sum()),
            "total_invalid_or_transparent_pixels": total_inv,
        },
        "landfill_inventory": {
            "unique_landfill_ids": int(len(site_df)),
            "landfills_with_1_year": int((site_df["year_count"] == 1).sum()),
            "landfills_with_2_years": int((site_df["year_count"] == 2).sum()),
            "landfills_with_3_years": int((site_df["year_count"] == 3).sum()),
            "landfills_with_4_plus_years": int((site_df["year_count"] >= 4).sum()),
            "fg_landfills_with_1_year": int((site_df["foreground_year_count"] == 1).sum()),
            "fg_landfills_with_2_years": int((site_df["foreground_year_count"] == 2).sum()),
            "fg_landfills_with_3_years": int((site_df["foreground_year_count"] == 3).sum()),
            "fg_landfills_with_4_plus_years": int((site_df["foreground_year_count"] >= 4).sum()),
            "geographically_inconsistent_landfill_ids": int(site_df["geographically_inconsistent_flag"].sum()),
        },
        "temporal_feasibility": {
            "matching_landfill_polygon_tile_keys": int(len(matching_keys)),
            "sampled_overlap_pairs": int(len(temporal_rows)),
            "sampled_pairs_with_positive_iou": int(sum(1 for r in temporal_rows if r["iou"] > 0)),
            "sampled_pairs_exact_grid_aligned": int(sum(1 for r in temporal_rows if r["exact_grid_aligned"])),
        },
        "duplication_and_leakage": {
            "exact_file_sha256_duplicate_rows": int(len(file_hash_dups)),
            "exact_rgb_sha256_duplicate_rows": int(len(rgb_hash_dups)),
            "same_year_overlapping_footprint_pairs": int(same_year_overlap_pairs),
            "same_year_identical_footprint_pairs": int(same_year_identical_fp_pairs),
            "cross_year_overlapping_footprint_pairs": int(cross_year_overlap_pairs),
        },
        "galleries": gallery_paths,
    }
    with (meta_dir / "wastepnoa_audit.json").open("w", encoding="utf-8") as fh:
        json.dump(audit_summary, fh, indent=2)

    return audit_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WastePNOA Phase 1 dataset audit.")
    parser.add_argument("--config", type=Path, default=Path("configs/dataset.yaml"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    summary = run_audit(
        config_path=WORKSPACE_ROOT / args.config,
        workspace_root=WORKSPACE_ROOT,
        workers=args.workers,
        batch_size=args.batch_size,
        resume=not args.no_resume,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
