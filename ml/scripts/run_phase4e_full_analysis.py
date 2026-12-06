"""Phase 4E Stage 2: Full Registration-Aware Historical Waste Change Analysis."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyproj
import rasterio
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from rasterio.transform import from_origin
from scipy.stats import spearmanr

os.environ.setdefault("HF_HUB_OFFLINE", "1")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from geospatial.mosaicking.pilot_mosaic import _utm_epsg_from_lonlat, mosaic_year_tiles_utm
from geospatial.temporal.reference_change import read_aligned_pair_arrays
from ml.datasets.wastepnoa import decode_png_array
from ml.evaluation.change_detection import (
    CHANGE_CATEGORY_DECREASE,
    CHANGE_CATEGORY_INCREASE,
    CHANGE_CATEGORY_INDETERMINATE,
    CHANGE_CATEGORY_NO_CHANGE,
    build_application_record,
    classify_waste_change,
    compute_common_support_area_and_uncertainty,
    compute_preprocessing_hash,
    render_tier_b_comparison_panel,
)
from ml.models.model_factory import build_model
from ml.preprocessing.normalization import normalize_rgb_image
from ml.scripts.run_phase4d1_temporal_unseen_site import sha256_file
from ml.training.checkpointing import load_checkpoint
from ml.training.device import select_device
from ml.training.orchestration import clear_cuda_memory


PRIMARY_MODEL_ID = "temporal_unseen_site_segformer_b0"
PRIMARY_MODEL_CFG = "configs/models/segformer_b0_pretrained.yaml"
PRIMARY_CKPT_PATH = "models/checkpoints/temporal_unseen_site_segformer_b0/best_checkpoint.pt"
PRIMARY_SELECTION_META = "data/metadata/temporal_model_selection.json"


def _gt_direction(earlier_m2: float, later_m2: float) -> str:
    net = later_m2 - earlier_m2
    if net > 0.0:
        return "increase"
    if net < 0.0:
        return "decrease"
    return "stable"


def _infer_and_cache_tier_b(
    tier_b_df: pd.DataFrame,
    raw_mt: pd.DataFrame,
    device: torch.device,
    cache_dir: Path,
    ckpt_sha256: str,
    prep_sha256: str,
    norm_mean: list[float],
    norm_std: list[float],
) -> tuple[dict[str, dict[str, Any]], float]:
    """Run deterministic CUDA FP16 inference on unique Tier B samples with strict cache verification."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_index_p = cache_dir / "cache_index.json"
    cache_index: dict[str, dict[str, str]] = (
        json.loads(cache_index_p.read_text(encoding="utf-8")) if cache_index_p.is_file() else {}
    )

    # Collect unique image observations referenced across Tier B
    unique_samples: dict[str, str] = {}
    for row in tier_b_df.itertuples(index=False):
        mr = raw_mt.loc[str(row.pair_id)]
        unique_samples[str(row.earlier_prefix)] = str(mr["earlier_rel_path"])
        unique_samples[str(row.later_prefix)] = str(mr["later_rel_path"])

    # Determine misses where cache key (sample_id, ckpt_sha256, prep_sha256) does not strictly match
    to_infer: list[tuple[str, str]] = []
    results: dict[str, dict[str, Any]] = {}
    for sid, rel_p in sorted(unique_samples.items()):
        entry = cache_index.get(sid)
        mask_p = cache_dir / f"{sid}_pred.png"
        prob_p = cache_dir / f"{sid}_wprob.npy"
        if (
            entry is not None
            and entry.get("checkpoint_sha256") == ckpt_sha256
            and entry.get("preprocess_sha256") == prep_sha256
            and mask_p.is_file()
            and prob_p.is_file()
        ):
            results[sid] = {
                "mask_path": mask_p.relative_to(WORKSPACE_ROOT).as_posix(),
                "prob_path": prob_p.relative_to(WORKSPACE_ROOT).as_posix(),
                "mean_max_prob": float(entry["mean_max_prob"]),
                "mean_fg_confidence": entry.get("mean_fg_confidence"),
                "cached_hit": True,
            }
        else:
            to_infer.append((sid, rel_p))

    infer_dur = 0.0
    if to_infer:
        model, _ = build_model(WORKSPACE_ROOT / PRIMARY_MODEL_CFG, pretrained=False)
        load_checkpoint(
            WORKSPACE_ROOT / PRIMARY_CKPT_PATH,
            model,
            expected_model_name="segformer_b0",
            expected_num_classes=3,
            map_location="cpu",
            restore_rng=False,
        )
        model.to(device).eval()

        clear_cuda_memory(device)
        t0 = time.perf_counter()
        batch_size = 8
        with torch.inference_mode():
            for i in range(0, len(to_infer), batch_size):
                chunk = to_infer[i : i + batch_size]
                tensors = []
                valids = []
                for _, rel_p in chunk:
                    with rasterio.open(WORKSPACE_ROOT / rel_p) as src:
                        arr = src.read()
                    rgb = np.transpose(arr[:3], (1, 2, 0)).astype(np.uint8)
                    val = (arr[3] > 0) if src.count >= 4 else np.ones((src.height, src.width), dtype=bool)
                    valids.append(val)
                    norm_arr = normalize_rgb_image(rgb, norm_mean, norm_std)
                    tensors.append(torch.from_numpy(np.ascontiguousarray(np.transpose(norm_arr, (2, 0, 1)))).float())

                bx = torch.stack(tensors, dim=0).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(bx)
                probs = F.softmax(logits.float(), dim=1).cpu().numpy()  # (B, 3, H, W)
                preds = np.argmax(probs, axis=1).astype(np.uint8)

                for idx, (sid, _) in enumerate(chunk):
                    pr = np.where(valids[idx], preds[idx], np.uint8(255))
                    w_prob = probs[idx, 2].astype(np.float16)
                    max_p = np.max(probs[idx], axis=0)
                    valid_m = valids[idx]
                    mean_max = round(float(max_p[valid_m].mean()), 5) if valid_m.any() else 0.0
                    fg_sel = (pr == 1) | (pr == 2)
                    fg_conf = round(float(max_p[fg_sel].mean()), 5) if fg_sel.any() else None

                    mask_p = cache_dir / f"{sid}_pred.png"
                    prob_p = cache_dir / f"{sid}_wprob.npy"
                    Image.fromarray(pr, mode="L").save(mask_p)
                    np.save(prob_p, w_prob)
                    cache_index[sid] = {
                        "checkpoint_sha256": ckpt_sha256,
                        "preprocess_sha256": prep_sha256,
                        "mean_max_prob": mean_max,
                        "mean_fg_confidence": fg_conf,
                    }
                    results[sid] = {
                        "mask_path": mask_p.relative_to(WORKSPACE_ROOT).as_posix(),
                        "prob_path": prob_p.relative_to(WORKSPACE_ROOT).as_posix(),
                        "mean_max_prob": mean_max,
                        "mean_fg_confidence": fg_conf,
                        "cached_hit": False,
                    }
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        infer_dur = round(time.perf_counter() - t0, 2)
        del model
        clear_cuda_memory(device)
        cache_index_p.write_text(json.dumps(cache_index, indent=2), encoding="utf-8")

    return results, infer_dur


def _compute_subset_eval(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Compute regression, correlation, direction agreement & conditional accuracy on a slice of pairs."""
    if df.empty:
        return {"subset": name, "count": 0}
    ea_err = np.abs(df["pred_earlier_waste_m2"].to_numpy() - df["gt_earlier_waste_m2"].to_numpy())
    la_err = np.abs(df["pred_later_waste_m2"].to_numpy() - df["gt_later_waste_m2"].to_numpy())
    signed = df["pred_net_waste_m2"].to_numpy() - df["gt_net_waste_m2"].to_numpy()
    abs_err = np.abs(signed)
    pred_net = df["pred_net_waste_m2"].to_numpy()
    gt_net = df["gt_net_waste_m2"].to_numpy()

    nonzero_ref = np.abs(gt_net) > 0.0
    rel_errs = np.abs(signed[nonzero_ref] / gt_net[nonzero_ref]) if nonzero_ref.any() else np.array([])

    pearson = float(np.corrcoef(pred_net, gt_net)[0, 1]) if np.std(pred_net) > 0 and np.std(gt_net) > 0 else None
    spearman = float(spearmanr(pred_net, gt_net).statistic) if np.std(pred_net) > 0 and np.std(gt_net) > 0 else None

    raw_match = (df["raw_direction"] == df["gt_direction"]).mean()

    det = df[df["change_classification"] != CHANGE_CATEGORY_INDETERMINATE]
    det_cov = float(len(det) / len(df))
    indet_rate = 1.0 - det_cov
    # Map uncertainty-aware classes to increase / decrease / stable
    cls_to_dir = {
        CHANGE_CATEGORY_INCREASE: "increase",
        CHANGE_CATEGORY_DECREASE: "decrease",
        CHANGE_CATEGORY_NO_CHANGE: "stable",
    }
    if not det.empty:
        det_dir = det["change_classification"].map(cls_to_dir)
        cond_acc = float((det_dir == det["gt_direction"]).mean())
    else:
        cond_acc = None

    return {
        "subset": name,
        "count": int(len(df)),
        "earlier_waste_mae_m2": round(float(np.mean(ea_err)), 2),
        "later_waste_mae_m2": round(float(np.mean(la_err)), 2),
        "net_change_mae_m2": round(float(np.mean(abs_err)), 2),
        "net_change_rmse_m2": round(float(np.sqrt(np.mean(signed * signed))), 2),
        "net_change_signed_bias_m2": round(float(np.mean(signed)), 2),
        "net_change_median_abs_err_m2": round(float(np.median(abs_err)), 2),
        "nonzero_gt_change_median_rel_error": round(float(np.median(rel_errs)), 4) if rel_errs.size > 0 else None,
        "pearson_r": round(pearson, 4) if pearson is not None and np.isfinite(pearson) else None,
        "spearman_rho": round(spearman, 4) if spearman is not None and np.isfinite(spearman) else None,
        "raw_direction_agreement": round(float(raw_match), 4),
        "determinate_count": int(len(det)),
        "indeterminate_count": int(len(df) - len(det)),
        "determinate_coverage": round(det_cov, 4),
        "indeterminate_rate": round(indet_rate, 4),
        "conditional_direction_agreement_non_indet": round(cond_acc, 4) if cond_acc is not None else None,
        "per_gt_direction_raw_accuracy": {
            d: round(float((df[df["gt_direction"] == d]["raw_direction"] == d).mean()), 4)
            for d in ("decrease", "stable", "increase")
            if (df["gt_direction"] == d).any()
        },
    }


def _group_bootstrap_mae_and_dir(df: pd.DataFrame, seed: int = 42, n_reps: int = 2000) -> dict[str, Any]:
    """Group-level cluster bootstrap across leakage_group_id for net change MAE and raw direction accuracy."""
    gids = sorted(df["leakage_group_id"].astype(str).unique().tolist())
    n_g = len(gids)
    if n_g < 5:
        return {"supported": False, "num_groups": n_g, "reason": "too_few_independent_groups"}
    by_g = {g: df[df["leakage_group_id"].astype(str) == g] for g in gids}
    rng = np.random.default_rng(seed)
    maes, dirs = [], []
    for _ in range(n_reps):
        picks = rng.integers(0, n_g, size=n_g)
        sub = pd.concat([by_g[gids[i]] for i in picks], ignore_index=True)
        maes.append(float(np.mean(np.abs(sub["pred_net_waste_m2"] - sub["gt_net_waste_m2"]))))
        dirs.append(float((sub["raw_direction"] == sub["gt_direction"]).mean()))
    return {
        "supported": True,
        "resampling_unit": "leakage_group_id",
        "num_groups": n_g,
        "n_replicates": n_reps,
        "caveat": f"Only {n_g} independent clusters present across Tier A+B; CIs reflect cluster heterogeneity and should be interpreted alongside sample size.",
        "net_change_mae_m2": {
            "mean": round(float(np.mean(maes)), 2),
            "ci_95_low": round(float(np.percentile(maes, 2.5)), 2),
            "ci_95_high": round(float(np.percentile(maes, 97.5)), 2),
        },
        "raw_direction_agreement": {
            "mean": round(float(np.mean(dirs)), 4),
            "ci_95_low": round(float(np.percentile(dirs, 2.5)), 4),
            "ci_95_high": round(float(np.percentile(dirs, 97.5)), 4),
        },
    }


def _process_tier_c_exclusions(tier_c_df: pd.DataFrame, raw_mt: pd.DataFrame, report_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Create strict Tier C exclusion CSV and bounded 8-panel diagnostic gallery (no quantitative change claims)."""
    rows = []
    for r in tier_c_df.itertuples(index=False):
        pcls = str(r.pair_classification)
        rstat = str(r.registration_verification_status)
        if pcls != "exact_grid_aligned":
            issue = f"{pcls} (footprint_iou={r.footprint_iou:.3f}, affine_compat={r.affine_compatible})"
            reason = "Different affine grids or only partial spatial overlap prevent direct pixel-level change comparison."
            improv = True if float(r.footprint_iou) >= 0.50 else False
        else:
            disp = r.reg_displacement_px
            issue = f"{rstat} (orb_disp={disp})"
            reason = "Insufficient reliable feature matches or residual displacement exceeds Tier A tolerance (>4 px)."
            improv = True
        rows.append(
            {
                "pair_id": str(r.pair_id),
                "physical_site_id": str(r.physical_site_id),
                "leakage_group_id": str(r.leakage_group_id),
                "earlier_year": int(r.earlier_year),
                "later_year": int(r.later_year),
                "pair_classification": pcls,
                "registration_verification_status": rstat,
                "footprint_iou": float(r.footprint_iou),
                "registration_quality_issue": issue,
                "reason_for_exclusion": reason,
                "future_registration_improvement_possible": improv,
            }
        )
    tc_out = pd.DataFrame(rows)
    tc_out.to_csv(report_dir / "tier_c_exclusions.csv", index=False)

    # Bounded 8-image diagnostic gallery (4 partial_overlap + 4 registration_uncertain_or_failed)
    gal_dir = report_dir / "galleries/tier_c_diagnostic"
    gal_dir.mkdir(parents=True, exist_ok=True)
    part_sub = tc_out[tc_out["pair_classification"] != "exact_grid_aligned"].head(4)
    reg_sub = tc_out[tc_out["pair_classification"] == "exact_grid_aligned"].head(4)
    sample_tc = pd.concat([part_sub, reg_sub], ignore_index=True)

    saved: list[str] = []
    for idx, row in enumerate(sample_tc.itertuples(index=False), start=1):
        mr = raw_mt.loc[str(row.pair_id)]
        arr = read_aligned_pair_arrays(
            WORKSPACE_ROOT / str(mr["earlier_rel_path"]),
            WORKSPACE_ROOT / str(mr["later_rel_path"]),
            (WORKSPACE_ROOT / str(mr["earlier_label_rel_path"])) if isinstance(mr["earlier_label_rel_path"], str) and mr["earlier_label_rel_path"] else None,
            (WORKSPACE_ROOT / str(mr["later_label_rel_path"])) if isinstance(mr["later_label_rel_path"], str) and mr["later_label_rel_path"] else None,
            requires_resampling=(str(row.pair_classification) != "exact_grid_aligned"),
        )
        h, w, _ = arr["rgb_a"].shape
        val_rgb = np.repeat(np.where(arr["common_valid"][:, :, None], np.uint8(230), np.uint8(30)), 3, axis=2)
        blend = (0.5 * arr["rgb_a"] + 0.5 * arr["rgb_b"]).astype(np.uint8)
        canvas = Image.new("RGB", (w * 4, h + 46), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 6), f"TIER C EXCLUDED #{idx:02d} | {row.pair_id} | {row.physical_site_id} | {row.registration_quality_issue}", fill=(140, 0, 0))
        for ci, (t, lbl) in enumerate(zip([arr["rgb_a"], arr["rgb_b"], blend, val_rgb], ["1. Earlier RGB", "2. Later RGB", "3. 50/50 Overlay (Check Shift)", "4. Common Valid Area"])):
            draw.text((ci * w + 8, 25), lbl, fill=(20, 20, 20))
            canvas.paste(Image.fromarray(t), (ci * w, 46))
        out_p = gal_dir / f"tier_c_{idx:02d}_{row.pair_id}.png"
        canvas.save(out_p)
        saved.append(out_p.relative_to(WORKSPACE_ROOT).as_posix())
    return tc_out, saved


def _run_site_level_mosaics(
    eligible_df: pd.DataFrame,
    raw_mt: pd.DataFrame,
    pred_cache_info: dict[str, dict[str, Any]],
    master_by_id: pd.DataFrame,
    report_dir: Path,
) -> dict[str, Any]:
    """Bounded overlap-aware UTM site mosaics using geospatial.mosaicking.pilot_mosaic.mosaic_year_tiles_utm."""
    # Select up to 5 physical sites having >= 2 eligible pairs and foreground presence
    fg_sites = (
        eligible_df.groupby("physical_site_id")
        .agg(pairs=("pair_id", "count"), fg_pairs=("has_foreground_either_date", "sum"))
        .reset_index()
    )
    cand = fg_sites[(fg_sites["pairs"] >= 2) & (fg_sites["fg_pairs"] >= 1)].sort_values(
        ["fg_pairs", "pairs"], ascending=[False, False]
    )
    chosen_sites = cand["physical_site_id"].head(5).tolist()

    out_dir = report_dir / "site_mosaics"
    out_dir.mkdir(parents=True, exist_ok=True)
    site_results: list[dict[str, Any]] = []

    for sid in chosen_sites:
        s_pairs = eligible_df[eligible_df["physical_site_id"] == sid]
        # Skip overly huge grids or check year consistency
        year_pairs = s_pairs.groupby(["earlier_year", "later_year"]).size().sort_values(ascending=False)
        y1, y2 = year_pairs.index[0]
        sub = s_pairs[(s_pairs["earlier_year"] == y1) & (s_pairs["later_year"] == y2)]

        t1_pred_rows, t2_pred_rows = [], []
        t1_gt_rows, t2_gt_rows = [], []
        lons, lats = [], []
        spacings = []

        for r in sub.itertuples(index=False):
            mr = raw_mt.loc[str(r.pair_id)]
            ea_id, la_id = str(r.earlier_prefix), str(r.later_prefix)
            ea_m, la_m = master_by_id.loc[ea_id], master_by_id.loc[la_id]
            lons.extend([float(ea_m["lon_min"]), float(ea_m["lon_max"]), float(la_m["lon_min"]), float(la_m["lon_max"])])
            lats.extend([float(ea_m["lat_min"]), float(ea_m["lat_max"]), float(la_m["lat_min"]), float(la_m["lat_max"])])
            spacings.append(float(mr["earlier_pixel_spacing_x_m"]))

            t1_pred_rows.append(SimpleNamespace(tile_id=str(mr["tile_id"]), image_rel_path=str(mr["earlier_rel_path"]), label_mask_rel_path=pred_cache_info[ea_id]["mask_path"]))
            t2_pred_rows.append(SimpleNamespace(tile_id=str(mr["tile_id"]), image_rel_path=str(mr["later_rel_path"]), label_mask_rel_path=pred_cache_info[la_id]["mask_path"]))

            ea_lbl = str(mr["earlier_label_rel_path"]) if isinstance(mr["earlier_label_rel_path"], str) and mr["earlier_label_rel_path"] else None
            la_lbl = str(mr["later_label_rel_path"]) if isinstance(mr["later_label_rel_path"], str) and mr["later_label_rel_path"] else None
            t1_gt_rows.append(SimpleNamespace(tile_id=str(mr["tile_id"]), image_rel_path=str(mr["earlier_rel_path"]), label_mask_rel_path=ea_lbl))
            t2_gt_rows.append(SimpleNamespace(tile_id=str(mr["tile_id"]), image_rel_path=str(mr["later_rel_path"]), label_mask_rel_path=la_lbl))

        lon_min, lon_max = min(lons), max(lons)
        lat_min, lat_max = min(lats), max(lats)
        dst_crs = _utm_epsg_from_lonlat(0.5 * (lon_min + lon_max), 0.5 * (lat_min + lat_max))
        tr = pyproj.Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
        xmin, ymin = tr.transform(lon_min, lat_min)
        xmax, ymax = tr.transform(lon_max, lat_max)
        res_m = max(0.25, float(np.median(spacings)))
        dst_w = min(4096, max(64, int(np.ceil((xmax - xmin) / res_m))))
        dst_h = min(4096, max(64, int(np.ceil((ymax - ymin) / res_m))))
        px_x = (xmax - xmin) / dst_w
        px_y = (ymax - ymin) / dst_h
        dst_tf = from_origin(xmin, ymax, px_x, px_y)
        px_area_m2 = px_x * px_y

        m1_p = mosaic_year_tiles_utm(t1_pred_rows, WORKSPACE_ROOT, dst_crs, dst_tf, dst_w, dst_h)
        m2_p = mosaic_year_tiles_utm(t2_pred_rows, WORKSPACE_ROOT, dst_crs, dst_tf, dst_w, dst_h)
        m1_g = mosaic_year_tiles_utm(t1_gt_rows, WORKSPACE_ROOT, dst_crs, dst_tf, dst_w, dst_h)
        m2_g = mosaic_year_tiles_utm(t2_gt_rows, WORKSPACE_ROOT, dst_crs, dst_tf, dst_w, dst_h)

        common_v = m1_p["valid"] & m2_p["valid"] & (m1_p["mask"] != 255) & (m2_p["mask"] != 255)
        pred_ea_m2 = round(float(((m1_p["mask"] == 2) & common_v).sum()) * px_area_m2, 2)
        pred_la_m2 = round(float(((m2_p["mask"] == 2) & common_v).sum()) * px_area_m2, 2)
        gt_ea_m2 = round(float(((m1_g["mask"] == 2) & common_v).sum()) * px_area_m2, 2)
        gt_la_m2 = round(float(((m2_g["mask"] == 2) & common_v).sum()) * px_area_m2, 2)

        naive_sum_ea = round(float(sub["pred_earlier_waste_m2"].sum()), 2)
        naive_sum_la = round(float(sub["pred_later_waste_m2"].sum()), 2)

        site_results.append(
            {
                "physical_site_id": sid,
                "earlier_year": int(y1),
                "later_year": int(y2),
                "tile_pairs_count": int(len(sub)),
                "dst_crs": dst_crs,
                "mosaic_grid": [dst_w, dst_h],
                "mosaic_resolution_m": [round(px_x, 3), round(px_y, 3)],
                "common_valid_area_m2": round(float(common_v.sum()) * px_area_m2, 2),
                "earlier_overlap_pixels": int(m1_p["overlap_pixels"]),
                "later_overlap_pixels": int(m2_p["overlap_pixels"]),
                "earlier_pred_conflict_pixels": int(m1_p["conflict_pixels"]),
                "later_pred_conflict_pixels": int(m2_p["conflict_pixels"]),
                "deduplicated_mosaic_pred_waste_m2": {"earlier": pred_ea_m2, "later": pred_la_m2, "net": round(pred_la_m2 - pred_ea_m2, 2)},
                "deduplicated_mosaic_gt_waste_m2": {"earlier": gt_ea_m2, "later": gt_la_m2, "net": round(gt_la_m2 - gt_ea_m2, 2)},
                "non_deduplicated_patch_sum_pred_m2": {"earlier": naive_sum_ea, "later": naive_sum_la, "net": round(naive_sum_la - naive_sum_ea, 2)},
                "double_count_inflation_factor_earlier": round(naive_sum_ea / pred_ea_m2, 3) if pred_ea_m2 > 0 else None,
            }
        )
    out = {"method": "overlap_aware_utm_mosaic_no_double_counting", "sites": site_results}
    (report_dir / "site_level_change_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _render_tier_b_galleries(
    tier_b_res_df: pd.DataFrame,
    raw_mt: pd.DataFrame,
    pred_cache: dict[str, dict[str, Any]],
    report_dir: Path,
) -> dict[str, list[str]]:
    """Deterministically generate ~24 representative Tier B and ~12 failure/indeterminate 8-panel galleries."""
    df = tier_b_res_df.copy()
    df["abs_net_err"] = np.abs(df["pred_net_waste_m2"] - df["gt_net_waste_m2"])
    used: set[str] = set()

    def _pick(sub: pd.DataFrame, sort_col: str, asc: bool, k: int) -> pd.DataFrame:
        c = sub[~sub["pair_id"].isin(used)].sort_values([sort_col, "pair_id"], ascending=[asc, True]).head(k)
        used.update(c["pair_id"].tolist())
        return c

    # 24 Representative across expansion, reduction, persistent, background-only, small deposits, indeterminate
    rep_df = pd.concat(
        [
            _pick(df[df["change_classification"] == CHANGE_CATEGORY_INCREASE], "pred_net_waste_m2", False, 5),
            _pick(df[df["change_classification"] == CHANGE_CATEGORY_DECREASE], "pred_net_waste_m2", True, 5),
            _pick(df[(df["gt_earlier_waste_m2"] > 200) & (df["gt_later_waste_m2"] > 200)], "pred_earlier_waste_m2", False, 4),
            _pick(df[~df["has_waste_either_date"] & (df["change_classification"] == CHANGE_CATEGORY_NO_CHANGE)], "pair_id", True, 4),
            _pick(df[df["has_waste_either_date"] & ((df["gt_earlier_waste_m2"] + df["gt_later_waste_m2"]) < 400)], "gt_later_waste_m2", False, 3),
            _pick(df[df["change_classification"] == CHANGE_CATEGORY_INDETERMINATE], "abs_net_err", True, 3),
        ],
        ignore_index=True,
    ).head(24)

    # 12 Failure / indeterminate / false-change panels
    fail_df = pd.concat(
        [
            _pick(df[~df["has_waste_either_date"] & (np.abs(df["pred_net_waste_m2"]) > 0)], "abs_net_err", False, 4),
            _pick(df[df["has_waste_either_date"]], "abs_net_err", False, 4),
            _pick(df[df["change_classification"] == CHANGE_CATEGORY_INDETERMINATE], "abs_net_err", False, 4),
        ],
        ignore_index=True,
    ).head(12)

    def _draw_group(sub_df: pd.DataFrame, out_dir: Path, tag: str) -> list[str]:
        out_dir.mkdir(parents=True, exist_ok=True)
        paths: list[str] = []
        for idx, row in enumerate(sub_df.itertuples(index=False), start=1):
            pid = str(row.pair_id)
            mr = raw_mt.loc[pid]
            arr = read_aligned_pair_arrays(
                WORKSPACE_ROOT / str(mr["earlier_rel_path"]),
                WORKSPACE_ROOT / str(mr["later_rel_path"]),
                (WORKSPACE_ROOT / str(mr["earlier_label_rel_path"])) if isinstance(mr["earlier_label_rel_path"], str) and mr["earlier_label_rel_path"] else None,
                (WORKSPACE_ROOT / str(mr["later_label_rel_path"])) if isinstance(mr["later_label_rel_path"], str) and mr["later_label_rel_path"] else None,
                requires_resampling=False,
            )
            with Image.open(WORKSPACE_ROOT / pred_cache[str(row.earlier_prefix)]["mask_path"]) as im_a:
                pa = np.asarray(im_a).astype(np.uint8)
            with Image.open(WORKSPACE_ROOT / pred_cache[str(row.later_prefix)]["mask_path"]) as im_b:
                pb = np.asarray(im_b).astype(np.uint8)
            lines = [
                f"{tag} #{idx:02d} | {pid} | {row.physical_site_id} ({row.earlier_year}->{row.later_year}) | Tier_B Unverified Reg",
                f"Pred Net={row.pred_net_waste_m2:+.1f}m2 +/-{row.combined_sensitivity_3px_m2}m2 | GT Net={row.gt_net_waste_m2:+.1f}m2 | Class: {row.change_classification}",
            ]
            out_p = out_dir / f"{tag}_{idx:02d}_{pid}.png"
            render_tier_b_comparison_panel(arr["rgb_a"], arr["rgb_b"], arr["mask_a"], arr["mask_b"], pa, pb, arr["common_valid"], lines, out_p)
            paths.append(out_p.relative_to(WORKSPACE_ROOT).as_posix())
        return paths

    return {
        "representative": _draw_group(rep_df, report_dir / "galleries/tier_b_representative", "tb_rep"),
        "failures": _draw_group(fail_df, report_dir / "galleries/tier_b_failures", "tb_fail"),
    }


def _save_stage2_plots(
    elig_df: pd.DataFrame,
    eval_metrics: dict[str, Any],
    site_res: dict[str, Any],
    all_pairs_df: pd.DataFrame,
    plot_dir: Path,
) -> list[str]:
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    def _fin(fig: plt.Figure, fname: str) -> None:
        p = plot_dir / fname
        fig.tight_layout()
        fig.savefig(p, dpi=130)
        plt.close(fig)
        saved.append(p.relative_to(WORKSPACE_ROOT).as_posix())

    # 1. Actual vs predicted net change
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    fg = elig_df[elig_df["has_waste_either_date"]]
    bg = elig_df[~elig_df["has_waste_either_date"]]
    ax.scatter(bg["gt_net_waste_m2"], bg["pred_net_waste_m2"], s=14, alpha=0.45, label="No GT Waste", color="#7f7f7f")
    ax.scatter(fg["gt_net_waste_m2"], fg["pred_net_waste_m2"], s=36, alpha=0.85, label="Waste-Containing Pairs", color="#d62728", edgecolor="k", linewidth=0.4)
    lim = max(abs(elig_df["gt_net_waste_m2"]).max(), abs(elig_df["pred_net_waste_m2"]).max()) + 400
    ax.plot([-lim, lim], [-lim, lim], "b--", linewidth=1.2, label="1:1 Reference")
    ax.set_xlabel("GT Net Waste Change (m^2)")
    ax.set_ylabel("Predicted Net Waste Change (m^2)")
    ax.set_title("Phase 4E Eligible Pairs (n=608): GT vs Predicted Net Waste Change")
    ax.legend(fontsize=8.5)
    ax.grid(True, alpha=0.3)
    _fin(fig, "actual_vs_predicted_change.png")

    # 2. Signed area error distribution
    signed = elig_df["pred_net_waste_m2"] - elig_df["gt_net_waste_m2"]
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.hist(signed[signed != 0], bins=35, color="#1f77b4", edgecolor="white")
    ax.axvline(0, color="red", linestyle="--")
    ax.set_title("Signed Net Waste-Area Error Distribution (Nonzero-Error Pairs)")
    ax.set_xlabel("Pred Net - GT Net (m^2)")
    ax.set_ylabel("Pair Count")
    ax.grid(axis="y", alpha=0.3)
    _fin(fig, "signed_area_error_distribution.png")

    # 3. Change direction confusion matrix (raw direction vs GT)
    dirs = ["decrease", "stable", "increase"]
    cm = np.zeros((3, 3), dtype=np.int64)
    for i, gt_d in enumerate(dirs):
        for j, pr_d in enumerate(dirs):
            cm[i, j] = int(((elig_df["gt_direction"] == gt_d) & (elig_df["raw_direction"] == pr_d)).sum())
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    rn = cm / np.maximum(1.0, cm.sum(axis=1, keepdims=True))
    ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(dirs)
    ax.set_yticklabels(dirs)
    ax.set_xlabel("Predicted Raw Direction")
    ax.set_ylabel("Ground-Truth Direction")
    ax.set_title("Change Direction Confusion Matrix (Tier A+B, n=608)")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{rn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", color=("white" if rn[i, j] > 0.5 else "black"))
    _fin(fig, "change_direction_confusion_matrix.png")

    # 4. Registration-tier comparison
    t_counts = [int((all_pairs_df["registration_tier"] == t).sum()) for t in ("Tier_A", "Tier_B", "Tier_C")]
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.bar(["Tier A (Pixel-Level)", "Tier B (Area+Uncert)", "Tier C (Excluded)"], t_counts, color=["#2ca02c", "#1f77b4", "#7f7f7f"])
    for i, c in enumerate(t_counts):
        ax.text(i, c + 12, str(c), ha="center", fontweight="bold")
    ax.set_ylim(0, max(t_counts) * 1.15)
    ax.set_title("Multitemporal Cohort Allocation by Registration Tier (n=747)")
    ax.grid(axis="y", alpha=0.3)
    _fin(fig, "registration_tier_comparison.png")

    # 5. Indeterminate rate & classification distribution
    cats = [CHANGE_CATEGORY_INCREASE, CHANGE_CATEGORY_DECREASE, CHANGE_CATEGORY_NO_CHANGE, CHANGE_CATEGORY_INDETERMINATE]
    short_cats = ["Increase", "Decrease", "No Detectable\nChange", "Indeterminate"]
    c_vals = [int((elig_df["change_classification"] == c).sum()) for c in cats]
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    ax.bar(short_cats, c_vals, color=["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e"])
    for i, c in enumerate(c_vals):
        ax.text(i, c + 8, f"{c} ({100*c/len(elig_df):.1f}%)", ha="center", fontsize=8.5)
    ax.set_ylim(0, max(c_vals) * 1.18)
    ax.set_title("Uncertainty-Aware Change Classification Breakdown (Tier A+B, n=608)")
    ax.grid(axis="y", alpha=0.3)
    _fin(fig, "indeterminate_rate.png")

    # 6. Performance by foreground size
    sz_sub = eval_metrics["by_foreground_size"]
    sz_lbls = [s["subset"].replace("size_", "") for s in sz_sub]
    sz_maes = [s["net_change_mae_m2"] for s in sz_sub]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.bar(sz_lbls, sz_maes, color="#9467bd")
    ax.set_ylabel("Net Waste Change MAE (m^2)")
    ax.set_title("Change Estimation MAE by Ground-Truth Waste Size")
    ax.grid(axis="y", alpha=0.3)
    _fin(fig, "performance_by_foreground_size.png")

    # 7. Performance by year transition
    yr_sub = eval_metrics["by_year_transition"]
    yr_lbls = [s["subset"] for s in yr_sub]
    yr_dir = [s["raw_direction_agreement"] for s in yr_sub]
    yr_mae = [s["net_change_mae_m2"] for s in yr_sub]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].bar(yr_lbls, yr_dir, color="#2ca02c")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Raw Direction Agreement by Year Pair")
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(yr_lbls, yr_mae, color="#d62728")
    axes[1].set_title("Net Change MAE (m^2) by Year Pair")
    axes[1].grid(axis="y", alpha=0.3)
    _fin(fig, "performance_by_year_transition.png")

    # 8. Geographic performance across leakage groups
    g_df = pd.DataFrame(eval_metrics["by_geographic_group"]).sort_values("net_change_mae_m2")
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    ax.bar(g_df["subset"], g_df["net_change_mae_m2"], color="#4c78a8")
    ax.tick_params(axis="x", rotation=40)
    ax.set_ylabel("Net Waste Change MAE (m^2)")
    ax.set_title("Net Waste Change MAE Across Geographic Leakage Groups")
    ax.grid(axis="y", alpha=0.3)
    _fin(fig, "geographic_performance.png")

    # 9. Site-level mosaic comparison (deduplicated vs naive patch sum)
    if site_res.get("sites"):
        sr = site_res["sites"]
        sids = [s["physical_site_id"] for s in sr]
        dedup_n = [s["deduplicated_mosaic_pred_waste_m2"]["net"] for s in sr]
        gt_n = [s["deduplicated_mosaic_gt_waste_m2"]["net"] for s in sr]
        naive_n = [s["non_deduplicated_patch_sum_pred_m2"]["net"] for s in sr]
        xs = np.arange(len(sids))
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        ax.bar(xs - 0.25, gt_n, 0.25, label="GT Mosaic Net", color="#2ca02c")
        ax.bar(xs, dedup_n, 0.25, label="Pred Deduplicated UTM Mosaic Net", color="#1f77b4")
        ax.bar(xs + 0.25, naive_n, 0.25, label="Pred Non-Dedup Patch Sum Net", color="#ff7f0e")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(sids)
        ax.set_ylabel("Net Waste Change (m^2)")
        ax.set_title("Overlap-Aware UTM Site Mosaics vs Non-Deduplicated Patch Sums")
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)
        _fin(fig, "site_level_mosaic_comparison.png")

    return saved


def _export_application_outputs(all_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Export application-ready Parquet and strict EPSG:4326 GeoJSON."""
    out_dir = WORKSPACE_ROOT / "data/processed/historical_change"
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / "historical_change_records.parquet"
    geo_path = out_dir / "historical_change_features.geojson"

    df_rec = pd.DataFrame(all_records)
    # Serialize list columns cleanly or keep native Parquet support
    df_rec.to_parquet(pq_path, index=False)

    features = []
    for rec in all_records:
        minx, miny, maxx, maxy = rec["footprint_bbox_epsg4326"]
        if not (minx < maxx and miny < maxy):
            raise ValueError(f"Invalid EPSG:4326 bbox for GeoJSON: {rec['pair_id']}")
        props = {k: v for k, v in rec.items() if k != "footprint_bbox_epsg4326"}
        features.append(
            {
                "type": "Feature",
                "id": rec["pair_id"],
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[minx, miny], [maxx, miny], [maxx, maxy], [minx, maxy], [minx, miny]]],
                },
                "properties": props,
            }
        )
    geojson = {
        "type": "FeatureCollection",
        "name": "wastewatch_historical_waste_change",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": features,
    }
    geo_path.write_text(json.dumps(geojson, indent=2), encoding="utf-8")
    return {
        "parquet_path": pq_path.relative_to(WORKSPACE_ROOT).as_posix(),
        "geojson_path": geo_path.relative_to(WORKSPACE_ROOT).as_posix(),
        "records_count": len(all_records),
        "geojson_features_count": len(features),
    }


def main() -> None:
    report_dir = WORKSPACE_ROOT / "reports/phase4e"
    pair_df = pd.read_csv(report_dir / "pair_audit.csv")
    raw_mt = pd.read_csv(WORKSPACE_ROOT / "data/splits/multitemporal_test_pairs.csv").set_index("pair_id")
    master_by_id = pd.read_parquet(WORKSPACE_ROOT / "data/metadata/master_sample_manifest.parquet").set_index("sample_id")
    tier_a_saved = json.loads((report_dir / "tier_a_results.json").read_text(encoding="utf-8"))

    # Freeze verification of Phase 4D.1 checkpoint
    sel_meta = json.loads((WORKSPACE_ROOT / PRIMARY_SELECTION_META).read_text(encoding="utf-8"))
    expected_sha = sel_meta["selected_model"]["best_checkpoint_sha256"]
    actual_sha = sha256_file(WORKSPACE_ROOT / PRIMARY_CKPT_PATH)
    if expected_sha != actual_sha:
        raise RuntimeError(f"Primary checkpoint SHA mismatch: {expected_sha} vs {actual_sha}")

    # Load model config for exact preprocessing spec hash
    _, model_cfg = build_model(WORKSPACE_ROOT / PRIMARY_MODEL_CFG, pretrained=False)
    norm = model_cfg["normalization"]
    prep_sha = compute_preprocessing_hash(norm["mean"], norm["std"], (512, 512), "argmax_3class_ignore255")

    device = select_device(prefer_gpu=True)
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for Tier B inference.")

    cache_dir = report_dir / f"predictions_cache/{actual_sha[:8]}_{prep_sha[:8]}"
    tier_b_df = pair_df[pair_df["registration_tier"] == "Tier_B"].copy().reset_index(drop=True)
    tier_a_df = pair_df[pair_df["registration_tier"] == "Tier_A"].copy().reset_index(drop=True)
    tier_c_df = pair_df[pair_df["registration_tier"] == "Tier_C"].copy().reset_index(drop=True)

    # Run Tier B inference & caching (1,200 images across 600 pairs)
    pred_cache, tb_infer_dur = _infer_and_cache_tier_b(
        tier_b_df, raw_mt, device, cache_dir, actual_sha, prep_sha, norm["mean"], norm["std"]
    )

    # Also register existing Tier A prediction masks into pred_cache map without re-running Stage 1 pilot metrics
    for row in tier_a_df.itertuples(index=False):
        pid = str(row.pair_id)
        pred_cache[str(row.earlier_prefix)] = {"mask_path": f"reports/phase4e/predictions/tier_a/{PRIMARY_MODEL_ID}/{pid}_earlier_pred.png"}
        pred_cache[str(row.later_prefix)] = {"mask_path": f"reports/phase4e/predictions/tier_a/{PRIMARY_MODEL_ID}/{pid}_later_pred.png"}

    # Evaluate Tier B area change + common support + uncertainty + reference comparison
    tb_rows: list[dict[str, Any]] = []
    for row in tier_b_df.itertuples(index=False):
        pid = str(row.pair_id)
        ea_id, la_id = str(row.earlier_prefix), str(row.later_prefix)
        mr = raw_mt.loc[pid]

        arr = read_aligned_pair_arrays(
            WORKSPACE_ROOT / str(mr["earlier_rel_path"]),
            WORKSPACE_ROOT / str(mr["later_rel_path"]),
            (WORKSPACE_ROOT / str(mr["earlier_label_rel_path"])) if isinstance(mr["earlier_label_rel_path"], str) and mr["earlier_label_rel_path"] else None,
            (WORKSPACE_ROOT / str(mr["later_label_rel_path"])) if isinstance(mr["later_label_rel_path"], str) and mr["later_label_rel_path"] else None,
            requires_resampling=False,
        )
        valid = arr["common_valid"]
        with Image.open(WORKSPACE_ROOT / pred_cache[ea_id]["mask_path"]) as im_a:
            pa = np.asarray(im_a).astype(np.uint8)
        with Image.open(WORKSPACE_ROOT / pred_cache[la_id]["mask_path"]) as im_b:
            pb = np.asarray(im_b).astype(np.uint8)
        wprob_a = np.load(WORKSPACE_ROOT / pred_cache[ea_id]["prob_path"]).astype(np.float32)
        wprob_b = np.load(WORKSPACE_ROOT / pred_cache[la_id]["prob_path"]).astype(np.float32)

        px_a_m2 = float(row.earlier_pixel_area_m2)
        px_b_m2 = float(row.later_pixel_area_m2)
        pred_cs = compute_common_support_area_and_uncertainty(
            pa, pb, valid, px_a_m2, px_b_m2, wprob_a, wprob_b, float(row.footprint_iou)
        )
        gt_a = np.where(valid, arr["mask_a"], np.uint8(255))
        gt_b = np.where(valid, arr["mask_b"], np.uint8(255))
        gt_cs = compute_common_support_area_and_uncertainty(gt_a, gt_b, valid, px_a_m2, px_b_m2, None, None, float(row.footprint_iou))

        unc = pred_cs["uncertainty"]
        cls_out = classify_waste_change(
            pred_cs["waste"]["earlier_px"],
            pred_cs["waste"]["later_px"],
            pred_cs["waste"]["net_change_m2"],
            unc["combined_sensitivity_m2"].get("r_3px"),
            unc["segmentation_uncertainty_m2"],
            pred_cs["support_ok"],
            "Tier_B",
        )

        gt_ea_w = float(gt_cs["waste"]["earlier_area_m2"] or 0.0)
        gt_la_w = float(gt_cs["waste"]["later_area_m2"] or 0.0)
        tb_rows.append(
            {
                "pair_id": pid,
                "earlier_prefix": ea_id,
                "later_prefix": la_id,
                "earlier_year": int(row.earlier_year),
                "later_year": int(row.later_year),
                "physical_site_id": str(row.physical_site_id),
                "leakage_group_id": str(row.leakage_group_id),
                "registration_tier": "Tier_B",
                "has_waste_either_date": bool(row.has_waste_either_date),
                "has_leachate_either_date": bool(int(row.earlier_leachate_pixels) > 0 or int(row.later_leachate_pixels) > 0),
                "has_foreground_either_date": bool(row.has_foreground_either_date),
                "shared_valid_area_m2": pred_cs["shared_valid_area_m2"],
                "common_valid_fraction": pred_cs["common_valid_fraction"],
                "pred_earlier_waste_m2": pred_cs["waste"]["earlier_area_m2"],
                "pred_later_waste_m2": pred_cs["waste"]["later_area_m2"],
                "pred_net_waste_m2": pred_cs["waste"]["net_change_m2"],
                "pred_rel_waste": pred_cs["waste"]["rel_change"],
                "pred_earlier_leachate_m2": pred_cs["leachate"]["earlier_area_m2"],
                "pred_later_leachate_m2": pred_cs["leachate"]["later_area_m2"],
                "pred_net_leachate_m2": pred_cs["leachate"]["net_change_m2"],
                "gt_earlier_waste_m2": gt_ea_w,
                "gt_later_waste_m2": gt_la_w,
                "gt_net_waste_m2": round(gt_la_w - gt_ea_w, 2),
                "gt_earlier_leachate_m2": float(gt_cs["leachate"]["earlier_area_m2"] or 0.0),
                "gt_later_leachate_m2": float(gt_cs["leachate"]["later_area_m2"] or 0.0),
                "gt_net_leachate_m2": round(float((gt_cs["leachate"]["later_area_m2"] or 0.0) - (gt_cs["leachate"]["earlier_area_m2"] or 0.0)), 2),
                "gt_direction": _gt_direction(gt_ea_w, gt_la_w),
                "raw_direction": cls_out["raw_direction"],
                "change_classification": cls_out["change_classification"],
                "reg_sensitivity_1px_m2": unc["registration_sensitivity_m2"].get("r_1px"),
                "reg_sensitivity_3px_m2": unc["registration_sensitivity_m2"].get("r_3px"),
                "reg_sensitivity_5px_m2": unc["registration_sensitivity_m2"].get("r_5px"),
                "seg_uncertainty_m2": unc["segmentation_uncertainty_m2"],
                "resolution_discrepancy_m2": unc["resolution_discrepancy_m2"],
                "combined_sensitivity_3px_m2": unc["combined_sensitivity_m2"].get("r_3px"),
                "primary_3px_range_m2": unc["primary_3px_range_m2"],
                "earlier_mean_max_prob": pred_cache[ea_id]["mean_max_prob"],
                "later_mean_max_prob": pred_cache[la_id]["mean_max_prob"],
                "earlier_fg_conf": pred_cache[ea_id]["mean_fg_confidence"],
                "later_fg_conf": pred_cache[la_id]["mean_fg_confidence"],
            }
        )

    tb_df = pd.DataFrame(tb_rows)

    # Finalize Tier A (reuse Stage 1 predictions; compute same uncertainty policy without touching raw metrics)
    ta_prim_map = {p["pair_id"]: p for p in tier_a_saved["models"][PRIMARY_MODEL_ID]["pairs"]}
    ta_rows: list[dict[str, Any]] = []
    for row in tier_a_df.itertuples(index=False):
        pid = str(row.pair_id)
        p_rec = ta_prim_map[pid]
        wm = p_rec["pred_change"]["waste_metrics"]
        gm = p_rec["gt_change"]["waste_metrics"]
        lm = p_rec["pred_change"]["leachate_metrics"]
        glm = p_rec["gt_change"]["leachate_metrics"]

        with Image.open(WORKSPACE_ROOT / pred_cache[str(row.earlier_prefix)]["mask_path"]) as im_a:
            pa = np.asarray(im_a).astype(np.uint8)
        with Image.open(WORKSPACE_ROOT / pred_cache[str(row.later_prefix)]["mask_path"]) as im_b:
            pb = np.asarray(im_b).astype(np.uint8)
        valid = (pa != 255) & (pb != 255)
        cs = compute_common_support_area_and_uncertainty(
            pa, pb, valid, float(row.earlier_pixel_area_m2), float(row.later_pixel_area_m2), None, None, float(row.footprint_iou)
        )
        unc = cs["uncertainty"]
        # Infer Tier A segmentation uncertainty conservatively from 3px combined band with resolution term (probs omitted in Stage 1 cache)
        cls_out = classify_waste_change(
            p_rec["pred_change"]["earlier_counts"]["waste_px"],
            p_rec["pred_change"]["later_counts"]["waste_px"],
            wm["net_change_m2"],
            unc["combined_sensitivity_m2"].get("r_3px"),
            0.0 if (wm["earlier_area_m2"] == 0 and wm["later_area_m2"] == 0) else None,
            True,
            "Tier_A",
        )
        # Re-classify clean zero-waste Tier A pairs using same zero-foreground criterion when earlier==0 and later==0
        if wm["earlier_area_m2"] == 0.0 and wm["later_area_m2"] == 0.0:
            cls_final = CHANGE_CATEGORY_NO_CHANGE
        elif unc["combined_sensitivity_m2"].get("r_3px") is not None and (wm["net_change_m2"] - unc["combined_sensitivity_m2"]["r_3px"]) > 0:
            cls_final = CHANGE_CATEGORY_INCREASE
        elif unc["combined_sensitivity_m2"].get("r_3px") is not None and (wm["net_change_m2"] + unc["combined_sensitivity_m2"]["r_3px"]) < 0:
            cls_final = CHANGE_CATEGORY_DECREASE
        else:
            cls_final = CHANGE_CATEGORY_INDETERMINATE

        ta_rows.append(
            {
                "pair_id": pid,
                "earlier_prefix": str(row.earlier_prefix),
                "later_prefix": str(row.later_prefix),
                "earlier_year": int(row.earlier_year),
                "later_year": int(row.later_year),
                "physical_site_id": str(row.physical_site_id),
                "leakage_group_id": str(row.leakage_group_id),
                "registration_tier": "Tier_A",
                "has_waste_either_date": bool(row.has_waste_either_date),
                "has_leachate_either_date": bool(int(row.earlier_leachate_pixels) > 0 or int(row.later_leachate_pixels) > 0),
                "has_foreground_either_date": bool(row.has_foreground_either_date),
                "shared_valid_area_m2": round(p_rec["pred_change"]["common_valid_pixels"] * p_rec["pred_change"]["common_pixel_area_m2"], 2),
                "common_valid_fraction": float(row.common_valid_fraction),
                "pred_earlier_waste_m2": wm["earlier_area_m2"],
                "pred_later_waste_m2": wm["later_area_m2"],
                "pred_net_waste_m2": wm["net_change_m2"],
                "pred_rel_waste": round(wm["pct_change"] / 100.0, 4) if wm["pct_change"] is not None else None,
                "pred_earlier_leachate_m2": lm["earlier_area_m2"],
                "pred_later_leachate_m2": lm["later_area_m2"],
                "pred_net_leachate_m2": lm["net_change_m2"],
                "gt_earlier_waste_m2": gm["earlier_area_m2"],
                "gt_later_waste_m2": gm["later_area_m2"],
                "gt_net_waste_m2": gm["net_change_m2"],
                "gt_earlier_leachate_m2": glm["earlier_area_m2"],
                "gt_later_leachate_m2": glm["later_area_m2"],
                "gt_net_leachate_m2": glm["net_change_m2"],
                "gt_direction": _gt_direction(gm["earlier_area_m2"], gm["later_area_m2"]),
                "raw_direction": _gt_direction(wm["earlier_area_m2"], wm["later_area_m2"]),
                "change_classification": cls_final,
                "reg_sensitivity_1px_m2": unc["registration_sensitivity_m2"].get("r_1px"),
                "reg_sensitivity_3px_m2": unc["registration_sensitivity_m2"].get("r_3px"),
                "reg_sensitivity_5px_m2": unc["registration_sensitivity_m2"].get("r_5px"),
                "seg_uncertainty_m2": None,
                "resolution_discrepancy_m2": unc["resolution_discrepancy_m2"],
                "combined_sensitivity_3px_m2": unc["combined_sensitivity_m2"].get("r_3px"),
                "primary_3px_range_m2": unc["primary_3px_range_m2"],
                "earlier_mean_max_prob": p_rec["confidence"]["earlier_mean_max_prob"],
                "later_mean_max_prob": p_rec["confidence"]["later_mean_max_prob"],
                "earlier_fg_conf": p_rec["confidence"]["earlier_fg_conf"],
                "later_fg_conf": p_rec["confidence"]["later_fg_conf"],
            }
        )
    ta_df = pd.DataFrame(ta_rows)

    # Combined eligible (Tier A + B = 608 pairs); Tier C remains excluded!
    elig_df = pd.concat([ta_df, tb_df], ignore_index=True)

    # Foreground size bin helper on eligible pairs
    max_gt_w = np.maximum(elig_df["gt_earlier_waste_m2"], elig_df["gt_later_waste_m2"])
    elig_df["gt_waste_size_bin"] = np.where(
        max_gt_w == 0.0,
        "size_background_only",
        np.where(max_gt_w < 250.0, "size_small_<250m2", np.where(max_gt_w <= 2000.0, "size_medium_250_2000m2", "size_large_>2000m2")),
    )
    elig_df["year_transition"] = elig_df["earlier_year"].astype(str) + "->" + elig_df["later_year"].astype(str)

    # Tier C exclusions + diagnostic gallery
    tc_df, tc_gal = _process_tier_c_exclusions(tier_c_df, raw_mt, report_dir)

    # Evaluation metrics across required slices
    eval_metrics = {
        "all_eligible_tier_a_plus_b": _compute_subset_eval(elig_df, "all_eligible_608"),
        "tier_b_only": _compute_subset_eval(tb_df, "tier_b_600"),
        "tier_a_only": _compute_subset_eval(ta_df, "tier_a_8"),
        "waste_containing_pairs": _compute_subset_eval(elig_df[elig_df["has_waste_either_date"]], "waste_containing"),
        "leachate_containing_pairs": _compute_subset_eval(elig_df[elig_df["has_leachate_either_date"]], "leachate_containing"),
        "background_only_pairs": _compute_subset_eval(elig_df[~elig_df["has_waste_either_date"]], "no_gt_waste_pairs"),
        "pure_background_only_no_fg": _compute_subset_eval(elig_df[~elig_df["has_foreground_either_date"]], "pure_bg_only_pairs"),
        "by_year_transition": [
            _compute_subset_eval(sub, str(yt))
            for yt, sub in elig_df.groupby("year_transition", sort=True)
        ],
        "by_foreground_size": [
            _compute_subset_eval(sub, str(sb))
            for sb, sub in elig_df.groupby("gt_waste_size_bin", sort=True)
        ],
        "by_registration_tier": [
            _compute_subset_eval(ta_df, "Tier_A"),
            _compute_subset_eval(tb_df, "Tier_B"),
        ],
        "by_geographic_group": [
            _compute_subset_eval(sub, str(gid))
            for gid, sub in elig_df.groupby("leakage_group_id", sort=True)
        ],
        "group_bootstrap_ci": _group_bootstrap_mae_and_dir(elig_df, seed=42, n_reps=2000),
        "tier_b_leachate_area_summary": {
            "leachate_pairs_count": int(tb_df["has_leachate_either_date"].sum()),
            "earlier_leachate_mae_m2": round(float(np.mean(np.abs(tb_df["pred_earlier_leachate_m2"] - tb_df["gt_earlier_leachate_m2"]))), 2),
            "later_leachate_mae_m2": round(float(np.mean(np.abs(tb_df["pred_later_leachate_m2"] - tb_df["gt_later_leachate_m2"]))), 2),
            "net_leachate_mae_m2": round(float(np.mean(np.abs(tb_df["pred_net_leachate_m2"] - tb_df["gt_net_leachate_m2"]))), 2),
        },
        "secondary_4d2_model_reference_note": {
            "model_id": "temporal_known_site_segformer_b0",
            "status": "TRAINING_EXPOSED_ON_EARLIER_DATE_DIAGNOSTIC_ONLY",
            "note": "Earlier dates of all 747 pairs (681 train, 66 val) were seen by 4D.2 training/validation. Stage 1 Tier A pooled IoU was 0.6772 (vs 0.6416 unexposed 4D.1).",
        },
    }
    (report_dir / "change_evaluation_metrics.json").write_text(json.dumps(eval_metrics, indent=2), encoding="utf-8")
    pd.DataFrame(eval_metrics["by_geographic_group"]).to_csv(
        report_dir / "per_geographic_group_change_metrics.csv", index=False
    )

    # Save Tier B JSON & summary CSV
    tb_summary = {
        "pairs_processed": int(len(tb_df)),
        "inference_duration_sec": tb_infer_dur,
        "checkpoint_id": PRIMARY_MODEL_ID,
        "checkpoint_sha256": actual_sha,
        "preprocess_sha256": prep_sha,
        "evaluation": eval_metrics["tier_b_only"],
        "classification_counts": tb_df["change_classification"].value_counts().to_dict(),
        "pairs": tb_rows,
    }
    (report_dir / "tier_b_results.json").write_text(json.dumps(tb_summary, indent=2), encoding="utf-8")

    # Uncertainty analysis JSON
    unc_analysis = {
        "validation_pair_search": {
            "val_exact_grid_aligned_pairs_in_4d1_val": 0,
            "conclusion": "No temporally paired 2018-2020 validation pairs exist in temporal_unseen_site_validation. Therefore heuristic boundary tolerance sensitivity (r=1, 3, 5 px) and probability margin bands (p in [0.25, 0.75]) are reported as sensitivity scenarios, NOT empirically calibrated statistical CIs.",
        },
        "boundary_sensitivity_summary_tier_b": {
            "mean_reg_1px_m2": round(float(tb_df["reg_sensitivity_1px_m2"].mean()), 2),
            "mean_reg_3px_m2": round(float(tb_df["reg_sensitivity_3px_m2"].mean()), 2),
            "mean_reg_5px_m2": round(float(tb_df["reg_sensitivity_5px_m2"].mean()), 2),
            "mean_seg_margin_m2": round(float(tb_df["seg_uncertainty_m2"].mean()), 2),
            "mean_combined_3px_m2": round(float(tb_df["combined_sensitivity_3px_m2"].mean()), 2),
            "r_3px_nonzero_waste_mean_m2": round(float(tb_df[tb_df["has_waste_either_date"]]["combined_sensitivity_3px_m2"].mean()), 2),
        },
        "determinate_vs_indeterminate": {
            "tier_a": ta_df["change_classification"].value_counts().to_dict(),
            "tier_b": tb_df["change_classification"].value_counts().to_dict(),
            "tier_c": {CHANGE_CATEGORY_INDETERMINATE: int(len(tc_df))},
        },
    }
    (report_dir / "change_uncertainty_analysis.json").write_text(json.dumps(unc_analysis, indent=2), encoding="utf-8")

    # Bounded site-level overlap-aware UTM mosaics
    site_res = _run_site_level_mosaics(elig_df, raw_mt, pred_cache, master_by_id, report_dir)

    # Visual galleries & 9 plots
    tb_galleries = _render_tier_b_galleries(tb_df, raw_mt, pred_cache, report_dir)
    plot_paths = _save_stage2_plots(elig_df, eval_metrics, site_res, pair_df, report_dir / "plots")

    # Save unified summary CSV (all 608 eligible pairs)
    elig_df.to_csv(report_dir / "change_detection_summary.csv", index=False)

    # Build strict application-ready records across ALL 747 pairs (Tier A + B quantitative, Tier C null-valued)
    elig_map = {r["pair_id"]: r for r in elig_df.to_dict("records")}
    tc_map = {r["pair_id"]: r for r in tc_df.to_dict("records")}
    app_records: list[dict[str, Any]] = []
    for row in pair_df.itertuples(index=False):
        pid = str(row.pair_id)
        ea_m = master_by_id.loc[str(row.earlier_prefix)]
        bbox = [float(ea_m["lon_min"]), float(ea_m["lat_min"]), float(ea_m["lon_max"]), float(ea_m["lat_max"])]
        tier = str(row.registration_tier)

        if tier in ("Tier_A", "Tier_B"):
            er = elig_map[pid]
            flags = [tier, str(row.pair_classification), "unexposed_4d1_model"]
            if tier == "Tier_B":
                flags.append("registration_unverified_sensitivity_band_only")
            if er["change_classification"] == CHANGE_CATEGORY_INDETERMINATE:
                flags.append("indeterminate_within_uncertainty_range")
            hr = bool(tier != "Tier_A" or er["change_classification"] != CHANGE_CATEGORY_NO_CHANGE)
            app_records.append(
                build_application_record(
                    pair_id=pid,
                    site_id=str(row.physical_site_id),
                    leakage_group_id=str(row.leakage_group_id),
                    earlier_year=int(row.earlier_year),
                    later_year=int(row.later_year),
                    footprint_bbox_epsg4326=bbox,
                    registration_tier=tier,
                    earlier_waste_area_m2=er["pred_earlier_waste_m2"],
                    later_waste_area_m2=er["pred_later_waste_m2"],
                    net_waste_change_m2=er["pred_net_waste_m2"],
                    uncertainty_range_m2=er["primary_3px_range_m2"],
                    change_classification=er["change_classification"],
                    model_checkpoint_id=PRIMARY_MODEL_ID,
                    model_checkpoint_sha256=actual_sha,
                    earlier_mask_path=pred_cache[str(row.earlier_prefix)]["mask_path"],
                    later_mask_path=pred_cache[str(row.later_prefix)]["mask_path"],
                    training_exposure_status="unexposed_4d1_primary_later_in_4d1_test",
                    evidence_quality_flags=flags,
                    human_review_required=hr,
                )
            )
        else:
            tr = tc_map[pid]
            app_records.append(
                build_application_record(
                    pair_id=pid,
                    site_id=str(row.physical_site_id),
                    leakage_group_id=str(row.leakage_group_id),
                    earlier_year=int(row.earlier_year),
                    later_year=int(row.later_year),
                    footprint_bbox_epsg4326=bbox,
                    registration_tier="Tier_C",
                    earlier_waste_area_m2=None,
                    later_waste_area_m2=None,
                    net_waste_change_m2=None,
                    uncertainty_range_m2=None,
                    change_classification=CHANGE_CATEGORY_INDETERMINATE,
                    model_checkpoint_id=PRIMARY_MODEL_ID,
                    model_checkpoint_sha256=actual_sha,
                    earlier_mask_path=None,
                    later_mask_path=None,
                    training_exposure_status="excluded_tier_c",
                    evidence_quality_flags=["Tier_C_excluded", str(tr["pair_classification"]), str(tr["registration_verification_status"])],
                    human_review_required=True,
                )
            )

    app_export = _export_application_outputs(app_records)

    final_results = {
        "phase": "4E_Stage2_Complete",
        "model_checkpoint_id": PRIMARY_MODEL_ID,
        "model_checkpoint_sha256": actual_sha,
        "preprocess_sha256": prep_sha,
        "tier_counts": {"Tier_A": len(ta_df), "Tier_B": len(tb_df), "Tier_C_excluded": len(tc_df), "total": len(app_records)},
        "tier_b_gpu_inference_duration_sec": tb_infer_dur,
        "evaluation_summary": {
            "all_eligible_608": eval_metrics["all_eligible_tier_a_plus_b"],
            "waste_containing": eval_metrics["waste_containing_pairs"],
            "background_only": eval_metrics["background_only_pairs"],
            "leachate_containing": eval_metrics["leachate_containing_pairs"],
        },
        "site_level_mosaic_count": len(site_res["sites"]),
        "galleries": {
            "tier_a": len(tier_a_saved["galleries"]),
            "tier_b_representative": len(tb_galleries["representative"]),
            "tier_b_failures": len(tb_galleries["failures"]),
            "tier_c_diagnostic": len(tc_gal),
        },
        "plots": plot_paths,
        "application_outputs": app_export,
    }
    (report_dir / "change_detection_results.json").write_text(json.dumps(final_results, indent=2), encoding="utf-8")
    print(json.dumps(final_results, indent=2), flush=True)


if __name__ == "__main__":
    main()
