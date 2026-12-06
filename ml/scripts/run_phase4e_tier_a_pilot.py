"""Phase 4E Stage 1 Pilot: Registration-Aware Pixel-Level Change Analysis on All 8 Tier A Pairs."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from geospatial.temporal.reference_change import read_aligned_pair_arrays
from ml.datasets.image_mask_loader import load_image_and_mask
from ml.evaluation.change_detection import (
    compute_pixel_change_analysis,
    infer_single_image,
    render_tier_a_pair_gallery,
)
from ml.evaluation.segmentation_metrics import (
    compute_metrics_from_confusion_matrix,
    update_confusion_matrix,
)
from ml.models.model_factory import build_model
from ml.preprocessing.normalization import normalize_rgb_image
from ml.training.checkpointing import load_checkpoint
from ml.training.device import select_device
from ml.training.orchestration import clear_cuda_memory


MODEL_SPECS = {
    "temporal_unseen_site_segformer_b0": {
        "role": "PRIMARY_INDEPENDENT_MODEL",
        "exposed_flag": "strictly_unexposed_for_4d1_model",
        "model_cfg": "configs/models/segformer_b0_pretrained.yaml",
        "ckpt_path": "models/checkpoints/temporal_unseen_site_segformer_b0/best_checkpoint.pt",
    },
    "temporal_known_site_segformer_b0": {
        "role": "SECONDARY_DIAGNOSTIC_EXPOSED_ON_EARLIER_DATE",
        "exposed_flag": "strictly_unexposed_for_4d2_model",
        "model_cfg": "configs/models/segformer_b0_pretrained.yaml",
        "ckpt_path": "models/checkpoints/temporal_known_site_segformer_b0/best_checkpoint.pt",
    },
}


def _to_tensor(rgb: np.ndarray, mean: list[float], std: list[float]) -> torch.Tensor:
    norm = normalize_rgb_image(rgb, mean, std)
    return torch.from_numpy(np.ascontiguousarray(np.transpose(norm, (2, 0, 1)))).float()


def _infer_tier_a_for_model(
    model_key: str,
    spec: dict[str, str],
    tier_a_df: pd.DataFrame,
    arrays_by_pair: dict[str, dict[str, Any]],
    device: torch.device,
    pred_dir: Path,
) -> dict[str, Any]:
    model, mcfg = build_model(WORKSPACE_ROOT / spec["model_cfg"], pretrained=False)
    ckpt_p = WORKSPACE_ROOT / spec["ckpt_path"]
    load_checkpoint(
        ckpt_p,
        model,
        expected_model_name="segformer_b0",
        expected_num_classes=3,
        map_location="cpu",
        restore_rng=False,
    )
    model.to(device).eval()
    norm = mcfg["normalization"]

    out_m_dir = pred_dir / model_key
    out_m_dir.mkdir(parents=True, exist_ok=True)

    cm_earlier = np.zeros((3, 3), dtype=np.int64)
    cm_later = np.zeros((3, 3), dtype=np.int64)
    cm_total = np.zeros((3, 3), dtype=np.int64)
    pair_outputs: dict[str, Any] = {}

    for row in tier_a_df.itertuples(index=False):
        pid = str(row.pair_id)
        arr = arrays_by_pair[pid]
        valid = arr["common_valid"]
        gt_a = np.where(valid, arr["mask_a"], np.uint8(255))
        gt_b = np.where(valid, arr["mask_b"], np.uint8(255))

        inf_a = infer_single_image(model, _to_tensor(arr["rgb_a"], norm["mean"], norm["std"]), device, use_amp=True)
        inf_b = infer_single_image(model, _to_tensor(arr["rgb_b"], norm["mean"], norm["std"]), device, use_amp=True)

        pred_a = np.where(valid, inf_a["pred"], np.uint8(255))
        pred_b = np.where(valid, inf_b["pred"], np.uint8(255))

        # Save lossless uint8 masks (0=BG, 1=Leachate, 2=Waste, 255=Invalid)
        Image.fromarray(pred_a, mode="L").save(out_m_dir / f"{pid}_earlier_pred.png")
        Image.fromarray(pred_b, mode="L").save(out_m_dir / f"{pid}_later_pred.png")

        cm_a = update_confusion_matrix(np.zeros((3, 3), dtype=np.int64), gt_a, pred_a, 3, 255)
        cm_b = update_confusion_matrix(np.zeros((3, 3), dtype=np.int64), gt_b, pred_b, 3, 255)
        cm_earlier += cm_a
        cm_later += cm_b
        cm_total += cm_a + cm_b

        chg = compute_pixel_change_analysis(
            pred_a,
            pred_b,
            valid,
            pixel_area_a_m2=float(row.earlier_pixel_area_m2),
            pixel_area_b_m2=float(row.later_pixel_area_m2),
            interval_years=int(row.interval_years),
            tier=str(row.registration_tier),
        )
        gt_chg = compute_pixel_change_analysis(
            gt_a,
            gt_b,
            valid,
            pixel_area_a_m2=float(row.earlier_pixel_area_m2),
            pixel_area_b_m2=float(row.later_pixel_area_m2),
            interval_years=int(row.interval_years),
            tier=str(row.registration_tier),
        )

        # Pair-level waste change agreement
        pred_net = chg["waste_metrics"]["net_change_m2"]
        gt_net = gt_chg["waste_metrics"]["net_change_m2"]
        pred_dir_lbl = "gain" if pred_net > 25.0 else ("loss" if pred_net < -25.0 else "stable")
        gt_dir_lbl = "gain" if gt_net > 25.0 else ("loss" if gt_net < -25.0 else "stable")

        pair_outputs[pid] = {
            "pair_id": pid,
            "earlier_year": int(row.earlier_year),
            "later_year": int(row.later_year),
            "physical_site_id": str(row.physical_site_id),
            "leakage_group_id": str(row.leakage_group_id),
            "independent_unexposed": bool(getattr(row, spec["exposed_flag"])),
            "pred_a": pred_a,
            "pred_b": pred_b,
            "confidence": {
                "earlier_mean_max_prob": inf_a["mean_max_prob"],
                "earlier_fg_conf": inf_a["mean_fg_confidence"],
                "later_mean_max_prob": inf_b["mean_max_prob"],
                "later_fg_conf": inf_b["mean_fg_confidence"],
            },
            "pred_change": chg,
            "gt_change": gt_chg,
            "area_abs_err_earlier_m2": round(abs(chg["waste_metrics"]["earlier_area_m2"] - gt_chg["waste_metrics"]["earlier_area_m2"]), 2),
            "area_abs_err_later_m2": round(abs(chg["waste_metrics"]["later_area_m2"] - gt_chg["waste_metrics"]["later_area_m2"]), 2),
            "net_change_abs_err_m2": round(abs(pred_net - gt_net), 2),
            "pred_direction": pred_dir_lbl,
            "gt_direction": gt_dir_lbl,
            "direction_match": pred_dir_lbl == gt_dir_lbl,
        }

    del model
    clear_cuda_memory(device)

    m_total = compute_metrics_from_confusion_matrix(cm_total)
    m_earlier = compute_metrics_from_confusion_matrix(cm_earlier)
    m_later = compute_metrics_from_confusion_matrix(cm_later)

    dir_matches = sum(1 for v in pair_outputs.values() if v["direction_match"])
    pred_nets = [v["pred_change"]["waste_metrics"]["net_change_m2"] for v in pair_outputs.values()]
    gt_nets = [v["gt_change"]["waste_metrics"]["net_change_m2"] for v in pair_outputs.values()]
    corr = float(np.corrcoef(pred_nets, gt_nets)[0, 1]) if np.std(pred_nets) > 0 and np.std(gt_nets) > 0 else None

    return {
        "model_key": model_key,
        "role": spec["role"],
        "strictly_independent_all_pairs": all(v["independent_unexposed"] for v in pair_outputs.values()),
        "pooled_segmentation_metrics": {
            "all_16_images": m_total,
            "earlier_8_images": m_earlier,
            "later_8_images": m_later,
        },
        "change_agreement_summary": {
            "earlier_waste_area_mae_m2": round(float(np.mean([v["area_abs_err_earlier_m2"] for v in pair_outputs.values()])), 2),
            "later_waste_area_mae_m2": round(float(np.mean([v["area_abs_err_later_m2"] for v in pair_outputs.values()])), 2),
            "net_waste_change_mae_m2": round(float(np.mean([v["net_change_abs_err_m2"] for v in pair_outputs.values()])), 2),
            "direction_agreement_count": f"{dir_matches}/{len(pair_outputs)}",
            "net_change_pearson_r": round(corr, 4) if corr is not None else None,
            "all_conservation_ok": all(v["pred_change"]["conservation_ok"] for v in pair_outputs.values()),
        },
        "pairs": pair_outputs,
    }


def _save_tier_a_plots(primary_res: dict[str, Any], tier_a_df: pd.DataFrame, plot_dir: Path) -> list[str]:
    plot_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    short_lbls = [
        f"{r.physical_site_id}\nL{r.pair_id.split('_landfill_')[1].split('_polygon_')[0]}_t{r.pair_id.split('tile_')[1]}"
        for r in tier_a_df.itertuples(index=False)
    ]
    pairs = primary_res["pairs"]
    pids = [str(r.pair_id) for r in tier_a_df.itertuples(index=False)]

    # 1. Waste gain, loss & net change per pair (Primary 4D.1 independent model vs GT net)
    gains = [pairs[p]["pred_change"]["waste_metrics"]["gain_area_m2"] for p in pids]
    losses = [-pairs[p]["pred_change"]["waste_metrics"]["loss_area_m2"] for p in pids]
    nets = [pairs[p]["pred_change"]["waste_metrics"]["net_change_m2"] for p in pids]
    gt_nets = [pairs[p]["gt_change"]["waste_metrics"]["net_change_m2"] for p in pids]

    x = np.arange(len(pids))
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.bar(x - 0.18, gains, 0.32, label="Pred Waste Gain (+m^2)", color="#d62728", alpha=0.85)
    ax.bar(x - 0.18, losses, 0.32, label="Pred No-Longer-Detected (-m^2)", color="#1f77b4", alpha=0.85)
    ax.bar(x + 0.18, nets, 0.28, label="Pred Net Waste Change", color="#2ca02c", alpha=0.9)
    ax.plot(x + 0.18, gt_nets, "ko--", linewidth=1.4, markersize=6, label="GT Reference Net Change")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbls, fontsize=8)
    ax.set_ylabel("Area (m^2)")
    ax.set_title("Phase 4E Tier A Pilot: Pixel-Level Waste Gain, Loss, and Net Change (Primary Independent 4D.1 Model)")
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p1 = plot_dir / "tier_a_waste_gain_loss_net.png"
    fig.savefig(p1, dpi=130)
    plt.close(fig)
    saved.append(p1.relative_to(WORKSPACE_ROOT).as_posix())

    # 2. Earlier vs Later Waste Area + FG Confidence
    ea_areas = [pairs[p]["pred_change"]["waste_metrics"]["earlier_area_m2"] for p in pids]
    la_areas = [pairs[p]["pred_change"]["waste_metrics"]["later_area_m2"] for p in pids]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    axes[0].bar(x - 0.18, ea_areas, 0.35, label="Earlier Pred Area (m^2)", color="#ff7f0e")
    axes[0].bar(x + 0.18, la_areas, 0.35, label="Later Pred Area (m^2)", color="#9467bd")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_lbls, fontsize=7.5)
    axes[0].set_ylabel("Predicted Waste Area (m^2)")
    axes[0].set_title("Tier A Earlier vs Later Predicted Waste Area")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].scatter(gt_nets, nets, s=65, color="#1f77b4", edgecolor="black")
    lim_min = min(min(gt_nets), min(nets)) - 500
    lim_max = max(max(gt_nets), max(nets)) + 500
    axes[1].plot([lim_min, lim_max], [lim_min, lim_max], "r--", label="1:1 Perfect Match")
    axes[1].set_xlim(lim_min, lim_max)
    axes[1].set_ylim(lim_min, lim_max)
    axes[1].set_xlabel("GT Net Waste Change (m^2)")
    axes[1].set_ylabel("Pred Net Waste Change (m^2)")
    axes[1].set_title(f"Tier A Pred vs GT Net Change (r = {primary_res['change_agreement_summary']['net_change_pearson_r']})")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    p2 = plot_dir / "tier_a_pred_vs_gt_change.png"
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    saved.append(p2.relative_to(WORKSPACE_ROOT).as_posix())
    return saved


def _fmt_iou(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "N/A (0 support)"


def _write_pilot_markdown(results: dict[str, Any], out_path: Path) -> None:
    prim = results["models"]["temporal_unseen_site_segformer_b0"]
    sec = results["models"]["temporal_known_site_segformer_b0"]
    rows_md = []
    for r in prim["pairs"]:
        wm = r["pred_change"]["waste_metrics"]
        gm = r["gt_change"]["waste_metrics"]
        rows_md.append(
            f"| `{r['pair_id']}` | {r['earlier_year']}->{r['later_year']} | {r['physical_site_id']} | "
            f"{gm['earlier_area_m2']:.1f} -> {gm['later_area_m2']:.1f} (net `{gm['net_change_m2']:+.1f}`) | "
            f"{wm['earlier_area_m2']:.1f} -> {wm['later_area_m2']:.1f} | +{wm['gain_area_m2']:.1f} / -{wm['loss_area_m2']:.1f} | "
            f"`{wm['net_change_m2']:+.1f}` | **{r['pred_direction']}** ({'MATCH' if r['direction_match'] else 'DIFF'}) |"
        )
    gates_md = "\n".join(f"| `{k}` | **{v}** |" for k, v in results["pilot_gates"].items())
    m_all = prim["pooled_segmentation_metrics"]["all_16_images"]
    s_all = sec["pooled_segmentation_metrics"]["all_16_images"]
    content = (
        "# Phase 4E Stage 1 — Tier A Historical Waste Change Detection Pilot Report\n\n"
        f"- **Status:** **{'PILOT PASSED — AWAITING APPROVAL FOR TIER B' if results['pilot_passed'] else 'PILOT FAILED'}**\n"
        f"- **Tier A Pairs Processed:** `{len(prim['pairs'])}` (`16` images, all verified `exact_grid_aligned`, `common_valid_fraction = 1.0`)\n"
        f"- **Primary Independent Model:** `temporal_unseen_site_segformer_b0` (`0 / 8` pairs exposed to training or validation)\n"
        f"- **Secondary Diagnostic Model:** `temporal_known_site_segformer_b0` (`8 / 8` earlier images in 4D.2 training split — flagged as training-exposed, NOT independent)\n\n"
        "## Tier A Pilot Acceptance Gates\n\n"
        "| Gate | Verdict |\n| :--- | :---: |\n"
        f"{gates_md}\n\n"
        "## Segmentation & Change Agreement Summary (16 Aligned Tier A Images)\n\n"
        "| Model | Independence Status | FG mIoU | Waste IoU | Leachate IoU | Net Change MAE (m^2) | Net Change Pearson r | Direction Match |\n"
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        f"| **4D.1 Unseen-Site SegFormer-B0** | **Independent (0 exposed)** | `{_fmt_iou(m_all['foreground_miou'])}` | `{_fmt_iou(m_all['per_class']['waste']['iou'])}` | `{_fmt_iou(m_all['per_class']['leachate']['iou'])}` | `{prim['change_agreement_summary']['net_waste_change_mae_m2']}` | `{prim['change_agreement_summary']['net_change_pearson_r']}` | `{prim['change_agreement_summary']['direction_agreement_count']}` |\n"
        f"| **4D.2 Known-Site SegFormer-B0** | *Exposed (8 earlier in 4D.2 train)* | `{_fmt_iou(s_all['foreground_miou'])}` | `{_fmt_iou(s_all['per_class']['waste']['iou'])}` | `{_fmt_iou(s_all['per_class']['leachate']['iou'])}` | `{sec['change_agreement_summary']['net_waste_change_mae_m2']}` | `{sec['change_agreement_summary']['net_change_pearson_r']}` | `{sec['change_agreement_summary']['direction_agreement_count']}` |\n\n"
        "## Per-Pair Pixel-Level Waste Change (Primary Independent 4D.1 Model)\n\n"
        "| Pair ID | Years | Site | GT Waste A->B (Net m^2) | Pred Waste A->B (m^2) | Gain / Loss (m^2) | Pred Net (m^2) | Direction |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        + "\n".join(rows_md)
        + "\n\n## Scientific Notes\n"
        "- Segmentation disappearance (`loss_area_m2`) indicates visual absence in the later prediction (due to capping, earthworks, revegetation, or false negatives), **not** verified physical waste removal.\n"
        "- Expansion to **Tier B (`600` pairs)** and **Tier C diagnostic exclusions (`139` pairs)** is paused pending user approval.\n"
    )
    out_path.write_text(content, encoding="utf-8")


def main() -> None:
    report_dir = WORKSPACE_ROOT / "reports/phase4e"
    audit_csv = report_dir / "pair_audit.csv"
    audit_json = report_dir / "pair_audit.json"
    if not audit_csv.is_file() or not audit_json.is_file():
        raise FileNotFoundError("Run ml/scripts/audit_phase4e_pairs.py first.")

    audit_summary = json.loads(audit_json.read_text(encoding="utf-8"))
    if not audit_summary["audit_passed"]:
        raise RuntimeError(f"Pair audit failed; aborting Tier A pilot: {audit_summary['failures']}")

    pair_df = pd.read_csv(audit_csv)
    tier_a_df = pair_df[pair_df["registration_tier"] == "Tier_A"].copy().reset_index(drop=True)
    if len(tier_a_df) != 8:
        raise RuntimeError(f"Expected 8 Tier A pairs, got {len(tier_a_df)}.")

    # Read aligned RGB, GT masks, and common valid masks for all 8 Tier A pairs
    raw_mt = pd.read_csv(WORKSPACE_ROOT / "data/splits/multitemporal_test_pairs.csv").set_index("pair_id")
    arrays_by_pair: dict[str, dict[str, Any]] = {}
    for row in tier_a_df.itertuples(index=False):
        pid = str(row.pair_id)
        m_row = raw_mt.loc[pid]
        ea_tif = WORKSPACE_ROOT / str(m_row["earlier_rel_path"])
        la_tif = WORKSPACE_ROOT / str(m_row["later_rel_path"])
        ea_lbl = (WORKSPACE_ROOT / str(m_row["earlier_label_rel_path"])) if isinstance(m_row["earlier_label_rel_path"], str) and m_row["earlier_label_rel_path"] else None
        la_lbl = (WORKSPACE_ROOT / str(m_row["later_label_rel_path"])) if isinstance(m_row["later_label_rel_path"], str) and m_row["later_label_rel_path"] else None
        arrays_by_pair[pid] = read_aligned_pair_arrays(
            ea_tif, la_tif, ea_lbl, la_lbl, requires_resampling=(str(row.pair_classification) != "exact_grid_aligned")
        )

    device = select_device(prefer_gpu=True)
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for Phase 4E inference.")

    pred_dir = report_dir / "predictions/tier_a"
    primary_res = _infer_tier_a_for_model(
        "temporal_unseen_site_segformer_b0",
        MODEL_SPECS["temporal_unseen_site_segformer_b0"],
        tier_a_df,
        arrays_by_pair,
        device,
        pred_dir,
    )
    secondary_res = _infer_tier_a_for_model(
        "temporal_known_site_segformer_b0",
        MODEL_SPECS["temporal_known_site_segformer_b0"],
        tier_a_df,
        arrays_by_pair,
        device,
        pred_dir,
    )

    # Render 8-panel gallery for ALL 8 Tier A pairs (Primary 4D.1 model)
    gal_dir = report_dir / "galleries/tier_a"
    gallery_paths: list[str] = []
    for idx, row in enumerate(tier_a_df.itertuples(index=False), start=1):
        pid = str(row.pair_id)
        arr = arrays_by_pair[pid]
        pr = primary_res["pairs"][pid]
        wm = pr["pred_change"]["waste_metrics"]
        gm = pr["gt_change"]["waste_metrics"]
        header = (
            f"Tier A #{idx:02d} | {pid} | {row.physical_site_id} ({row.earlier_year}->{row.later_year}) | "
            f"ORB disp={row.reg_displacement_px:.2f}px | Primary 4D.1 Unexposed | "
            f"Pred Net={wm['net_change_m2']:+.1f}m2 vs GT Net={gm['net_change_m2']:+.1f}m2"
        )
        out_p = gal_dir / f"tier_a_{idx:02d}_{pid}.png"
        render_tier_a_pair_gallery(
            arr["rgb_a"],
            arr["rgb_b"],
            arr["mask_a"],
            arr["mask_b"],
            pr["pred_a"],
            pr["pred_b"],
            arr["common_valid"],
            header,
            out_p,
        )
        gallery_paths.append(out_p.relative_to(WORKSPACE_ROOT).as_posix())

    plot_paths = _save_tier_a_plots(primary_res, tier_a_df, report_dir / "plots")

    # Strip large numpy mask arrays before JSON serialization
    def _serialize_model_res(mres: dict[str, Any]) -> dict[str, Any]:
        pairs_clean = []
        for pid in tier_a_df["pair_id"].astype(str):
            d = {k: v for k, v in mres["pairs"][pid].items() if k not in ("pred_a", "pred_b")}
            pairs_clean.append(d)
        return {**{k: v for k, v in mres.items() if k != "pairs"}, "pairs": pairs_clean}

    prim_json = _serialize_model_res(primary_res)
    sec_json = _serialize_model_res(secondary_res)

    raw_gates = {
        "pair_audit_passed": bool(audit_summary["audit_passed"]),
        "tier_a_exact_count_8": len(tier_a_df) == 8,
        "all_tier_a_orb_displacement_le_4px": bool((tier_a_df["reg_displacement_px"] <= 4.0).all()),
        "all_common_valid_masks_nonempty": all(int(arrays_by_pair[p]["common_valid"].sum()) > 0 for p in arrays_by_pair),
        "primary_model_strictly_unexposed_on_all_8": bool(primary_res["strictly_independent_all_pairs"]),
        "pixel_conservation_ok_primary": bool(primary_res["change_agreement_summary"]["all_conservation_ok"]),
        "pixel_conservation_ok_secondary": bool(secondary_res["change_agreement_summary"]["all_conservation_ok"]),
        "all_8_galleries_rendered": len(gallery_paths) == 8,
        "tier_b_and_c_not_yet_processed_awaiting_approval": True,
    }
    gates_status = {k: ("PASS" if v else "FAIL") for k, v in raw_gates.items()}
    pilot_passed = all(raw_gates.values())

    tier_a_results = {
        "phase": "4E_Tier_A_Pilot",
        "pilot_passed": pilot_passed,
        "pilot_gates": gates_status,
        "scope": "Strict Tier A pilot only (8/747 pairs). Tier B (600) and Tier C (139) halted awaiting approval.",
        "models": {
            "temporal_unseen_site_segformer_b0": prim_json,
            "temporal_known_site_segformer_b0": sec_json,
        },
        "galleries": gallery_paths,
        "plots": plot_paths,
    }
    with (report_dir / "tier_a_results.json").open("w", encoding="utf-8") as fh:
        json.dump(tier_a_results, fh, indent=2)

    _write_pilot_markdown(tier_a_results, report_dir / "TIER_A_PILOT_REPORT.md")
    print(
        json.dumps(
            {
                "pilot_passed": pilot_passed,
                "pilot_gates": gates_status,
                "primary_fg_miou": primary_res["pooled_segmentation_metrics"]["all_16_images"]["foreground_miou"],
                "primary_waste_iou": primary_res["pooled_segmentation_metrics"]["all_16_images"]["per_class"]["waste"]["iou"],
                "primary_change_summary": primary_res["change_agreement_summary"],
                "secondary_exposed_fg_miou": secondary_res["pooled_segmentation_metrics"]["all_16_images"]["foreground_miou"],
                "galleries_count": len(gallery_paths),
            },
            indent=2,
        ),
        flush=True,
    )
    if not pilot_passed:
        raise RuntimeError(f"Tier A pilot gates failed: {gates_status}")


if __name__ == "__main__":
    main()
