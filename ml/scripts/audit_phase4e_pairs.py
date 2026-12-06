"""Phase 4E Task A: Comprehensive audit of all 747 multitemporal pairs and exposure history."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from shapely.geometry import box

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from geospatial.indexing.raster_metadata import compute_geodesic_area_m2
from geospatial.registration.registration_audit import estimate_pair_displacement
from ml.training.orchestration import verify_integrity_manifest


EXPECTED_COUNTS = {
    "total_pairs": 747,
    "waste_containing_pairs": 69,
    "Tier_A": 8,
    "Tier_B": 600,
    "Tier_C": 139,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_all_multitemporal_pairs(
    workspace_root: Path,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Audit all pairs in data/splits/multitemporal_test_pairs.csv for geometry, labels, and split exposure."""
    integ = verify_integrity_manifest(workspace_root)
    mt_path = workspace_root / "data/splits/multitemporal_test_pairs.csv"
    mt = pd.read_csv(mt_path)
    master = pd.read_parquet(workspace_root / "data/metadata/master_sample_manifest.parquet")
    master_by_id = master.set_index("sample_id")
    rq = pd.read_csv(workspace_root / "data/metadata/registration_quality.csv")
    rq_map = rq.set_index("pair_id").to_dict("index")

    # Load all Phase 4D splits for strict training-exposure bookkeeping
    splits_4d1 = {
        k: pd.read_csv(workspace_root / f"data/splits/temporal_unseen_site_{k}.csv")
        for k in ("train", "validation", "test")
    }
    splits_4d2 = {
        k: pd.read_csv(workspace_root / f"data/splits/temporal_known_site_{k}.csv")
        for k in ("train", "validation", "test")
    }

    p4d1_train_ids = set(splits_4d1["train"]["sample_id"].astype(str))
    p4d1_val_ids = set(splits_4d1["validation"]["sample_id"].astype(str))
    p4d1_test_ids = set(splits_4d1["test"]["sample_id"].astype(str))
    p4d1_tv_grps = set(splits_4d1["train"]["leakage_group_id"].astype(str)) | set(
        splits_4d1["validation"]["leakage_group_id"].astype(str)
    )

    p4d2_train_ids = set(splits_4d2["train"]["sample_id"].astype(str))
    p4d2_val_ids = set(splits_4d2["validation"]["sample_id"].astype(str))
    p4d2_test_ids = set(splits_4d2["test"]["sample_id"].astype(str))
    p4d2_tv_grps = set(splits_4d2["train"]["leakage_group_id"].astype(str)) | set(
        splits_4d2["validation"]["leakage_group_id"].astype(str)
    )

    rows_out: list[dict[str, Any]] = []
    img_hash_cache: dict[str, str] = {}
    mask_values_seen: set[int] = set()
    failures: list[str] = []

    for r in mt.itertuples(index=False):
        pid = str(r.pair_id)
        ea_id = str(r.earlier_prefix)
        la_id = str(r.later_prefix)
        ea_p = workspace_root / str(r.earlier_rel_path)
        la_p = workspace_root / str(r.later_rel_path)
        tier = str(r.registration_tier)

        if not ea_p.is_file() or not la_p.is_file():
            failures.append(f"missing_raster:{pid}")
            continue
        if int(r.earlier_year) >= int(r.later_year) or int(r.observation_interval_years) <= 0:
            failures.append(f"invalid_temporal_order:{pid}")
        if ea_id == la_id:
            failures.append(f"identical_prefix:{pid}")

        # Hash cache for exact duplicate detection
        h_ea = img_hash_cache.setdefault(ea_id, _sha256_file(ea_p))
        h_la = img_hash_cache.setdefault(la_id, _sha256_file(la_p))
        exact_dup = h_ea == h_la
        if exact_dup:
            failures.append(f"identical_image_bytes:{pid}")

        # Inspect actual rasters + alpha masks + geodesic pixel area
        with rasterio.open(ea_p) as src_a:
            crs_a = str(src_a.crs)
            wh_a = (src_a.width, src_a.height)
            has_alpha_a = src_a.count >= 4
            valid_a = (src_a.read(4) > 0) if has_alpha_a else np.ones((src_a.height, src_a.width), dtype=bool)
            bounds_a = src_a.bounds
            t_a = src_a.transform
        with rasterio.open(la_p) as src_b:
            crs_b = str(src_b.crs)
            wh_b = (src_b.width, src_b.height)
            has_alpha_b = src_b.count >= 4
            valid_b = (src_b.read(4) > 0) if has_alpha_b else np.ones((src_b.height, src_b.width), dtype=bool)
            bounds_b = src_b.bounds
            t_b = src_b.transform

        if wh_a != (512, 512) or wh_b != (512, 512):
            failures.append(f"unexpected_dims:{pid}:{wh_a}:{wh_b}")
        if crs_a != crs_b or not crs_a:
            failures.append(f"crs_mismatch:{pid}:{crs_a}:{crs_b}")

        if bool(r.affine_compatible):
            common_valid_px = int((valid_a & valid_b).sum())
            common_valid_frac = round(common_valid_px / (512 * 512), 6)
        else:
            # Approximate footprint overlap fraction when grids differ before resampling
            common_valid_px = None
            common_valid_frac = round(
                float(r.intersection_area_m2) / max(1e-9, float(r.union_area_m2))
                * min(float(r.earlier_coverage_fraction), float(r.later_coverage_fraction)),
                6,
            )

        ea_m = master_by_id.loc[ea_id]
        la_m = master_by_id.loc[la_id]
        ea_px_area_m2 = compute_geodesic_area_m2(box(bounds_a.left, bounds_a.bottom, bounds_a.right, bounds_a.top)) / (512 * 512)
        la_px_area_m2 = compute_geodesic_area_m2(box(bounds_b.left, bounds_b.bottom, bounds_b.right, bounds_b.top)) / (512 * 512)

        # Annotations
        ea_has_lbl = isinstance(r.earlier_label_rel_path, str) and bool(r.earlier_label_rel_path)
        la_has_lbl = isinstance(r.later_label_rel_path, str) and bool(r.later_label_rel_path)
        ea_lbl_valid = str(r.earlier_audit_status) in ("valid_foreground_annotation", "valid_background_only")
        la_lbl_valid = str(r.later_audit_status) in ("valid_foreground_annotation", "valid_background_only")
        if ea_has_lbl:
            lp_a = workspace_root / str(r.earlier_label_rel_path)
            if not lp_a.is_file():
                failures.append(f"missing_label_a:{pid}")
            else:
                with Image.open(lp_a) as im_a:
                    mask_values_seen.update(int(v) for v in np.unique(np.asarray(im_a)))
        if la_has_lbl:
            lp_b = workspace_root / str(r.later_label_rel_path)
            if not lp_b.is_file():
                failures.append(f"missing_label_b:{pid}")
            else:
                with Image.open(lp_b) as im_b:
                    mask_values_seen.update(int(v) for v in np.unique(np.asarray(im_b)))

        # Registration metadata (use RQ table if present; run live ORB check on Tier A for certainty)
        rq_info = rq_map.get(pid)
        reg_disp_px = float(rq_info["displacement_px"]) if (rq_info and pd.notna(rq_info.get("displacement_px"))) else None
        reg_reliable = bool(rq_info["reliable"]) if rq_info else None
        if tier == "Tier_A":
            orb = estimate_pair_displacement(ea_p, la_p)
            reg_disp_px = orb["displacement_px"]
            reg_reliable = orb["reliable"]
            if not orb["reliable"] or (orb["displacement_px"] is None) or (orb["displacement_px"] > 4.0):
                failures.append(f"tier_a_registration_failed:{pid}:{orb}")

        # Exposure flags vs 4D.1 & 4D.2
        gid = str(r.leakage_group_id)
        exp_4d1_tv = (ea_id in p4d1_train_ids | p4d1_val_ids) or (la_id in p4d1_train_ids | p4d1_val_ids)
        exp_4d1_grp = gid in p4d1_tv_grps
        exp_4d2_tr_ea = ea_id in p4d2_train_ids
        exp_4d2_va_ea = ea_id in p4d2_val_ids
        exp_4d2_grp = gid in p4d2_tv_grps

        rows_out.append(
            {
                "pair_id": pid,
                "earlier_prefix": ea_id,
                "later_prefix": la_id,
                "earlier_year": int(r.earlier_year),
                "later_year": int(r.later_year),
                "interval_years": int(r.observation_interval_years),
                "physical_site_id": str(r.physical_site_id),
                "leakage_group_id": gid,
                "registration_tier": tier,
                "registration_verification_status": str(r.registration_verification_status),
                "pair_classification": str(r.pair_classification),
                "crs": crs_a,
                "crs_compatible": bool(r.crs_compatible),
                "affine_compatible": bool(r.affine_compatible),
                "dimension_compatible": bool(r.dimension_compatible),
                "earlier_gsd_m": round(float(abs(t_a.a) * 111320.0 * np.cos(np.radians(0.5 * (bounds_a.bottom + bounds_a.top)))), 4)
                if "4326" in crs_a
                else round(float(abs(t_a.a)), 4),
                "earlier_pixel_spacing_x_m": round(float(r.earlier_pixel_spacing_x_m), 5),
                "later_pixel_spacing_x_m": round(float(r.later_pixel_spacing_x_m), 5),
                "earlier_pixel_area_m2": round(float(ea_px_area_m2), 6),
                "later_pixel_area_m2": round(float(la_px_area_m2), 6),
                "footprint_iou": round(float(r.footprint_iou), 5),
                "has_alpha_earlier": has_alpha_a,
                "has_alpha_later": has_alpha_b,
                "common_valid_pixels_aligned": common_valid_px,
                "common_valid_fraction": common_valid_frac,
                "earlier_audit_status": str(r.earlier_audit_status),
                "later_audit_status": str(r.later_audit_status),
                "both_annotations_usable": bool(ea_lbl_valid and la_lbl_valid),
                "earlier_waste_pixels": int(r.earlier_waste_pixels),
                "later_waste_pixels": int(r.later_waste_pixels),
                "earlier_leachate_pixels": int(r.earlier_leachate_pixels),
                "later_leachate_pixels": int(r.later_leachate_pixels),
                "has_waste_either_date": bool(int(r.earlier_waste_pixels) > 0 or int(r.later_waste_pixels) > 0),
                "has_foreground_either_date": bool(
                    int(r.earlier_waste_pixels) > 0
                    or int(r.later_waste_pixels) > 0
                    or int(r.earlier_leachate_pixels) > 0
                    or int(r.later_leachate_pixels) > 0
                ),
                "dup_group_earlier": str(ea_m["duplicate_group_id"]) if pd.notna(ea_m["duplicate_group_id"]) else "",
                "dup_group_later": str(la_m["duplicate_group_id"]) if pd.notna(la_m["duplicate_group_id"]) else "",
                "exact_identical_image_bytes": exact_dup,
                "reg_displacement_px": reg_disp_px,
                "reg_reliable": reg_reliable,
                "exposed_4d1_train_or_val_sample": bool(exp_4d1_tv),
                "exposed_4d1_group": bool(exp_4d1_grp),
                "later_in_4d1_test": bool(la_id in p4d1_test_ids),
                "exposed_4d2_earlier_in_train": bool(exp_4d2_tr_ea),
                "exposed_4d2_earlier_in_val": bool(exp_4d2_va_ea),
                "exposed_4d2_group": bool(exp_4d2_grp),
                "later_in_4d2_test": bool(la_id in p4d2_test_ids),
                "strictly_unexposed_for_4d1_model": bool(not exp_4d1_tv and not exp_4d1_grp),
                "strictly_unexposed_for_4d2_model": bool(not exp_4d2_tr_ea and not exp_4d2_va_ea and not exp_4d2_grp),
            }
        )

    audit_df = pd.DataFrame(rows_out)
    if not mask_values_seen.issubset({0, 1, 2}):
        failures.append(f"unexpected_mask_labels:{sorted(mask_values_seen)}")

    tier_counts = audit_df["registration_tier"].value_counts().to_dict()
    waste_pairs_count = int(audit_df["has_waste_either_date"].sum())
    counts_match = (
        len(audit_df) == EXPECTED_COUNTS["total_pairs"]
        and waste_pairs_count == EXPECTED_COUNTS["waste_containing_pairs"]
        and tier_counts.get("Tier_A", 0) == EXPECTED_COUNTS["Tier_A"]
        and tier_counts.get("Tier_B", 0) == EXPECTED_COUNTS["Tier_B"]
        and tier_counts.get("Tier_C", 0) == EXPECTED_COUNTS["Tier_C"]
    )

    summary = {
        "audit_passed": bool(integ["passed"] and counts_match and len(failures) == 0),
        "integrity_manifest_passed": bool(integ["passed"]),
        "counts_match_expected": counts_match,
        "manifest_source": "data/splits/multitemporal_test_pairs.csv",
        "expected_counts": EXPECTED_COUNTS,
        "actual_counts": {
            "total_pairs": int(len(audit_df)),
            "waste_containing_pairs": waste_pairs_count,
            "foreground_containing_pairs": int(audit_df["has_foreground_either_date"].sum()),
            "Tier_A": int(tier_counts.get("Tier_A", 0)),
            "Tier_B": int(tier_counts.get("Tier_B", 0)),
            "Tier_C": int(tier_counts.get("Tier_C", 0)),
        },
        "pair_classification_counts": audit_df["pair_classification"].value_counts().to_dict(),
        "year_pair_counts": {
            f"{k[0]}->{k[1]}": int(v) for k, v in audit_df.groupby(["earlier_year", "later_year"]).size().items()
        },
        "annotation_coverage": {
            "both_annotations_usable": int(audit_df["both_annotations_usable"].sum()),
            "raw_mask_values_seen": sorted(mask_values_seen),
        },
        "model_exposure_audit": {
            "temporal_unseen_site_segformer_b0_4d1": {
                "pairs_unexposed_samples_and_groups": int(audit_df["strictly_unexposed_for_4d1_model"].sum()),
                "pairs_exposed_train_or_val": int(audit_df["exposed_4d1_train_or_val_sample"].sum()),
                "pairs_exposed_group": int(audit_df["exposed_4d1_group"].sum()),
                "pairs_with_later_in_4d1_test": int(audit_df["later_in_4d1_test"].sum()),
                "eligibility": "PRIMARY_INDEPENDENT_EVALUATION_MODEL",
            },
            "temporal_known_site_segformer_b0_4d2": {
                "pairs_unexposed_samples_and_groups": int(audit_df["strictly_unexposed_for_4d2_model"].sum()),
                "pairs_earlier_in_4d2_train": int(audit_df["exposed_4d2_earlier_in_train"].sum()),
                "pairs_earlier_in_4d2_val": int(audit_df["exposed_4d2_earlier_in_val"].sum()),
                "pairs_exposed_group": int(audit_df["exposed_4d2_group"].sum()),
                "pairs_with_later_in_4d2_test": int(audit_df["later_in_4d2_test"].sum()),
                "eligibility": "SECONDARY_DIAGNOSTIC_ONLY_TRAINING_EXPOSED_ON_EARLIER_DATE",
            },
        },
        "failures": failures,
        "tier_a_pairs": audit_df[audit_df["registration_tier"] == "Tier_A"][
            [
                "pair_id",
                "earlier_year",
                "later_year",
                "physical_site_id",
                "leakage_group_id",
                "common_valid_pixels_aligned",
                "common_valid_fraction",
                "earlier_pixel_area_m2",
                "reg_displacement_px",
                "earlier_waste_pixels",
                "later_waste_pixels",
                "strictly_unexposed_for_4d1_model",
                "exposed_4d2_earlier_in_train",
            ]
        ].to_dict("records"),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        audit_df.to_csv(out_dir / "pair_audit.csv", index=False)
        with (out_dir / "pair_audit.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        _plot_pair_distribution(audit_df, out_dir / "pair_distribution.png")

    return summary


def _plot_pair_distribution(audit_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # 1. Registration tiers
    t_cnts = [int((audit_df["registration_tier"] == t).sum()) for t in ("Tier_A", "Tier_B", "Tier_C")]
    axes[0].bar(["Tier A\n(Pixel-Level)", "Tier B\n(Area+Uncert)", "Tier C\n(Excluded)"], t_cnts, color=["#2ca02c", "#1f77b4", "#7f7f7f"])
    for i, c in enumerate(t_cnts):
        axes[0].text(i, c + 12, str(c), ha="center", fontweight="bold")
    axes[0].set_ylim(0, max(t_cnts) * 1.15)
    axes[0].set_title("Multitemporal Pairs by Registration Tier (n=747)")
    axes[0].grid(axis="y", alpha=0.3)

    # 2. Year transitions
    yc = audit_df.groupby(["earlier_year", "later_year"]).size()
    lbls = [f"{a}->{b}" for a, b in yc.index]
    axes[1].bar(lbls, yc.values, color="#4c78a8")
    for i, c in enumerate(yc.values):
        axes[1].text(i, int(c) + 12, str(int(c)), ha="center", fontsize=9)
    axes[1].set_ylim(0, max(yc.values) * 1.15)
    axes[1].set_title("Year Transitions")
    axes[1].grid(axis="y", alpha=0.3)

    # 3. Model exposure comparison
    u41 = int(audit_df["strictly_unexposed_for_4d1_model"].sum())
    e41 = len(audit_df) - u41
    u42 = int(audit_df["strictly_unexposed_for_4d2_model"].sum())
    e42 = len(audit_df) - u42
    x = np.arange(2)
    axes[2].bar(x - 0.18, [u41, u42], 0.35, label="Unexposed (Independent)", color="#2ca02c")
    axes[2].bar(x + 0.18, [e41, e42], 0.35, label="Train/Val Exposed", color="#d62728")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(["4D.1 Unseen-Site\nSegFormer-B0", "4D.2 Known-Site\nSegFormer-B0"])
    axes[2].set_ylim(0, 860)
    axes[2].set_title("Model Exposure Status Across 747 Pairs")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main() -> None:
    out_dir = WORKSPACE_ROOT / "reports/phase4e"
    summary = audit_all_multitemporal_pairs(WORKSPACE_ROOT, out_dir=out_dir)
    print(json.dumps(summary, indent=2), flush=True)
    if not summary["audit_passed"]:
        raise RuntimeError(f"Phase 4E pair audit failed: {summary['failures']}")


if __name__ == "__main__":
    main()
