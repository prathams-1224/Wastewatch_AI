"""Phase 2 orchestration: Geographic reconstruction, temporal correspondence, and regulatory feasibility."""

from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from geospatial.indexing.site_clustering import investigate_duplicates, reconstruct_physical_sites
from geospatial.indexing.spatial_index import SpatialFootprintIndex, validate_footprints
from geospatial.mosaicking.pilot_mosaic import run_pilot_mosaics
from geospatial.registration.registration_audit import run_registration_pilot
from geospatial.regulatory.site_matching import run_regulatory_matching_pilot
from geospatial.regulatory.source_registry import build_regulatory_source_registry, save_regulatory_registry
from geospatial.temporal.pair_matching import audit_all_temporal_keys, discover_nonmatching_temporal_overlaps
from geospatial.temporal.reference_change import run_reference_change_analysis


def _assess_split_feasibility(
    manifest_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    chg_df: pd.DataFrame,
) -> dict[str, Any]:
    """Task 14: Assess feasibility of Spatial, Temporal, and Multitemporal Change splits without creating them."""
    # A. Spatial generalization: group by leakage_group_id
    lkg_stats = (
        manifest_df.groupby("leakage_group_id")
        .agg(
            images=("prefix", "count"),
            fg_images=("audit_status", lambda s: int((s == "valid_foreground_annotation").sum())),
            waste_images=("valid_waste_pixels", lambda s: int((s > 0).sum())),
            waste_pixels=("valid_waste_pixels", "sum"),
            leachate_pixels=("valid_leachate_pixels", "sum"),
        )
        .reset_index()
    )
    lkg_with_waste = int((lkg_stats["waste_images"] > 0).sum())

    # B. Temporal generalization: by year
    year_summary = {}
    for y, grp in manifest_df.groupby("year"):
        year_summary[str(int(y))] = {
            "total_images": int(len(grp)),
            "fg_images": int((grp["audit_status"] == "valid_foreground_annotation").sum()),
            "waste_images": int((grp["valid_waste_pixels"] > 0).sum()),
            "waste_pixels": int(grp["valid_waste_pixels"].sum()),
        }

    # C. Multitemporal change evaluation: eligible pairs with waste in at least one year
    waste_pairs = (
        chg_df[(chg_df["waste_earlier_area_m2"] > 0) | (chg_df["waste_later_area_m2"] > 0)]
        if not chg_df.empty
        else pd.DataFrame()
    )
    unique_lkg_with_waste_pairs = int(waste_pairs["leakage_group_id"].nunique()) if not waste_pairs.empty else 0

    return {
        "spatial_generalization": {
            "feasible": lkg_with_waste >= 10,
            "total_leakage_groups": int(len(lkg_stats)),
            "leakage_groups_with_waste": lkg_with_waste,
            "total_waste_images": int((manifest_df["valid_waste_pixels"] > 0).sum()),
            "total_waste_pixels": int(manifest_df["valid_waste_pixels"].sum()),
            "note": "Splits must be grouped by leakage_group_id to prevent overlap/same-site leakage.",
        },
        "temporal_generalization": {
            "feasible": True,
            "per_year": year_summary,
            "note": "Each site has at most 2 years in 2018-2023; cross-year splits test temporal shift, and known-site vs unseen-site temporal splits must be explicitly distinguished.",
        },
        "multitemporal_change_evaluation": {
            "feasible": unique_lkg_with_waste_pairs >= 5,
            "eligible_aligned_pairs": int(len(chg_df)),
            "waste_containing_aligned_pairs": int(len(waste_pairs)),
            "leakage_groups_with_waste_pairs": unique_lkg_with_waste_pairs,
            "note": "For strict unseen-site multitemporal test, neither earlier nor later observations of held-out leakage_group_id may appear in training.",
        },
    }


def run_phase2(workspace_root: Path, skip_mosaics: bool = False) -> dict[str, Any]:
    tracemalloc.start()
    t0 = time.perf_counter()

    with (workspace_root / "configs/geospatial.yaml").open("r", encoding="utf-8") as fh:
        geo_cfg = yaml.safe_load(fh)

    meta_dir = workspace_root / "data/metadata"
    reports_dir = workspace_root / "reports/phase2"
    comp_dir = reports_dir / "temporal_comparisons"
    reg_dir = reports_dir / "registration_review"
    mosaic_dir = reports_dir / "pilot_mosaics"
    clust_dir = reports_dir / "site_clustering"
    plots_dir = reports_dir / "plots"
    for d in (comp_dir, reg_dir, mosaic_dir, clust_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Task 1: Load & validate Phase 1 inventory
    inv_df = pd.read_parquet(meta_dir / "wastepnoa_inventory.parquet")
    with (meta_dir / "wastepnoa_audit.json").open("r", encoding="utf-8") as fh:
        p1_audit = json.load(fh)

    # Task 2: Spatial index & footprint validation
    spatial_idx = SpatialFootprintIndex(inv_df)
    fp_validation = validate_footprints(inv_df)

    # Task 3: Physical geographic site reconstruction
    clust_cfg = geo_cfg["clustering"]
    site_res = reconstruct_physical_sites(
        inv_df,
        spatial_idx,
        distance_thresholds_m=clust_cfg["distance_thresholds_m"],
        primary_threshold_m=clust_cfg["primary_physical_site_threshold_m"],
    )
    manifest_df = site_res["manifest_df"]
    site_inv_df = site_res["physical_site_inventory_df"]

    manifest_df.to_parquet(meta_dir / "geographic_group_manifest.parquet", index=False)
    site_inv_df.to_csv(meta_dir / "physical_site_inventory.csv", index=False)
    with (meta_dir / "physical_sites.geojson").open("w", encoding="utf-8") as fh:
        json.dump(site_res["physical_sites_geojson"], fh)

    # Clustering threshold plot
    tc_df = pd.DataFrame(site_res["threshold_comparison"])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(tc_df["threshold_m"], tc_df["cluster_count"], marker="o", label="Physical Site Clusters")
    ax.plot(tc_df["threshold_m"], tc_df["multi_landfill_id_clusters"], marker="s", label="Multi-Landfill-ID Clusters")
    ax.set_title("Physical Site Clustering Sensitivity to Distance Threshold")
    ax.set_xlabel("Distance Threshold (m)")
    ax.set_ylabel("Cluster Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(clust_dir / "threshold_sensitivity.png", dpi=150)
    plt.close(fig)

    # Task 4: Duplicate image investigation
    dup_df, dup_summary = investigate_duplicates(manifest_df)
    dup_df.to_csv(meta_dir / "duplicate_groups.csv", index=False)
    suspected_reused = set(dup_summary["suspected_reused_prefixes"])

    # Task 5: Complete temporal correspondence audit
    tol = geo_cfg["temporal_correspondence"]["tolerances"]
    pair_df = audit_all_temporal_keys(manifest_df, tol, suspected_reused_prefixes=suspected_reused)
    pair_df.to_parquet(meta_dir / "temporal_pair_manifest.parquet", index=False)
    pair_df.to_csv(meta_dir / "temporal_pair_manifest.csv", index=False)

    # Task 6: Nonmatching temporal footprint discovery
    nonmatching_summary = discover_nonmatching_temporal_overlaps(manifest_df, spatial_idx)

    # Task 7: Image registration quality pilot (~36 pairs)
    reg_cfg = geo_cfg["registration_pilot"]
    reg_df = run_registration_pilot(
        pair_df,
        workspace_root,
        reg_dir,
        sample_size=int(reg_cfg["sample_size"]),
        seed=int(reg_cfg["seed"]),
    )
    reg_df.to_csv(meta_dir / "registration_quality.csv", index=False)

    # Tasks 8, 9, 10: Reference waste/leachate change analysis & panels
    chg_df, panel_paths = run_reference_change_analysis(pair_df, workspace_root, comp_dir)
    chg_df.to_csv(meta_dir / "reference_change_statistics.csv", index=False)

    # Task 11: Preliminary site mosaic pilot (<= 3 sites)
    mosaic_summaries = [] if skip_mosaics else run_pilot_mosaics(
        manifest_df, chg_df, workspace_root, mosaic_dir, max_sites=int(geo_cfg["mosaicking_pilot"]["max_sites"])
    )

    # Tasks 12 & 13: Regulatory source registry & matching pilot
    reg_sources = build_regulatory_source_registry()
    save_regulatory_registry(reg_sources, meta_dir / "regulatory_source_registry.csv")
    reg_match_df = run_regulatory_matching_pilot(
        site_inv_df, official_records_df=None, pilot_count=int(geo_cfg["regulatory"]["pilot_site_count"])
    )
    reg_match_df.to_csv(meta_dir / "regulatory_match_pilot.csv", index=False)

    # Phase 2 plots
    if not pair_df.empty:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        vc = pair_df["pair_classification"].value_counts()
        ax.bar(vc.index.astype(str), vc.values, color="#2b6cb0")
        ax.set_title("Temporal Pair Classification (All Matching Keys)")
        ax.set_ylabel("Pair Count")
        plt.xticks(rotation=20, ha="right")
        fig.tight_layout()
        fig.savefig(plots_dir / "temporal_pair_classification.png", dpi=150)
        plt.close(fig)

    if not reg_df.empty and reg_df["displacement_px"].notna().any():
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.hist(reg_df["displacement_px"].dropna(), bins=20, color="#38a169", edgecolor="white")
        ax.set_title("Registration Pilot Residual Displacement (pixels)")
        ax.set_xlabel("Displacement (px)")
        ax.set_ylabel("Pair Count")
        fig.tight_layout()
        fig.savefig(plots_dir / "registration_displacement_hist.png", dpi=150)
        plt.close(fig)

    if not chg_df.empty:
        nz = chg_df[(chg_df["waste_earlier_area_m2"] > 0) | (chg_df["waste_later_area_m2"] > 0)]
        if not nz.empty:
            fig, ax = plt.subplots(figsize=(7, 4.2))
            ax.hist(nz["waste_net_change_m2"], bins=30, color="#dd6b20", edgecolor="white")
            ax.set_title("Reference Net Waste Area Change Distribution (m2)")
            ax.set_xlabel("Net Change (m2)")
            ax.set_ylabel("Pair Count")
            fig.tight_layout()
            fig.savefig(plots_dir / "reference_waste_net_change_hist.png", dpi=150)
            plt.close(fig)

    # Task 14: Split feasibility
    split_feasibility = _assess_split_feasibility(manifest_df, pair_df, chg_df)

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    duration_s = time.perf_counter() - t0

    # Summary JSON
    year_combos = (
        pair_df.groupby(["earlier_year", "later_year"]).size().to_dict() if not pair_df.empty else {}
    )
    year_combos_str = {f"{k[0]}->{k[1]}": int(v) for k, v in year_combos.items()}
    intervals_str = (
        {str(int(k)): int(v) for k, v in pair_df["observation_interval_years"].value_counts().items()}
        if not pair_df.empty
        else {}
    )

    readiness = {
        "duration_seconds": round(duration_s, 2),
        "peak_traced_memory_mb": round(peak_mem_bytes / (1024 * 1024), 2),
        "phase1_reconciled_tifs": int(len(inv_df)),
        "phase1_expected_tifs": int(p1_audit["total_tif_count"]),
        "footprint_validation": fp_validation,
        "site_reconstruction": {
            "physical_site_count": site_res["physical_site_count"],
            "leakage_group_count": site_res["leakage_group_count"],
            "threshold_comparison": site_res["threshold_comparison"],
            "ambiguous_site_count": int(site_inv_df["ambiguous_grouping_flag"].sum()),
        },
        "duplicates": dup_summary,
        "temporal_correspondence": {
            "total_matching_pairs": int(len(pair_df)),
            "classification_counts": {str(k): int(v) for k, v in pair_df["pair_classification"].value_counts().items()} if not pair_df.empty else {},
            "year_combinations": year_combos_str,
            "interval_years": intervals_str,
        },
        "nonmatching_temporal_overlaps": nonmatching_summary,
        "registration_pilot": {
            "sampled_pairs": int(len(reg_df)),
            "reliable_pairs": int(reg_df["reliable"].sum()) if not reg_df.empty else 0,
            "human_review_required": int(reg_df["human_review_required"].sum()) if not reg_df.empty else 0,
            "median_displacement_px": round(float(reg_df["displacement_px"].dropna().median()), 3) if not reg_df.empty and reg_df["displacement_px"].notna().any() else None,
            "median_displacement_m": round(float(reg_df["displacement_m"].dropna().median()), 3) if not reg_df.empty and reg_df["displacement_m"].notna().any() else None,
        },
        "reference_change": {
            "pairs_evaluated": int(len(chg_df)),
            "conservation_all_ok": bool(chg_df["waste_conservation_ok"].all() and chg_df["leachate_conservation_ok"].all()) if not chg_df.empty else True,
            "total_earlier_waste_m2": round(float(chg_df["waste_earlier_area_m2"].sum()), 2) if not chg_df.empty else 0.0,
            "total_later_waste_m2": round(float(chg_df["waste_later_area_m2"].sum()), 2) if not chg_df.empty else 0.0,
            "total_new_waste_m2": round(float(chg_df["waste_new_area_m2"].sum()), 2) if not chg_df.empty else 0.0,
            "total_persistent_waste_m2": round(float(chg_df["waste_persistent_area_m2"].sum()), 2) if not chg_df.empty else 0.0,
            "total_removed_waste_m2": round(float(chg_df["waste_removed_area_m2"].sum()), 2) if not chg_df.empty else 0.0,
            "comparison_panel_count": int(len(panel_paths)),
        },
        "pilot_mosaics": mosaic_summaries,
        "regulatory_pilot": {
            "sources_documented": int(len(reg_sources)),
            "pilot_sites_evaluated": int(len(reg_match_df)),
            "status_counts": {str(k): int(v) for k, v in reg_match_df["regulatory_status"].value_counts().items()} if not reg_match_df.empty else {},
        },
        "split_feasibility": split_feasibility,
    }
    with (meta_dir / "phase2_readiness.json").open("w", encoding="utf-8") as fh:
        json.dump(readiness, fh, indent=2)

    return readiness


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WasteWatch AI Phase 2 pipeline.")
    parser.add_argument("--skip-mosaics", action="store_true")
    args = parser.parse_args()
    res = run_phase2(WORKSPACE_ROOT, skip_mosaics=args.skip_mosaics)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
