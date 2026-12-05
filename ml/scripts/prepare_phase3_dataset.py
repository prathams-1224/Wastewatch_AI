"""Phase 3 dataset preparation: master manifest, leakage-free splits, baseline metrics, and handoff checksums."""

from __future__ import annotations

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
from PIL import Image, ImageDraw

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from geospatial.indexing.raster_metadata import compute_file_sha256
from geospatial.registration.registration_audit import estimate_pair_displacement
from ml.datasets.image_mask_loader import load_image_and_mask
from ml.datasets.sample_manifest import build_master_sample_manifest
from ml.datasets.sampling import compare_sampling_strategies
from ml.datasets.split_builder import build_multitemporal_change_set, build_spatial_split, build_temporal_splits
from ml.datasets.split_validation import audit_split_leakage, compute_split_statistics
from ml.evaluation.segmentation_metrics import compute_metrics_from_confusion_matrix, update_confusion_matrix
from ml.preprocessing.augmentation_spec import apply_synchronized_augmentation


def _compute_all_background_baseline(df: pd.DataFrame) -> dict[str, Any]:
    """Compute exact trivial all-background prediction baseline from frozen pixel counts."""
    bg = int(df["background_pixel_count"].sum())
    leach = int(df["leachate_pixel_count"].sum())
    waste = int(df["waste_pixel_count"].sum())
    cm = np.array(
        [
            [bg, 0, 0],
            [leach, 0, 0],
            [waste, 0, 0],
        ],
        dtype=np.int64,
    )
    return compute_metrics_from_confusion_matrix(cm)


def _generate_augmentation_examples(
    train_df: pd.DataFrame,
    workspace_root: Path,
    out_dir: Path,
    n_examples: int = 12,
    seed: int = 42,
) -> list[str]:
    fg_train = train_df[train_df["has_foreground"]].sort_values("sample_id")
    if fg_train.empty:
        return []
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(fg_train), size=min(n_examples, len(fg_train)), replace=False)
    sampled = fg_train.iloc[sorted(idx)]

    paths: list[str] = []
    for i, row in enumerate(sampled.itertuples(index=False)):
        loaded = load_image_and_mask(
            row.image_path, row.semantic_mask_path, row.annotation_status, workspace_root
        )
        aug_img, aug_mask, ops = apply_synchronized_augmentation(loaded["image"], loaded["mask"], rng)

        def _colorize(m: np.ndarray) -> np.ndarray:
            vis = np.zeros((m.shape[0], m.shape[1], 3), dtype=np.uint8)
            vis[m == 1] = [0, 140, 255]
            vis[m == 2] = [255, 65, 54]
            vis[m == 255] = [128, 128, 128]
            return vis

        h, w, _ = loaded["image"].shape
        canvas = Image.new("RGB", (w * 4, h + 32), (245, 245, 245))
        canvas.paste(Image.fromarray(loaded["image"]), (0, 32))
        canvas.paste(Image.fromarray(_colorize(loaded["mask"])), (w, 32))
        canvas.paste(Image.fromarray(aug_img), (w * 2, 32))
        canvas.paste(Image.fromarray(_colorize(aug_mask)), (w * 3, 32))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 8), f"{row.sample_id} | ops={','.join(ops) or 'none'}", fill=(20, 20, 20))

        out_p = out_dir / f"aug_{i + 1:02d}_{row.sample_id}.png"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_p)
        paths.append(out_p.relative_to(workspace_root).as_posix())
    return paths


def run_phase3(workspace_root: Path) -> dict[str, Any]:
    tracemalloc.start()
    t0 = time.perf_counter()

    with (workspace_root / "configs/splits.yaml").open("r", encoding="utf-8") as fh:
        split_cfg = yaml.safe_load(fh)["splits"]

    meta_dir = workspace_root / "data/metadata"
    splits_dir = workspace_root / "data/splits"
    reports_dir = workspace_root / "reports/phase3"
    for d in (
        splits_dir,
        reports_dir / "split_distributions",
        reports_dir / "augmentation_examples",
        reports_dir / "class_balance",
        reports_dir / "change_evaluation_review",
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Task 1: Load & validate Phase 1/2 metadata
    inv_df = pd.read_parquet(meta_dir / "wastepnoa_inventory.parquet")
    grp_df = pd.read_parquet(meta_dir / "geographic_group_manifest.parquet")
    dup_df = pd.read_csv(meta_dir / "duplicate_groups.csv")
    tp_df = pd.read_parquet(meta_dir / "temporal_pair_manifest.parquet")
    reg_df = pd.read_csv(meta_dir / "registration_quality.csv")

    assert len(inv_df) == len(grp_df), "Inventory and group manifest row count mismatch"
    assert (inv_df["prefix"].values == grp_df["prefix"].values).all(), "Prefix order mismatch"

    # Tasks 2 & 3: Master sample manifest & duplicate handling
    master_df, excluded_df, dup_summary = build_master_sample_manifest(inv_df, grp_df, dup_df)
    master_df.to_parquet(meta_dir / "master_sample_manifest.parquet", index=False)
    excluded_df.to_csv(meta_dir / "excluded_samples.csv", index=False)

    eligible_df = master_df[master_df["training_eligibility"]].copy()

    # Task 5: Spatial evaluation split
    sp_cfg = split_cfg["spatial"]
    spatial_splits = build_spatial_split(
        eligible_df,
        seed=int(split_cfg["seed"]),
        target_ratios=tuple(sp_cfg["target_ratios"].values()),
        n_trials=int(sp_cfg["candidate_trials"]),
    )
    for name, sdf in spatial_splits.items():
        sdf.to_csv(workspace_root / sp_cfg["manifest_paths"][name], index=False)

    # Task 6: Temporal generalization splits (known-site & unseen-site)
    tmp_cfg = split_cfg["temporal"]
    temporal_splits = build_temporal_splits(
        eligible_df,
        spatial_splits,
        earlier_years=tuple(tmp_cfg["earlier_years"]),
        later_years=tuple(tmp_cfg["later_years"]),
        val_fraction=float(tmp_cfg["earlier_val_fraction"]),
        seed=int(split_cfg["seed"]),
    )
    for name, sdf in temporal_splits["known_site"].items():
        sdf.to_csv(workspace_root / tmp_cfg["known_site_paths"][name], index=False)
    for name, sdf in temporal_splits["unseen_site"].items():
        sdf.to_csv(workspace_root / tmp_cfg["unseen_site_paths"][name], index=False)

    # Task 7: Multitemporal change evaluation set (with bounded registration check on held-out waste pairs)
    mt_pairs = build_multitemporal_change_set(spatial_splits["test"], tp_df, reg_df)
    # Run bounded registration verification on up to 40 unverified Tier_B waste-containing pairs
    unverified_waste = mt_pairs[
        (mt_pairs["registration_tier"] == "Tier_B")
        & ((mt_pairs["earlier_waste_pixels"] > 0) | (mt_pairs["later_waste_pixels"] > 0))
    ].head(40)
    extra_reg: dict[str, tuple[str, str]] = {}
    for row in unverified_waste.itertuples(index=False):
        est = estimate_pair_displacement(
            workspace_root / row.earlier_rel_path,
            workspace_root / row.later_rel_path,
        )
        if est["reliable"] and est["displacement_px"] is not None and est["displacement_px"] <= 4.0:
            extra_reg[row.pair_id] = ("Tier_A", "verified_reliable")
        else:
            extra_reg[row.pair_id] = ("Tier_C", "registration_uncertain_or_failed")

    if extra_reg:
        for idx in mt_pairs.index:
            pid = mt_pairs.at[idx, "pair_id"]
            if pid in extra_reg:
                mt_pairs.at[idx, "registration_tier"] = extra_reg[pid][0]
                mt_pairs.at[idx, "registration_verification_status"] = extra_reg[pid][1]

    mt_pairs.to_csv(workspace_root / split_cfg["multitemporal_change"]["manifest_path"], index=False)

    # Leakage audits & statistics
    spatial_leak = audit_split_leakage(spatial_splits, allow_group_overlap=False)
    unseen_tmp_leak = audit_split_leakage(temporal_splits["unseen_site"], allow_group_overlap=False)
    known_tmp_leak = audit_split_leakage(temporal_splits["known_site"], allow_group_overlap=True)
    leakage_audit = {
        "spatial": spatial_leak,
        "temporal_unseen_site": unseen_tmp_leak,
        "temporal_known_site": known_tmp_leak,
    }
    with (meta_dir / "split_leakage_audit.json").open("w", encoding="utf-8") as fh:
        json.dump(leakage_audit, fh, indent=2)

    split_stats = {
        "spatial": compute_split_statistics(spatial_splits),
        "temporal_known_site": compute_split_statistics(temporal_splits["known_site"]),
        "temporal_unseen_site": compute_split_statistics(temporal_splits["unseen_site"]),
    }
    with (meta_dir / "split_statistics.json").open("w", encoding="utf-8") as fh:
        json.dump(split_stats, fh, indent=2)

    # Task 10: Sampling strategy comparison on spatial_train only
    sampling_comp = compare_sampling_strategies(spatial_splits["train"], seed=int(split_cfg["seed"]))
    with (meta_dir / "sampling_strategy_comparison.json").open("w", encoding="utf-8") as fh:
        json.dump(sampling_comp, fh, indent=2)

    # Task 11: Augmentation examples (12)
    aug_paths = _generate_augmentation_examples(
        spatial_splits["train"], workspace_root, reports_dir / "augmentation_examples", n_examples=12, seed=42
    )

    # Task 14: Trivial all-background baseline metrics
    baseline_metrics = {
        "spatial_validation": _compute_all_background_baseline(spatial_splits["validation"]),
        "spatial_test": _compute_all_background_baseline(spatial_splits["test"]),
        "temporal_unseen_site_test": _compute_all_background_baseline(temporal_splits["unseen_site"]["test"]),
    }
    with (meta_dir / "background_baseline_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(baseline_metrics, fh, indent=2)

    # Plots
    fig, ax = plt.subplots(figsize=(7, 4.2))
    sp_names = ["train", "validation", "test"]
    ax.bar(sp_names, [len(spatial_splits[s]) for s in sp_names], color=["#2b6cb0", "#38a169", "#dd6b20"])
    ax.set_title("Spatial Split Image Counts")
    ax.set_ylabel("Images")
    fig.tight_layout()
    fig.savefig(reports_dir / "split_distributions/spatial_split_counts.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    w_counts = [int(spatial_splits[s]["has_waste"].sum()) for s in sp_names]
    l_counts = [int(spatial_splits[s]["has_leachate"].sum()) for s in sp_names]
    x = np.arange(len(sp_names))
    ax.bar(x - 0.18, w_counts, width=0.35, label="Waste Images", color="#e53e3e")
    ax.bar(x + 0.18, l_counts, width=0.35, label="Leachate Images", color="#3182ce")
    ax.set_xticks(x)
    ax.set_xticklabels(sp_names)
    ax.set_title("Foreground Class Presence per Spatial Split")
    ax.set_ylabel("Image Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports_dir / "class_balance/spatial_foreground_counts.png", dpi=150)
    plt.close(fig)

    if not mt_pairs.empty:
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        tc = mt_pairs["registration_tier"].value_counts().sort_index()
        ax.bar(tc.index.astype(str), tc.values, color="#805ad5")
        ax.set_title("Held-Out Multitemporal Pairs by Registration Tier")
        ax.set_ylabel("Pair Count")
        fig.tight_layout()
        fig.savefig(reports_dir / "change_evaluation_review/multitemporal_tiers.png", dpi=150)
        plt.close(fig)

    # Task 16: Dataset integrity checksum manifest for GPU handoff
    checksum_targets = [
        "configs/project.yaml",
        "configs/dataset.yaml",
        "configs/geospatial.yaml",
        "configs/splits.yaml",
        "configs/preprocessing.yaml",
        "configs/training_candidates.yaml",
        "configs/evaluation.yaml",
        "requirements-audit.txt",
        "data/metadata/master_sample_manifest.parquet",
        "data/splits/spatial_train.csv",
        "data/splits/spatial_validation.csv",
        "data/splits/spatial_test.csv",
        "data/splits/temporal_known_site_train.csv",
        "data/splits/temporal_known_site_validation.csv",
        "data/splits/temporal_known_site_test.csv",
        "data/splits/temporal_unseen_site_train.csv",
        "data/splits/temporal_unseen_site_validation.csv",
        "data/splits/temporal_unseen_site_test.csv",
        "data/splits/multitemporal_test_pairs.csv",
    ]
    integrity_rows = []
    for rel in checksum_targets:
        p = workspace_root / rel
        integrity_rows.append(
            {
                "rel_path": rel,
                "size_bytes": p.stat().st_size if p.is_file() else 0,
                "sha256": compute_file_sha256(p) if p.is_file() else "",
            }
        )
    pd.DataFrame(integrity_rows).to_csv(meta_dir / "dataset_integrity_manifest.csv", index=False)

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    duration_s = time.perf_counter() - t0

    readiness = {
        "duration_seconds": round(duration_s, 2),
        "peak_traced_memory_mb": round(peak_mem_bytes / (1024 * 1024), 2),
        "total_master_rows": int(len(master_df)),
        "eligible_samples": int(len(eligible_df)),
        "excluded_samples": int(len(excluded_df)),
        "duplicate_handling": dup_summary,
        "split_leakage_audit": leakage_audit,
        "split_statistics": split_stats,
        "multitemporal_change_set": {
            "total_pairs": int(len(mt_pairs)),
            "waste_containing_pairs": int(((mt_pairs["earlier_waste_pixels"] > 0) | (mt_pairs["later_waste_pixels"] > 0)).sum()) if not mt_pairs.empty else 0,
            "tier_counts": {str(k): int(v) for k, v in mt_pairs["registration_tier"].value_counts().items()} if not mt_pairs.empty else {},
        },
        "augmentation_examples_generated": int(len(aug_paths)),
        "sampling_strategy_comparison": sampling_comp,
        "background_baseline_spatial_test": baseline_metrics["spatial_test"],
    }
    with (meta_dir / "phase3_readiness.json").open("w", encoding="utf-8") as fh:
        json.dump(readiness, fh, indent=2)

    return readiness


def main() -> None:
    res = run_phase3(WORKSPACE_ROOT)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
