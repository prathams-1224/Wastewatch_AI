"""Leakage-free spatial, temporal, and multitemporal split construction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def build_spatial_split(
    eligible_df: pd.DataFrame,
    seed: int = 42,
    target_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    n_trials: int = 64,
) -> dict[str, pd.DataFrame]:
    """Deterministically assign leakage_group_ids to train/validation/test balancing sites, classes, and years."""
    grp_agg = (
        eligible_df.groupby("leakage_group_id")
        .agg(
            n_images=("sample_id", "count"),
            n_sites=("physical_site_id", "nunique"),
            n_waste_imgs=("has_waste", "sum"),
            n_leachate_imgs=("has_leachate", "sum"),
            waste_px=("waste_pixel_count", "sum"),
            leachate_px=("leachate_pixel_count", "sum"),
            n_years=("acquisition_year", "nunique"),
        )
        .reset_index()
    )

    totals = {
        "n_images": max(1.0, float(grp_agg["n_images"].sum())),
        "n_waste_imgs": max(1.0, float(grp_agg["n_waste_imgs"].sum())),
        "n_leachate_imgs": max(1.0, float(grp_agg["n_leachate_imgs"].sum())),
        "waste_px": max(1.0, float(grp_agg["waste_px"].sum())),
        "leachate_px": max(1.0, float(grp_agg["leachate_px"].sum())),
    }

    split_names = ("train", "validation", "test")
    best_score = float("inf")
    best_assign: dict[str, str] = {}

    rows = grp_agg.to_dict("records")
    for trial in range(n_trials):
        rng = np.random.default_rng(seed + trial)
        order = rng.permutation(len(rows))
        # Sort roughly by waste_px descending with stochastic tie-breaking
        ordered_rows = sorted(
            [rows[i] for i in order],
            key=lambda r: (r["n_waste_imgs"] > 0, r["waste_px"] + r["leachate_px"]),
            reverse=True,
        )

        acc = {s: {k: 0.0 for k in totals} for s in split_names}
        assign: dict[str, str] = {}

        for r in ordered_rows:
            best_s = split_names[0]
            best_delta = float("inf")
            for s_idx, s in enumerate(split_names):
                target_r = target_ratios[s_idx]
                err = 0.0
                for k, tot in totals.items():
                    old_frac = acc[s][k] / tot
                    new_frac = (acc[s][k] + float(r[k])) / tot
                    weight = 2.0 if k in ("n_waste_imgs", "n_leachate_imgs") else 1.0
                    err += weight * (abs(new_frac - target_r) - abs(old_frac - target_r))
                if err < best_delta:
                    best_delta = err
                    best_s = s
            assign[r["leakage_group_id"]] = best_s
            for k in totals:
                acc[best_s][k] += float(r[k])

        # Evaluate overall max relative deviation across splits
        score = 0.0
        for s_idx, s in enumerate(split_names):
            tr = target_ratios[s_idx]
            for k, tot in totals.items():
                score += abs(acc[s][k] / tot - tr)
        if score < best_score:
            best_score = score
            best_assign = assign

    df_out = eligible_df.copy()
    df_out["spatial_split"] = df_out["leakage_group_id"].map(best_assign)
    return {
        "train": df_out[df_out["spatial_split"] == "train"].reset_index(drop=True),
        "validation": df_out[df_out["spatial_split"] == "validation"].reset_index(drop=True),
        "test": df_out[df_out["spatial_split"] == "test"].reset_index(drop=True),
    }


def build_temporal_splits(
    eligible_df: pd.DataFrame,
    spatial_splits: dict[str, pd.DataFrame],
    earlier_years: tuple[int, ...] = (2018, 2019, 2020),
    later_years: tuple[int, ...] = (2021, 2022, 2023),
    val_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Build Known-Site and Unseen-Site temporal generalization splits."""
    rng = np.random.default_rng(seed)

    # A. Known-Site Temporal: earlier years for train/val, later years from those same groups for test
    earlier_df = eligible_df[eligible_df["acquisition_year"].isin(earlier_years)].copy()
    later_df = eligible_df[eligible_df["acquisition_year"].isin(later_years)].copy()

    earlier_groups = sorted(earlier_df["leakage_group_id"].unique().tolist())
    perm = rng.permutation(len(earlier_groups))
    n_val = max(1, int(round(len(earlier_groups) * val_fraction)))
    val_groups = {earlier_groups[i] for i in perm[:n_val]}
    train_groups = {earlier_groups[i] for i in perm[n_val:]}

    ks_train = earlier_df[earlier_df["leakage_group_id"].isin(train_groups)].reset_index(drop=True)
    ks_val = earlier_df[earlier_df["leakage_group_id"].isin(val_groups)].reset_index(drop=True)
    # Only later observations of sites seen in earlier period
    ks_test = later_df[later_df["leakage_group_id"].isin(set(earlier_groups))].reset_index(drop=True)

    # B. Unseen-Site Temporal: train/val from earlier years of spatial_train/val; test from later years of spatial_test
    st_train_groups = set(spatial_splits["train"]["leakage_group_id"].unique())
    st_val_groups = set(spatial_splits["validation"]["leakage_group_id"].unique())
    st_test_groups = set(spatial_splits["test"]["leakage_group_id"].unique())

    us_train = earlier_df[earlier_df["leakage_group_id"].isin(st_train_groups)].reset_index(drop=True)
    us_val = earlier_df[earlier_df["leakage_group_id"].isin(st_val_groups)].reset_index(drop=True)
    us_test = later_df[later_df["leakage_group_id"].isin(st_test_groups)].reset_index(drop=True)

    return {
        "known_site": {"train": ks_train, "validation": ks_val, "test": ks_test},
        "unseen_site": {"train": us_train, "validation": us_val, "test": us_test},
    }


def build_multitemporal_change_set(
    spatial_test_df: pd.DataFrame,
    temporal_pair_df: pd.DataFrame,
    registration_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create held-out multitemporal change evaluation manifest from spatial_test leakage groups."""
    test_groups = set(spatial_test_df["leakage_group_id"].unique())
    eligible_ids = set(spatial_test_df["sample_id"].unique())

    sub = temporal_pair_df[
        temporal_pair_df["leakage_group_id"].isin(test_groups)
        & temporal_pair_df["earlier_prefix"].isin(eligible_ids)
        & temporal_pair_df["later_prefix"].isin(eligible_ids)
        & (~temporal_pair_df["pair_classification"].isin(["geographically_inconsistent", "suspected_reused_imagery", "invalid_or_unresolved"]))
    ].copy()

    reg_map: dict[str, dict[str, Any]] = {}
    if not registration_df.empty:
        for r in registration_df.itertuples(index=False):
            reg_map[str(r.pair_id)] = {
                "reliable": bool(r.reliable),
                "displacement_px": float(r.displacement_px) if pd.notna(r.displacement_px) else None,
            }

    tiers: list[str] = []
    reg_statuses: list[str] = []
    for r in sub.itertuples(index=False):
        if r.pair_classification != "exact_grid_aligned":
            tiers.append("Tier_C")
            reg_statuses.append("partial_or_resampling")
            continue
        reg_info = reg_map.get(str(r.pair_id))
        if reg_info is None:
            tiers.append("Tier_B")
            reg_statuses.append("unverified")
        elif reg_info["reliable"] and (reg_info["displacement_px"] is not None and reg_info["displacement_px"] <= 4.0):
            tiers.append("Tier_A")
            reg_statuses.append("verified_reliable")
        else:
            tiers.append("Tier_C")
            reg_statuses.append("registration_uncertain_or_failed")

    sub["registration_tier"] = tiers
    sub["registration_verification_status"] = reg_statuses
    return sub.reset_index(drop=True)
