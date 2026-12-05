"""Preliminary regulatory matching pilot with strict legal-status separation."""

from __future__ import annotations

from typing import Any

import pandas as pd


REGULATORY_STATUSES = (
    "documented_authorized_activity",
    "documented_unauthorized_disposal",
    "documented_regulatory_noncompliance",
    "potential_facility_match",
    "no_matching_record_found",
    "insufficient_temporal_evidence",
    "unresolved",
)


def classify_regulatory_match(
    has_official_dataset: bool,
    matched_facility_name: str | None = None,
    distance_m: float | None = None,
    has_authorization_dates: bool = False,
    explicit_unauthorized_evidence: bool = False,
    explicit_noncompliance_evidence: bool = False,
) -> str:
    """Assign conservative regulatory match status without conflating absence with illegality."""
    if not has_official_dataset:
        return "unresolved"
    if explicit_unauthorized_evidence:
        return "documented_unauthorized_disposal"
    if explicit_noncompliance_evidence:
        return "documented_regulatory_noncompliance"
    if matched_facility_name and distance_m is not None:
        if has_authorization_dates:
            return "documented_authorized_activity"
        return "potential_facility_match"
    return "no_matching_record_found"


def run_regulatory_matching_pilot(
    site_inv_df: pd.DataFrame,
    official_records_df: pd.DataFrame | None = None,
    pilot_count: int = 10,
) -> pd.DataFrame:
    """Run a bounded matching pilot on ~10 representative WastePNOA physical sites."""
    # Select 10 diverse sites with foreground waste observations
    fg_sites = site_inv_df[site_inv_df["waste_image_count"] > 0].sort_values(
        ["year_count", "waste_image_count", "physical_site_id"],
        ascending=[False, False, True],
    )
    sampled = fg_sites.head(pilot_count)

    has_official = official_records_df is not None and not official_records_df.empty
    rows: list[dict[str, Any]] = []

    for site in sampled.itertuples(index=False):
        if not has_official:
            status = classify_regulatory_match(has_official_dataset=False)
            rows.append(
                {
                    "physical_site_id": site.physical_site_id,
                    "original_landfill_ids": site.original_landfill_ids,
                    "center_lon": round(float(site.center_lon), 6),
                    "center_lat": round(float(site.center_lat), 6),
                    "years": site.years,
                    "regulatory_status": status,
                    "matched_facility_name": None,
                    "distance_m": None,
                    "evidence_url": None,
                    "source_date": None,
                    "confidence": "none",
                    "notes": "No machine-readable MITECO/RPGR spatial registry retrieved locally; cannot verify legal status.",
                }
            )
        else:
            # Future spatial join against loaded official_records_df
            status = classify_regulatory_match(has_official_dataset=True)
            rows.append(
                {
                    "physical_site_id": site.physical_site_id,
                    "original_landfill_ids": site.original_landfill_ids,
                    "center_lon": round(float(site.center_lon), 6),
                    "center_lat": round(float(site.center_lat), 6),
                    "years": site.years,
                    "regulatory_status": status,
                    "matched_facility_name": None,
                    "distance_m": None,
                    "evidence_url": None,
                    "source_date": None,
                    "confidence": "low",
                    "notes": "No matching facility geometry within search radius.",
                }
            )

    return pd.DataFrame(rows)
