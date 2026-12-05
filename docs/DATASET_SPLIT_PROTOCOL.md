# Dataset Split Protocol

## 1. Spatial Evaluation Split (`spatial_{train,validation,test}.csv`)
- **Grouping Unit:** `leakage_group_id` (`126` conservative groups).
- **Zero-Leakage Guarantee:** `0` cross-split `leakage_group_id`, `physical_site_id`, `landfill_id`, `duplicate_group_id`, or footprint overlap leaks.
- **Counts:**
  - `spatial_train.csv`: `9,768` images (`74` leakage groups, `77` physical sites, `929` waste images, `619` leachate images).
  - `spatial_validation.csv`: `2,240` images (`22` leakage groups, `24` physical sites, `202` waste images, `131` leachate images).
  - `spatial_test.csv`: `3,061` images (`30` leakage groups, `35` physical sites, `189` waste images, `129` leachate images).

## 2. Temporal Generalization Splits
> **Benchmark Note:** These are custom 2018–2023 subset evaluations, not reproductions of the full 2013–2023 WastePNOA benchmark.
- **Known-Site Temporal (`temporal_known_site_*.csv`):** Trains on 2018–2020 (`5,297` train, `976` val) and evaluates on 2021–2023 (`8,169` test) from previously observed sites. Explicitly **not** geographically independent.
- **Unseen-Site Temporal (`temporal_unseen_site_*.csv`):** Trains on 2018–2020 from `spatial_train`/`spatial_validation` (`4,298` train, `985` val) and evaluates on 2021–2023 from held-out `spatial_test` groups (`2,071` test, `30` groups) with **0** cross-split leaks.

## 3. Held-Out Multitemporal Change Set (`multitemporal_test_pairs.csv`)
- Derived strictly from `spatial_test` leakage groups (`747` pairs; `69` waste-containing pairs).
- Tiers: `Tier_A` (`8` pairs, grid-aligned + verified reliable registration), `Tier_B` (`600` pairs, grid-aligned, unverified registration), `Tier_C` (`139` pairs, partial overlap or uncertain registration).
