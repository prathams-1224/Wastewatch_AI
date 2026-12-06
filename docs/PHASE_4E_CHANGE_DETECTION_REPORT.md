# Phase 4E — Registration-Aware Historical Waste Change Detection Report

## 1. Executive Summary & Scientific Integrity Notice

Phase 4E evaluated visible surface waste change across **747 multi-temporal WastePNOA image pairs** (`2018–2020` earlier acquisitions paired with `2021–2023` later acquisitions) under a registration-aware three-tier protocol (`Tier_A`, `Tier_B`, `Tier_C`).

- **Primary Frozen Model**: Phase 4D.1 `temporal_unseen_site_segformer_b0` (`models/checkpoints/temporal_unseen_site_segformer_b0/best_checkpoint.pt`, SHA-256 `b093a7f414006ee638775be86bef91a6ddf9721dd578254ce1615f7bcd477ff8`). This model had **zero training or validation exposure** across all 747 pairs (though later-year `2021–2023` tiles overlap the Phase 4D.1 unseen-site test set, so Phase 4E is a temporal change analysis on that test population rather than a new unseen cohort).
- **Exposed Reference Model Policy**: Phase 4D.2 `temporal_known_site_segformer_b0` had training/validation overlap (`681` earlier images in 4D.2 train, `66` in 4D.2 val) and is retained strictly as an internal reference diagnostic rather than the primary evidence generator.
- **No Retraining / No Test-Set Tuning**: Model weights, preprocessing (`preprocess_sha256`: `39eb6940e4f175fe12561a3388a7e3e438df45bceaa584e806e75bcb957198a6`), and decision rules were kept frozen throughout Stage 1 and Stage 2.
- **Legal & Operational Boundary**: Detected changes reflect visual appearance changes in aerial orthophotography only. They do **not** determine legal dumping authorization, ownership, or physical removal without independent verification (`legal_status: "unverified"`).

## 2. Registration Tier Distribution & Data Audit

Across `data/metadata/multitemporal_test_pairs.csv` (`747` pairs; `69` GT waste-containing, `97` GT foreground-containing):

| Registration Tier | Count | Share | Policy Applied |
|---|---|---|---|
| **Tier_A** | `8` | `1.07%` | Verified alignment; pixel-level waste change maps + net area change & sensitivity bounds. |
| **Tier_B** | `600` | `80.32%` | Grid-aligned (`footprint_iou = 1.0`), unverified displacement; common-support region area totals + morphological (`1, 3, 5 px`) & softmax sensitivity bands (no naive pixel-difference maps). |
| **Tier_C (Excluded)** | `139` | `18.61%` | Partial overlap (`101`) or uncertain/failed registration (`38`); excluded from area quantification (`null` outputs), logged in `reports/phase4e/tier_c_exclusions.csv`. |
| **Total Eligible (`Tier_A + Tier_B`)** | **`608`** | **`81.39%`** | `30` GT waste-containing, `20` GT leachate-containing (all Tier B), `578` no-GT-waste (`560` pure background). |

## 3. Quantitative Evaluation Results

### 3.1 Summary by Subset (`reports/phase4e/change_evaluation_metrics.json`)

| Subset | Pairs | Net Change MAE (`m^2`) | RMSE (`m^2`) | Signed Bias (`m^2`) | Pearson `r` | Raw Dir Acc | Determinate (`%`) | Indeterminate (`%`) | Conditional Dir Acc (Non-Indet) |
|---|---|---|---|---|---|---|---|---|---|
| **All Eligible (`Tier_A + Tier_B`)** | `608` | `39.22` | `224.47` | `+4.68` | `0.9133` | `0.9359` | `582` (`95.72%`) | `26` (`4.28%`) | `0.9622` |
| **Tier A only** | `8` | `1,252.45` | `1,665.08` | `+1,144.97` | `0.9197` | `1.0000` (`8/8`) | `8` (`100.0%`) | `0` (`0.0%`) | `1.0000` (`8/8`) |
| **Tier B only** | `600` | `23.04` | `118.72` | `-10.52` | `0.9584` | `0.9350` | `574` (`95.67%`) | `26` (`4.33%`) | `0.9617` |
| **GT Waste-Containing (Eligible)** | `30` | `622.96` | `955.56` | `+218.21` | `0.9274` | `0.8000` | `26` (`86.67%`) | `4` (`13.33%`) | `0.8077` |
| **No-GT-Waste (`background_only`)** | `578` | `8.92` | `74.91` | `-6.40` | — | `0.9429` | `556` (`96.19%`) | `22` (`3.81%`) | `0.9694` |
| **Pure Background (No GT FG)** | `560` | `6.08` | `51.53` | `-4.54` | — | `0.9500` | `542` (`96.79%`) | `18` (`3.21%`) | `0.9723` |
| **GT Leachate-Containing (Waste MAE)** | `20` | `128.20` | `330.70` | `-98.70` | `-0.1308` | `0.7000` | `14` (`70.00%`) | `6` (`30.00%`) | `0.8571` |

*Note: In Stage 1 pilot (`8` Tier A pairs), pooled FG/Waste IoU was `0.6416` (`precision=0.8001`, `recall=0.7641`), and median GT/prediction area divergence drives the `1,252.45 m^2` net MAE.*

- **Leachate Area Summary (`20` Tier B leachate-containing pairs)**: Earlier leachate MAE = `9.22 m^2`, later leachate MAE = `15.50 m^2`, net leachate MAE = `20.80 m^2`. Notice that GT leachate presence raises waste `Indeterminate` abstention to `30.0%` (`6/20`), lifting conditional direction accuracy from `70.0%` raw to `85.71%` on determinate predictions.
- **No-GT-Waste False-Change Rate (`578` pairs)**: Raw false-change predictions occurred on `33 / 578` pairs (**`5.71%`** raw false-change rate; `0.9429` raw stability). Routing ambiguous borderline predictions to `"Indeterminate"` (`22` pairs, `3.81%`) reduces determinate false-change errors to `17 / 556` (**`3.06%`** determinate false-change rate; `0.9694` conditional stability).
- **Per-GT Direction Raw Accuracy (`608` eligible)**: `decrease = 1.0000`, `stable = 0.9429`, `increase = 0.6842`.

### 3.2 Stratification by GT Waste Size (`by_foreground_size`)

| GT Waste Size Tier | Count | Net MAE (`m^2`) | Signed Bias (`m^2`) | Pearson `r` | Raw Dir Acc | Indeterminate | Conditional Dir Acc |
|---|---|---|---|---|---|---|---|
| `size_large_>2000m2` | `14` | `941.31` | `+800.52` | `0.9552` | `1.0000` (`14/14`) | `0` (`0.0%`) | `1.0000` (`14/14`) |
| `size_medium_250_2000m2` | `11` | `342.82` | `-265.59` | `0.9609` | `0.8182` | `3` (`27.27%`) | `0.8750` |
| `size_small_<250m2` | `5` | `347.88` | `-347.88` | `-0.2588` | `0.2000` (`1/5`) | `1` (`20.0%`) | `0.0000` (`0/4`) |

**Key operational takeaway**: Direction tracking is reliable on large accumulations (`14/14`) and strong on medium piles when non-indeterminate (`87.5%`), but **fails on small waste piles (`< 250 m^2`)** where strong negative bias (`-347.88 m^2`) causes missed detections.

### 3.3 Stratification by Acquisition Transition (`by_year_transition`)

| Year Transition | Count | Net MAE (`m^2`) | Raw Dir Acc | Indeterminate | Conditional Dir Acc |
|---|---|---|---|---|---|
| `2018 -> 2021` | `106` | `66.44` | `0.9245` | `9` (`8.49%`) | `0.9588` |
| `2019 -> 2022` | `29` | `104.28` | `0.8621` | `3` (`10.34%`) | `0.8846` |
| `2020 -> 2023` | `473` | `29.13` | `0.9429` | `14` (`2.96%`) | `0.9673` |

### 3.4 Geographic Generalization & Cluster Bootstrap (`13` Leakage Groups)

Across the `13` leakage groups represented in the `608` eligible pairs (`reports/phase4e/per_geographic_group_change_metrics.csv`):
- Per-group net MAE spans `0.00 m^2` (`LKG_0022` `2` pairs, `LKG_0091` `25` pairs) and `4.49 m^2` (`LKG_0051`, `407` primarily background pairs) up to `220.86 m^2` (`LKG_0048`, `16` pairs) and `2,111.70 m^2` (`LKG_0036`, `4` Tier A/foreground pairs).
- **Cluster-bootstrap across leakage groups (`n=13`, `2,000` resamples)**: Mean group-weighted net change MAE = **`60.65 m^2`** (`95% CI [11.48, 190.87]`); mean raw direction agreement = **`0.9229`** (`95% CI [0.8547, 0.9540]`).

## 4. Uncertainty & Registration Sensitivity Analysis

1. **Undefined Empirical Calibrated Intervals**: `temporal_unseen_site_validation.csv` contains **`0` multi-temporal validation pairs**; therefore no formal empirical confidence intervals or post-hoc threshold tuning could be performed without peeking at held-out test labels.
2. **Structural Sensitivity Bounds (`reports/phase4e/change_uncertainty_analysis.json`)**: Incorporating Phase 2 median residual displacement (`2.536 px` / `0.766 m`) via binary mask morphological erosion/dilation bands plus softmax decision-margin uncertainty across all `600` Tier B pairs yields:
   - Mean `1 px` sensitivity band: `7.91 m^2`
   - Mean `3 px` sensitivity band: `22.65 m^2`
   - Mean `5 px` sensitivity band: `35.73 m^2`
   - Mean softmax segmentation margin sensitivity: `6.83 m^2`
   - Mean combined `3 px` + segmentation envelope: **`23.84 m^2`** across all Tier B pairs (`502.19 m^2` across nonzero-waste Tier B pairs).
3. **Final Decision Distribution (`747` pairs)**:
   - `Tier_A` (`8`): `4` Increase, `3` Decrease, `1` No detectable change, `0` Indeterminate.
   - `Tier_B` (`600`): `11` Increase, `21` Decrease, `542` No detectable change, `26` Indeterminate.
   - `Tier_C` (`139`): `139` Indeterminate / Excluded.

## 5. Tier C Diagnostic Exclusions (`139` Pairs)

All `139` excluded pairs are documented in `reports/phase4e/tier_c_exclusions.csv`:
- **`101` pairs (`partial_overlap` / `partial_or_resampling`)**: Footprints only partially overlap or require incompatible resampling across years; `82` are permanently limited by missing shared geographic coverage (`future_registration_improvement_possible = False`), while `19` plus `38` below (`57` total) have `future_registration_improvement_possible = True`.
- **`38` pairs (`exact_grid_aligned` / `registration_uncertain_or_failed`)**: Unverified or insufficient ORB keypoint matches (`orb_disp = nan`) or displacement exceeding tolerance (`>4 px`).
- Visual diagnostics for `8` representative exclusions are saved in `reports/phase4e/galleries/tier_c_diagnostic/`.

## 6. Bounded Overlap-Aware Site-Level UTM Mosaics

Using `geospatial/mosaicking/pilot_mosaic.py::mosaic_year_tiles_utm` on `EPSG:32630`, `5` physical sites (`SITE_0097`, `SITE_0051`, `SITE_0055`, `SITE_0066`, `SITE_0079`) were mosaicked with deterministic tile ownership and overlap conflict logging (`reports/phase4e/site_level_change_results.json`):
- **Overlap deduplication impact**: On high-overlap sites, naive tile-area summation substantially overcounts visible waste compared to bounded UTM deduplication:
  - `SITE_0097` (`1,197,873` overlap pixels, `6,199` earlier / `3,713` later conflict pixels): naive sum = `4,151.61 m^2` vs deduplicated `2,934.64 m^2` (**`1.415x`** earlier inflation).
  - `SITE_0051` (`457,833` overlap pixels, `15,255` earlier / `6,198` later conflict pixels): naive sum = `27,068.20 m^2` vs deduplicated `20,337.58 m^2` (**`1.331x`** earlier inflation).
- Therefore, tile-level reports must never be summed directly to produce site totals without UTM spatial deduplication.

## 7. Produced Deliverables

- **Metrics & Summaries**: `reports/phase4e/change_detection_results.json`, `reports/phase4e/tier_b_results.json`, `reports/phase4e/tier_c_exclusions.csv`, `reports/phase4e/change_detection_summary.csv`, `reports/phase4e/change_uncertainty_analysis.json`, `reports/phase4e/change_evaluation_metrics.json`, `reports/phase4e/per_geographic_group_change_metrics.csv`, `reports/phase4e/site_level_change_results.json`.
- **Plots (`9` Stage 2 figures under `reports/phase4e/plots/`)**: `actual_vs_predicted_change.png`, `signed_area_error_distribution.png`, `change_direction_confusion_matrix.png`, `registration_tier_comparison.png`, `indeterminate_rate.png`, `performance_by_foreground_size.png`, `performance_by_year_transition.png`, `geographic_performance.png`, `site_level_mosaic_comparison.png`.
- **Visual Galleries (`reports/phase4e/galleries/`)**: `tier_a/` (`8`), `tier_b_representative/` (`24`), `tier_b_failures/` (`12`), `tier_c_diagnostic/` (`8`).
- **Application Data Contract & Exports**: `docs/HISTORICAL_CHANGE_DATA_CONTRACT.md`, `data/processed/historical_change/historical_change_records.parquet` (`747` records), `data/processed/historical_change/historical_change_features.geojson` (`747` `EPSG:4326` Polygon features).
