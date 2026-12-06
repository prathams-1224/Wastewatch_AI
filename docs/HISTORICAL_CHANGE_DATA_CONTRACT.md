# Historical Waste Change Detection Data Contract (Phase 4E)

## 1. Purpose and Scope

This data contract defines the application-ready historical multi-temporal waste change outputs exported under `data/processed/historical_change/`:

- Tabular archive: `data/processed/historical_change/historical_change_records.parquet` (`747` records — complete pair inventory across `Tier_A`, `Tier_B`, and `Tier_C`).
- Geospatial archive: `data/processed/historical_change/historical_change_features.geojson` (`747` GeoJSON `Feature` objects inside a `FeatureCollection`, `EPSG:4326` `Polygon` footprints).

All quantitative fields are derived strictly from `temporal_unseen_site_segformer_b0` (`model_checkpoint_sha256`: `b093a7f414006ee638775be86bef91a6ddf9721dd578254ce1615f7bcd477ff8`, `preprocess_sha256`: `39eb6940e4f175fe12561a3388a7e3e438df45bceaa584e806e75bcb957198a6`) under the Phase 4E registration-aware common-support protocol.

## 2. Scientific & Legal Disclaimers

1. **`legal_status` is always `"unverified"`**: Automated semantic segmentation detects *visible surface waste appearance changes* in aerial imagery. It does **not** establish legal authorization, land ownership, permit status, or illegal dumping liability.
2. **Decrease / disappearance caveat**: A `"Decrease in visible waste"` classification does **not** prove physical remediation or legal waste removal. Apparent decreases can arise from vegetative overgrowth, soil/tarp cover, illumination/shadow shifts, or model under-segmentation.
3. **Evaluation exposure caveat**: The primary model (`temporal_unseen_site_segformer_b0`) had zero exposure to any of the `747` pairs during training or validation; however, the later-year (`2021–2023`) tiles overlap the Phase 4D.1 held-out unseen-site test partition.
4. **Tier C null semantics**: Excluded `Tier_C` pairs (`139` records) never emit fabricated area or change estimates. Numeric area and change fields are strictly `null` (GeoJSON) / `NaN` (Parquet), and `change_classification` is `"Indeterminate"`.

## 3. Parquet Schema (`historical_change_records.parquet`)

| Column | Parquet Logical Type | Nullable | Description |
|---|---|---|---|
| `pair_id` | `string` | No | Unique historical pair identifier (`<earlier_sample_id>__<later_sample_id>`). |
| `site_id` | `string` | No | Physical landfill/site identifier (e.g., `SITE_0054`). |
| `leakage_group_id` | `string` | No | Spatial leakage group identifier (e.g., `LKG_0051`). |
| `earlier_year` | `int64` | No | Earlier aerial acquisition year (`2018–2020`). |
| `later_year` | `int64` | No | Later aerial acquisition year (`2021–2023`). |
| `observation_interval_years` | `int64` | No | Integer interval `later_year - earlier_year`. |
| `footprint_bbox_epsg4326` | `list<double>` (4 elements) | No | WGS84 bounding box `[min_lon, min_lat, max_lon, max_lat]`. |
| `registration_tier` | `string` | No | One of `"Tier_A"` (`8`), `"Tier_B"` (`600`), `"Tier_C"` (`139`). |
| `earlier_estimated_waste_area_m2` | `double` | Yes | Estimated visible waste area in earlier image on common support (`m^2`); `NaN`/`null` for `Tier_C`. |
| `later_estimated_waste_area_m2` | `double` | Yes | Estimated visible waste area in later image on common support (`m^2`); `NaN`/`null` for `Tier_C`. |
| `estimated_net_waste_change_m2` | `double` | Yes | `later_estimated_waste_area_m2 - earlier_estimated_waste_area_m2` (`m^2`); `NaN`/`null` for `Tier_C`. |
| `uncertainty_sensitivity_range_m2` | `list<double>` (2 elements) | Yes | Structural registration + segmentation sensitivity bounds `[low_m2, high_m2]` around net change (`±combined_3px_uncertainty_m2`); `null` for `Tier_C`. |
| `change_classification` | `string` | No | Controlled vocabulary (see Section 5). |
| `model_checkpoint_id` | `string` | No | `"temporal_unseen_site_segformer_b0"`. |
| `model_checkpoint_sha256` | `string` | No | `"b093a7f414006ee638775be86bef91a6ddf9721dd578254ce1615f7bcd477ff8"`. |
| `earlier_prediction_mask_path` | `string` | Yes | Project-relative path to cached earlier predicted class mask PNG (or `null` when excluded). |
| `later_prediction_mask_path` | `string` | Yes | Project-relative path to cached later predicted class mask PNG (or `null` when excluded). |
| `training_exposure_status` | `string` | No | `"unexposed_4d1_primary_later_in_4d1_test"`. |
| `evidence_quality_flags` | `list<string>` | No | Quality & provenance tags (e.g., `"Tier_A"`, `"Tier_B"`, `"Tier_C"`, `"exact_grid_aligned"`, `"registration_unverified_sensitivity_band_only"`, `"excluded_from_area_change"`). |
| `human_review_required` | `bool` | No | `true` when analyst review is required before operational action. |
| `legal_status` | `string` | No | Fixed `"unverified"`. |

## 4. GeoJSON Schema (`historical_change_features.geojson`)

- **Top-level object**: `{"type": "FeatureCollection", "features": [...]}` (`747` features).
- **CRS**: Standard RFC 7946 WGS84 (`EPSG:4326`, `[lon, lat]`).
- **`geometry`**: `{"type": "Polygon", "coordinates": [[[min_lon, min_lat], [max_lon, min_lat], [max_lon, max_lat], [min_lon, max_lat], [min_lon, min_lat]]]}` constructed from `footprint_bbox_epsg4326`.
- **`properties`**: Contains the exact `20` non-geometry fields listed in Section 3 (`pair_id` through `legal_status`), with `null` values serialized strictly as JSON `null` (never `NaN` literals or synthetic zeros for `Tier_C`).

## 5. Controlled Vocabularies & Classification Logic

### 5.1 `change_classification`

| Value | Count (of 747) | Trigger Condition |
|---|---|---|
| `"Increase in visible waste"` | `15` (`4` Tier A, `11` Tier B) | Eligible (`Tier_A`/`Tier_B`), common support valid, net change > `0`, and `|net_change_m2|` clears uncertainty sensitivity threshold. |
| `"Decrease in visible waste"` | `24` (`3` Tier A, `21` Tier B) | Eligible (`Tier_A`/`Tier_B`), common support valid, net change < `0`, and `|net_change_m2|` clears uncertainty sensitivity threshold. |
| `"No detectable change within the supported tolerance"` | `543` (`1` Tier A, `542` Tier B) | Eligible (`Tier_A`/`Tier_B`), common support valid, zero predicted waste in both dates or net change within tolerance without ambiguous borderline signal. |
| `"Indeterminate"` | `165` (`0` Tier A, `26` Tier B, `139` Tier C) | `Tier_C` exclusion, insufficient common valid support (`<50%`), or nonzero Tier A/B waste signal whose net change falls inside the `3 px` registration + segmentation sensitivity envelope (`|net| <= combined_3px_uncertainty`). |

### 5.2 `registration_tier` Policy

- **`Tier_A` (`8` pairs)**: Geometrically verified (`pixel_grid_aligned` / `exact_grid_aligned` with verified displacement tolerance); eligible for pixel-level waste change overlay and area change quantification.
- **`Tier_B` (`600` pairs)**: `exact_grid_aligned` with `footprint_iou == 1.0`, unverified ORB displacement or residual registration noise; excluded from naive pixel-by-pixel differencing, evaluated via common-support region totals plus morphological (`1, 3, 5 px`) boundary + softmax-margin sensitivity bands.
- **`Tier_C` (`139` pairs)**: `partial_overlap` (`101` pairs) or `exact_grid_aligned` with failed/uncertain alignment or severe distortion (`38` pairs); strictly excluded from area metrics (`null` estimates) and logged in `reports/phase4e/tier_c_exclusions.csv`.
