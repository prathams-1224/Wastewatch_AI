# Phase 1 Completion Report

## Executive Summary
Phase 1 completed a full, reproducible integrity, annotation, geographic footprint, and statistical audit of the WastePNOA 2018–2023 dataset (`15,071` TIFF images and `10,698` shared PNG annotation files) in `673.11 s`.

## Key Verified Findings

### 1. Image & Annotation Integrity
- **Total TIFFs (2018–2023):** `15,071` (`15,855,245,626` bytes / ~14.77 GiB; total dataset with annotations: `15,882,702,386` bytes).
  - `2018`: 3,023 | `2019`: 987 | `2020`: 2,264 | `2021`: 4,064 | `2022`: 2,407 | `2023`: 2,326
- **Corrupt / Unreadable TIFFs:** `0`
- **All TIFFs Uniformly:** `512 x 512`, `4` bands (RGBA), `EPSG:4326`, valid affine transforms, plausible Spain bounding boxes.
- **Alpha & NoData:** All `15,071` images have an alpha band; `0` have a NoData tag; `24` images contain transparent (`alpha == 0`) pixels totaling `1,186,000` invalid pixels.
- **Shared Annotations (`annotations/annotations/`):** `10,698` PNG files (`3,566` complete triplets: `_gtFine_color.png`, `_gtFine_instanceIds.png`, `_gtFine_labelIds.png`).
  - Selected period (2018–2023): `2,055` complete triplets (`0` incomplete, `0` corrupt, `0` invalid classes, `0` missing images).
  - Out-of-scope (2013–2017): `1,511` triplets (excluded from 2018–2023 study period, not flagged as errors).
- **Image–Mask Correspondence:**
  - `valid_foreground_annotation`: `2,055`
  - `valid_background_only`: `13,016`
  - `waste_containing_images`: `1,320` | `leachate_containing_images`: `879` | `both_classes_images`: `144`

### 2. Pixel-Level Class Distribution (Valid Pixels Only)
- **Valid Pixel Denominator:** `3,949,586,224` pixels (excluding `1,186,000` transparent pixels)
- **Background (`0`):** `3,904,764,091` (`98.8651%`)
- **Leachate pond (`1`):** `21,615,902` (`0.5473%`)
- **Waste pile (`2`):** `23,206,231` (`0.5876%`)
- **Connected Components:** `4,265` waste components (median `1,292` px, p10 `210` px, p90 `12,420` px); `1,113` leachate components (median `10,646` px, p10 `2,364.8` px, p90 `46,151.2` px).

### 3. Landfill Inventory, Temporal Feasibility & Leakage Risk
- **Unique Landfill IDs:** `127` (`125` with 2 years, `2` with 1 year, `0` with 3+ years in 2018–2023).
- **Geographically Inconsistent Landfill IDs (`bbox_diagonal_km > 15 km`):** `2` (`landfill_id=16` at `34.431 km`, `landfill_id=20` at `37.217 km`). Spatial splits must group by verified physical footprint clusters, not `landfill_id` alone.
- **Temporal Key Matching:** `5,767` `(landfill_id, polygon_id, tile_id)` keys appear in 2 years; in a bounded 200-pair sample, `200/200` had positive IoU and exact grid alignment.
- **Duplicates & Spatial Overlaps:**
  - `4` exact `file_sha256` / `rgb_sha256` duplicate rows (`2018_landfill_4_polygon_1_tile_0025/0026.tif` and `2021_landfill_4_polygon_1_tile_0025/0026.tif`).
  - `4,836` same-year overlapping footprint pairs (`2` identical footprint pairs) and `18,838` cross-year overlapping footprint pairs.

## Phase 1 Independent Verdicts
| Audit Dimension | Verdict | Rationale |
| :--- | :--- | :--- |
| Image integrity | **PASS** | 15,071/15,071 TIFFs decoded cleanly; 0 corrupt files. |
| Annotation integrity | **PASS** | 3,566/3,566 triplets complete; 0 corrupt or invalid-class masks. |
| Image–mask correspondence | **PASS** | 2,055 foreground + 13,016 background-only; 0 mismatches or missing images. |
| Geographic metadata | **PASS** | All 15,071 footprints valid in `EPSG:4326` within Spain; metric spacing computed geodesically. |
| Class distribution | **PASS WITH CONDITIONS** | Severe foreground imbalance (~1.13% combined); requires focal/Tversky/weighted loss & sampling. |
| Training data availability | **PASS WITH CONDITIONS** | 15,071 usable patches (2,055 foreground); subset of full 2013–2023 dataset. |
| Geographic independence feasibility | **PASS WITH CONDITIONS** | Feasible, but requires footprint-based spatial clustering due to 4,836 same-year overlaps and 2 wide `landfill_id`s. |
| Temporal generalization feasibility | **PASS WITH CONDITIONS** | Each site has at most 2 years in 2018–2023; cross-year splits possible, not 3+ year sequences. |
| Actual multitemporal correspondence | **PASS** | 5,767 matching temporal keys; 200/200 sampled pairs verified with positive IoU and grid alignment. |
| Cloud GPU training permission | **UNVERIFIED** | Researcher-provided access terms for third-party cloud GPU upload are not verified; keep local until confirmed. |
