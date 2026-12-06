# Phase 4E Stage 1 — Tier A Historical Waste Change Detection Pilot Report

- **Status:** **PILOT PASSED — AWAITING APPROVAL FOR TIER B**
- **Tier A Pairs Processed:** `8` (`16` images, all verified `exact_grid_aligned`, `common_valid_fraction = 1.0`)
- **Primary Independent Model:** `temporal_unseen_site_segformer_b0` (`0 / 8` pairs exposed to training or validation)
- **Secondary Diagnostic Model:** `temporal_known_site_segformer_b0` (`8 / 8` earlier images in 4D.2 training split — flagged as training-exposed, NOT independent)

## Tier A Pilot Acceptance Gates

| Gate | Verdict |
| :--- | :---: |
| `pair_audit_passed` | **PASS** |
| `tier_a_exact_count_8` | **PASS** |
| `all_tier_a_orb_displacement_le_4px` | **PASS** |
| `all_common_valid_masks_nonempty` | **PASS** |
| `primary_model_strictly_unexposed_on_all_8` | **PASS** |
| `pixel_conservation_ok_primary` | **PASS** |
| `pixel_conservation_ok_secondary` | **PASS** |
| `all_8_galleries_rendered` | **PASS** |
| `tier_b_and_c_not_yet_processed_awaiting_approval` | **PASS** |

## Segmentation & Change Agreement Summary (16 Aligned Tier A Images)

| Model | Independence Status | FG mIoU | Waste IoU | Leachate IoU | Net Change MAE (m^2) | Net Change Pearson r | Direction Match |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **4D.1 Unseen-Site SegFormer-B0** | **Independent (0 exposed)** | `0.6416` | `0.6416` | `N/A (0 support)` | `1252.45` | `0.9197` | `8/8` |
| **4D.2 Known-Site SegFormer-B0** | *Exposed (8 earlier in 4D.2 train)* | `0.6772` | `0.6772` | `N/A (0 support)` | `661.45` | `0.9765` | `7/8` |

## Per-Pair Pixel-Level Waste Change (Primary Independent 4D.1 Model)

| Pair ID | Years | Site | GT Waste A->B (Net m^2) | Pred Waste A->B (m^2) | Gain / Loss (m^2) | Pred Net (m^2) | Direction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2020_landfill_125_polygon_1_tile_0001__2023_landfill_125_polygon_1_tile_0001` | 2020->2023 | SITE_0038 | 6173.1 -> 0.0 (net `-6173.1`) | 5275.6 -> 2815.1 | +880.2 / -3340.7 | `-2460.5` | **loss** (MATCH) |
| `2020_landfill_125_polygon_1_tile_0003__2023_landfill_125_polygon_1_tile_0003` | 2020->2023 | SITE_0038 | 3080.6 -> 3131.2 (net `+50.6`) | 1752.0 -> 3275.8 | +2710.0 / -1186.2 | `+1523.8` | **gain** (MATCH) |
| `2020_landfill_125_polygon_1_tile_0004__2023_landfill_125_polygon_1_tile_0004` | 2020->2023 | SITE_0038 | 1831.8 -> 2334.5 (net `+502.7`) | 36.5 -> 2513.8 | +2484.9 / -7.7 | `+2477.2` | **gain** (MATCH) |
| `2020_landfill_131_polygon_2_tile_0009__2023_landfill_131_polygon_2_tile_0009` | 2020->2023 | SITE_0055 | 0.0 -> 2188.7 (net `+2188.7`) | 0.0 -> 2894.4 | +2894.4 / -0.0 | `+2894.4` | **gain** (MATCH) |
| `2020_landfill_131_polygon_2_tile_0013__2023_landfill_131_polygon_2_tile_0013` | 2020->2023 | SITE_0055 | 5907.6 -> 0.0 (net `-5907.6`) | 4763.5 -> 0.0 | +0.0 / -4763.5 | `-4763.5` | **loss** (MATCH) |
| `2020_landfill_131_polygon_2_tile_0014__2023_landfill_131_polygon_2_tile_0014` | 2020->2023 | SITE_0055 | 2310.3 -> 3932.7 (net `+1622.4`) | 2148.6 -> 4350.6 | +3770.5 / -1568.5 | `+2202.0` | **gain** (MATCH) |
| `2019_landfill_65_polygon_2_tile_0004__2022_landfill_65_polygon_2_tile_0004` | 2019->2022 | SITE_0097 | 0.0 -> 0.0 (net `+0.0`) | 0.0 -> 0.0 | +0.0 / -0.0 | `+0.0` | **stable** (MATCH) |
| `2019_landfill_65_polygon_2_tile_0009__2022_landfill_65_polygon_2_tile_0009` | 2019->2022 | SITE_0097 | 1005.8 -> 635.7 (net `-370.0`) | 1030.3 -> 230.3 | +100.3 / -900.2 | `-800.0` | **loss** (MATCH) |

## Scientific Notes
- Segmentation disappearance (`loss_area_m2`) indicates visual absence in the later prediction (due to capping, earthworks, revegetation, or false negatives), **not** verified physical waste removal.
- Expansion to **Tier B (`600` pairs)** and **Tier C diagnostic exclusions (`139` pairs)** is paused pending user approval.
