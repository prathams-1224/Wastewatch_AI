# Phase 4D.1 Temporal Split Integrity Audit Report

- **Overall Verdict:** **PASSED**
- **Expected Counts Matched:** `True`
- **Manifest Checksums Verified:** `19` entries, `0` failures
- **Cross-Split Leakage / Footprint Overlaps:** `0`
- **Mask Classes Seen:** raw PNGs `[0, 1, 2]`, loaded with alpha ignore `[0, 1, 2, 255]`

## Mandatory Check Summary

| Check | Status |
| :--- | :---: |
| `1_frozen_split_checksums` | **PASS** |
| `2_sample_id_uniqueness` | **PASS** |
| `3_leakage_group_independence` | **PASS** |
| `4_physical_site_independence` | **PASS** |
| `5_landfill_id_independence` | **PASS** |
| `6_duplicate_group_independence` | **PASS** |
| `7_geographic_footprint_leakage_free` | **PASS** |
| `8_acquisition_year_restrictions` | **PASS** |
| `9_all_files_exist` | **PASS** |
| `10_annotation_classes_preserved` | **PASS** |

## Verified Split Statistics

| Split | Images | Leakage Groups | Physical Sites | Waste Imgs | Leachate Imgs | FG Imgs | Years |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | 4,298 | 74 | 77 | 429 | 265 | 637 | 2018, 2019, 2020 |
| `validation` | 985 | 22 | 24 | 100 | 57 | 152 | 2018, 2019, 2020 |
| `test` | 2,071 | 30 | 35 | 125 | 99 | 214 | 2021, 2022, 2023 |
