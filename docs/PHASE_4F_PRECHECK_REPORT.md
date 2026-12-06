# Phase 4F Preflight Artifact Audit Report

**Audit Mode:** Strictly READ-ONLY (no training, no GPU operations, no report regeneration, no artifact modifications).

## Summary of Verdicts

| Check # | Artifact / Check | Verdict | Details |
| :--- | :--- | :--- | :--- |
| 1 & 2a | `models/checkpoints/segformer_b0/best_checkpoint.pt` | **PASS** | Size: `44,861,061` bytes; loaded cleanly on CPU (`map_location='cpu'`); `epoch=10`, `best_val_score=0.5388`. |
| 1 & 2b | `models/checkpoints/unet_resnet34/best_checkpoint.pt` | **PASS** | Size: `293,555,991` bytes; loaded cleanly on CPU (`map_location='cpu'`); `epoch=2`, `best_val_score=0.4801`. |
| 1 & 2c | `models/checkpoints/temporal_known_site_segformer_b0/best_checkpoint.pt` | **PASS** | Size: `44,861,125` bytes; loaded cleanly on CPU (`map_location='cpu'`); `epoch=14`, `best_val_score=0.6129`. |
| 1 & 2d | `models/checkpoints/temporal_unseen_site_segformer_b0/best_checkpoint.pt` | **PASS** | Size: `44,861,125` bytes; loaded cleanly on CPU (`map_location='cpu'`); `epoch=9`, `best_val_score=0.5019`. |
| 3a | Phase 4E JSON reports (`reports/phase4e/*.json`) | **PASS** | All `7` JSON files parsed cleanly (`change_detection_results.json`, `change_evaluation_metrics.json`, `change_uncertainty_analysis.json`, `pair_audit.json`, `site_level_change_results.json`, `tier_a_results.json`, `tier_b_results.json`). |
| 3b | Phase 4E CSV reports (`reports/phase4e/*.csv`) | **PASS** | All `4` CSV files read cleanly (`change_detection_summary.csv`: 608x42, `pair_audit.csv`: 747x48, `per_geographic_group_change_metrics.csv`: 13x18, `tier_c_exclusions.csv`: 139x11). |
| 4 | `historical_change` Parquet files (`data/processed/historical_change/`) | **FAIL** *(1 PASS, 1 MISSING)* | `historical_change_records.parquet` (`747` rows, `21` cols) opened cleanly via PyArrow & Pandas (**PASS**). Only 1 `.parquet` file exists; the second file in that folder is `historical_change_features.geojson` (**MISSING** second `.parquet` file if two were expected). |
| 5 | Frozen dataset splits & SHA-256 integrity (`data/metadata/dataset_integrity_manifest.csv`) | **PASS** | All `19 / 19` files (7 configs, `requirements-audit.txt`, `master_sample_manifest.parquet`, and all 10 frozen split CSVs including `spatial_test.csv`) matched their recorded SHA-256 checksums. |
| 6 | Pretrained SegFormer cache (`nvidia/mit-b0`) | **FAIL** | Cache folder `models--nvidia--mit-b0` exists with `blobs/` and `snapshots/80983a413c30d36a39c20203974ae7807835e2b4/`, but `SegformerModel.from_pretrained('nvidia/mit-b0', local_files_only=True)` raised `OSError` because `refs/main` is missing from the local cache. |
| 7a | Git staged files (`git diff --cached --name-only`) | **PASS** | Nothing is currently staged for commit (`git diff --cached --name-only` is empty). `data/raw/`, `data/metadata/`, and `data/splits/` are not tracked in Git. |
| 7b | Git tracked artifacts (`git ls-files`) | **FAIL** | All `4` checkpoints (`models/checkpoints/*/best_checkpoint.pt`), `reports/phase4b–4e/`, and `data/processed/historical_change/*` are already committed/tracked in Git history (though not newly staged). |

## Notes & Recommended Pre-Phase-4F Actions
1. **SegFormer Cache (`refs/main`):** Either point offline loading to the local snapshot directory or restore `refs/main` / re-verify `nvidia/mit-b0` cache before running offline SegFormer inference in Phase 4F.
2. **Second `historical_change` Parquet:** Confirm whether `historical_change_features.geojson` is the intended companion to `historical_change_records.parquet` or if a second `.parquet` export is still needed.
3. **Git Tracking:** Note that checkpoints and Phase 4B–4E reports are already tracked in Git (`git ls-files`), while `data/raw/`, `data/metadata/`, and `data/splits/` remain untracked and excluded.
