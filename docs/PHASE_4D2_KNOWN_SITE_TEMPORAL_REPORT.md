# Phase 4D.2 — Known-Site Temporal Generalization Report (SegFormer-B0, 2018–2020 -> 2021–2023)

**Date:** 2026-12-06  
**Phase:** 4D.2 — Known-Site Temporal Generalization (Familiar Locations Over Time)  
**Architecture:** SegFormer-B0 (`nvidia/mit-b0`, `3,714,915` parameters, revision `80983a413c30d36a39c20203974ae7807835e2b4`)  
**Hardware / Environment:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), Windows 11, Python 3.12.10, PyTorch `2.14.1+cu126`, CUDA `12.6`

---

## 1. Protocol Definition: Known-Site Temporal Generalization

Unlike Phase 4D.1 (strictly **unseen-site** temporal evaluation), Phase 4D.2 evaluates **known-site temporal generalization**: predicting **2021–2023** land-cover states at the **same geographic sites/leakage clusters** observed during **2018–2020**.
- Geographic leakage-group overlap between earlier-period (`2018–2020`) and later-period (`2021–2023`) splits is **intentional by protocol design**.
- Strict train/validation group isolation (`105` training groups vs. `19` validation groups, `0` shared groups or footprints) and strict temporal separation (`2018–2020` < `2021–2023`, `0` cross-split sample IDs, `0` duplicate TIFFs) were enforced and verified before training.
- Critically, the `8,169`-image `2021–2023` test split cleanly decomposes into:
  - **`train_observed_location` (`6,806` images across `105` clusters):** later dates of sites directly trained on in 2018–2020.
  - **`validation_only_location` (`1,363` images across `19` clusters):** later dates of sites held in 2018–2020 validation and **never used for weight updates**.

---

## 2. Split Integrity & Distribution Diagnostics (`split_audit.json`, `distribution_audit.json`)

### 2.1 Split Audit Verdict: **PASSED**
- **Frozen Checksums:** All `19 / 19` integrity manifest entries matched (`data/metadata/dataset_integrity_manifest.csv`).
- **Expected Counts Verified (`100%` match):**
  - `temporal_known_site_train.csv`: `5,297` images, `105` leakage groups (`110` sites), `508` waste images, `321` leachate images, years `2018 (2,333) / 2019 (856) / 2020 (2,108)`.
  - `temporal_known_site_validation.csv`: `976` images, `19` leakage groups (`19` sites), `85` waste images, `31` leachate images, years `2018 (689) / 2019 (131) / 2020 (156)`.
  - `temporal_known_site_test.csv`: `8,169` images, `124` leakage groups (`130` sites), `702` waste images, `502` leachate images, years `2021 (3,436) / 2022 (2,407) / 2023 (2,326)`.
- **Non-Duplication:** `0` cross-split `sample_id` overlaps, `0` cross-split `duplicate_group_id` overlaps, `0` cross-split exact TIFF SHA-256 duplicates (`18,831` spatial footprint overlaps across periods correspond exclusively to genuine multi-year repeat acquisitions).
- **Labels:** `{0, 1, 2}` on foreground PNGs and `{0, 1, 2, 255}` with alpha boundary masking.

### 2.2 Distribution Audit & Phase 4D.1 Val-vs-Test Investigation
- **Why Phase 4D.1 `2021–2023` Test (`0.667011`) Exceeded Its `2018–2020` Val (`0.501936`):** Stored Phase 4D.1 diagnostics show that Phase 4D.1 validation imagery had coarser mean pixel spacing (`0.2953 m` vs. `0.2543 m` in test), smaller foreground components (`median 7,299.5 px` vs. `9,317.5 px` in test), and lower per-year scores in 2018 (`0.3642`) and 2020 (`0.3077`), whereas 2021–2023 unseen test sites include large sharply delineated multi-tile facilities (`up to 441 tiles/site`).
- **Known-Site Split Distribution Differences (Task B):**
  - `temporal_known_site_validation` (`19` clusters) is sparse in leachate (`0.1295%` of pixels across `31` images vs. `0.5431%` in train and `0.5981%` in test), skews toward 2018 (`689 / 976` images), and has smaller foreground components (`median 5,671.0 px` vs. `8,850.0 px` train / `9,037.0 px` test).
  - Test imagery (`2021–2023`) is finer-resolution (`mean 0.2515 m` GSD vs. `0.2823 m` train) with well-balanced yearly coverage (`3,436 / 2,407 / 2,326`).

---

## 3. Pilot Validation & Fresh Full Training Summary

- **Configuration:** `configs/training/temporal_known_site_segformer_pretrained.yaml` (identical optimizer/scheduler/loss/sampler hyperparameters to Phase 4D.1; no test split referenced).
- **One-Epoch Pilot (`pilot_results.json`):** **11 / 11 acceptance gates PASSED** (`val_foreground_miou = 0.397193`, `train_loss = 0.679472`, `val_loss = 0.184903`, `max_weight_delta = 0.966609`, `checkpoint_max_abs_diff = 0.0`, `peak_allocated_vram_mib = 2306.78`).
- **Fresh Full Training (`models/checkpoints/temporal_known_site_segformer_b0/`):**
  - **Completed Epochs:** `23` (early stopping patience `8`)
  - **Best Validation Epoch:** **`14`** (zero-indexed)
  - **Training Duration:** `9,704.95 s` (~2 h 42 min; `20.45 train samples/s` at best epoch)
  - **GPU Memory:** Max peak allocated **`2,307.12 MiB`**, max peak reserved **`2,866.00 MiB`**, mean utilization `23.83%`
  - **Frozen Checkpoint SHA-256:** `f5b41ffc1d9498b1488c9bf4817617e20dea73cc9041d73f8d02aa15d3de49fe` (recorded in `data/metadata/temporal_known_site_model_selection.json` before evaluating test data)
  - **Validation Metrics at Epoch 14 (`976` images):** FG mIoU **`0.612863`**, All-Class mIoU `0.740635`, Accuracy `0.996172`, Waste IoU `0.495321` (P `0.6543`, R `0.6709`), Leachate IoU `0.730404` (P `0.9003`, R `0.7947`).

---

## 4. Independent Known-Site Temporal Test Results (`8,169` Images, 2021–2023)

Evaluated once after checkpoint freeze (`2,141,102,336` valid pixels, `352,000` ignored pixels, inference `472.53 s` at `17.29 img/s`, peak VRAM `1,429.95 MiB`):

| Metric | All-Background Baseline | Known-Site Test (`8,169` imgs) | Cluster Bootstrap Mean [95% CI] (`n=124`, 2,000 reps) |
| :--- | :---: | :---: | :---: |
| **Foreground mIoU** | `0.000000` | **`0.577180`** | `0.5770` **`[0.5285, 0.6262]`** |
| **All-Class mIoU** | `0.329364` | **`0.716242`** | `0.7161 [0.6835, 0.7492]` |
| **Overall Pixel Accuracy** | `0.988093` | **`0.994375`** | `0.9944 [0.9930, 0.9955]` |
| **Background IoU** | `0.988093` | `0.994367` | — |
| **Waste (`2`) — IoU / F1** | `0.000000` | **`0.503908`** / **`0.670132`** | IoU `[0.4341, 0.5701]`, F1 `[0.6054, 0.7262]` |
| **Waste (`2`) — Precision / Recall** | — / `0.000000` | `0.758510` / `0.600199` | P `[0.6923, 0.8090]`, R `[0.5123, 0.6829]` |
| **Leachate (`1`) — IoU / F1** | `0.000000` | **`0.650452`** / **`0.788211`** | IoU `[0.5720, 0.7202]`, F1 `[0.7278, 0.8373]` |
| **Leachate (`1`) — Precision / Recall** | — / `0.000000` | `0.954572` / `0.671230` | P `[0.9253, 0.9733]`, R `[0.5924, 0.7426]` |
| **Waste Pixel FPR / BG-Only Patch FP%** | `0.0` / `0.0%` | `0.001139` / `4.2324%` (`298 / 7,041`) | — |

### 4.1 Year-Wise Temporal Performance (`per_year_metrics.csv`)

| Year | Images (FG / Waste / Leachate) | Foreground mIoU | Waste IoU (Prec / Rec) | Leachate IoU (Prec / Rec) |
| :---: | :---: | :---: | :---: | :---: |
| **2021** | 3,436 (443 / 258 / 218) | **0.594364** | **0.543467** (`0.7256` / `0.6841`) | **0.645261** (`0.9476` / `0.6691`) |
| **2022** | 2,407 (394 / 211 / 208) | **0.561830** | **0.425393** (`0.8342` / `0.4647`) | **0.698266** (`0.9634` / `0.7173`) |
| **2023** | 2,326 (291 / 233 / 76) | **0.538164** | **0.557102** (`0.7337` / `0.6983`) | **0.519225** (`0.9475` / `0.5346`) |

Performance declines modestly with increasing temporal horizon (`0.5944 -> 0.5618 -> 0.5382` FG mIoU from +1 to +3 years after 2020), driven largely by lower recall on newer 2022 waste faces and 2023 leachate ponds while precision stays high (`0.73–0.96`).

### 4.2 Training-History Category Comparison (`per_training_history_metrics.csv`) — Key Finding

| Test Subset | Groups | Images (FG / Waste / Leachate) | FG mIoU | 95% Bootstrap CI | Waste IoU (P / R) | Leachate IoU (P / R) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train_observed_location`** | 105 | 6,806 (1,000 / 613 / 455) | **`0.589757`** | `[0.5367, 0.6376]` | **0.518858** (`0.7886` / `0.6027`) | **0.660657** (`0.9593` / `0.6797`) |
| **`validation_only_location`** | 19 | 1,363 (128 / 89 / 47) | **`0.455214`** | `[0.2838, 0.6794]` | **0.395353** (`0.5560` / `0.5777`) | **0.515074** (`0.8806` / `0.5538`) |

- **Critical Insight:** Locations seen during 2018–2020 training generalize substantially better to 2021–2023 (`0.5898` FG mIoU) than the 19 held-out validation locations that were **never trained on** (`0.4552`, a **-0.1345 FG mIoU drop** with wide cluster CI `[0.2838, 0.6794]`). Site-specific visual familiarity boosts future precision (`0.7886` vs `0.5560` waste precision), whereas generalizing forward to uncalibrated locations remains harder when training sites lack full cross-site diversity.

### 4.3 Component Size & Geographic Spread (`per_component_size_metrics.csv`, `per_geographic_group_metrics.csv`)
- **Component Size:** `large_>5000px` (`725` imgs): `0.615769` FG mIoU (`waste_iou = 0.5657`, `leachate_iou = 0.6658`); `medium_500_5000px` (`376` imgs): `0.483647`; `small_<500px` (`27` imgs): `0.005921`.
- **Geographic Groups:** Across `105` foreground-bearing clusters (`124` total), median group FG mIoU is `0.582062` (range `0.0000` to `0.905880`).

---

## 5. Comparison Between Temporal Protocols (`reports/phase4d/temporal_comparison.json`)

| Protocol / Experiment | Train (18–20) | Val (18–20) | Test (21–23) | Val FG mIoU | Test FG mIoU [95% CI] | Test Waste IoU | Test Leachate IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 4D.1 — Unseen-Site Temporal** | 4,298 (`74` grp) | 985 (`22` grp) | 2,071 (`30` grp) | `0.501936` | **`0.667011`** `[0.5685, 0.7428]` | `0.576484` | `0.757537` |
| **Phase 4D.2 — Known-Site Temporal** | 5,297 (`105` grp) | 976 (`19` grp) | 8,169 (`124` grp) | **`0.612863`** | **`0.577180`** `[0.5285, 0.6262]` | `0.503908` | `0.650452` |

- **Why These Numbers Are NOT Directly Comparable as One Controlled Model Test:** Phase 4D.1 evaluates only the `30` held-out `spatial_test` clusters (`2,071` images), whereas Phase 4D.2 evaluates `4x` more test data (`8,169` images across all `124` early-seen clusters) containing more small/medium deposits (`27` `<500px` + `376` `500-5000px` vs. `7` + `74` in Phase 4D.1) and dynamic landfill reshaping between 2018–2020 and 2021–2023. Notably, Phase 4D.2 reveals realistic site-evolution recall loss (`0.6002` waste recall, `0.6712` leachate recall) over multi-year landfill operational shifts across 124 real facilities.

---

## 6. Scientific Limitations & Deliverable Index
- **Limitations:** Validation-only sites drop `-0.1345` FG mIoU compared to train-observed sites; small waste components (`<500 px`, `27` images) fail (`0.0059` IoU); recall drops across 2021–2023 (`0.5944 -> 0.5382`) as active landfills expand, cap cells, or shift soil cover; visual segmentation does not prove illegal dumping or legal noncompliance.
- **Deliverables:** `configs/training/temporal_known_site_segformer_pretrained.yaml`, `ml/scripts/run_phase4d2_temporal_known_site.py`, `data/metadata/temporal_known_site_model_selection.json`, `reports/phase4d/temporal_known_site/` (`split_audit.json`, `distribution_audit.json`, `pilot_results.json`, `training_results.json`, `test_metrics.json`, `confidence_intervals.json`, `per_*.csv`, `per_image_metrics.parquet`, `plots/`, `galleries/` [`21` 5-panel PNGs]), `reports/phase4d/temporal_comparison.json`, `tests/test_phase4d2_known_site.py`.
