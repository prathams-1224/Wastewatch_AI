# Phase 4D.1 — Temporal Generalization Report (SegFormer-B0, Unseen Sites 2018–2020 -> 2021–2023)

**Date:** 2026-12-06  
**Phase:** 4D.1 — Temporal Generalization Training & Independent Unseen-Site Evaluation  
**Architecture:** SegFormer-B0 (`nvidia/mit-b0`, `3,714,915` parameters, revision `80983a413c30d36a39c20203974ae7807835e2b4`)  
**Hardware / Environment:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, `8187.5 MiB`), Windows 11, Python 3.12.10, PyTorch `2.14.1+cu126`, CUDA `12.6`

---

## 1. Experimental Objective & Protocol

This experiment tests whether a fresh SegFormer-B0 segmentation model trained **exclusively on 2018–2020 orthophoto imagery** generalizes forward to **2021–2023 imagery** captured at **geographically unseen landfill/dumping sites**:

- **No future imagery used during training or model selection:** `temporal_unseen_site_train.csv` and `temporal_unseen_site_validation.csv` contain strictly `2018–2020` acquisitions.
- **No site/cluster overlap across splits:** `temporal_unseen_site_test.csv` shares zero leakage groups, physical sites, landfill IDs, duplicate groups, or spatial footprints with train or validation.
- **Fresh initialization:** Full training began from fresh `nvidia/mit-b0` pretrained weights (`seed = 42`), **not** resumed from the one-epoch pilot or from Phase 4C.3 spatial checkpoints.
- **Validation-only checkpoint freeze:** Best checkpoint selection used `val_foreground_miou` exclusively and was frozen in `data/metadata/temporal_model_selection.json` prior to evaluating `temporal_unseen_site_test.csv` once.

---

## 2. Task A — Temporal Split Integrity Audit

Executed prior to any training via `ml/scripts/run_phase4d1_temporal_unseen_site.py` and logged in `reports/phase4d/temporal_unseen_site/split_audit.json` and `reports/phase4d/temporal_unseen_site/SPLIT_AUDIT_REPORT.md`:

| Split | Images | Leakage Groups | Physical Sites | Waste Images | Leachate Images | Foreground Images | Years | Expected Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `temporal_unseen_site_train` | 4,298 | 74 | 77 | 429 | 265 | 637 | 2018 (`2,386`), 2019 (`656`), 2020 (`1,256`) | **PASS** |
| `temporal_unseen_site_validation` | 985 | 22 | 24 | 100 | 57 | 152 | 2018 (`288`), 2019 (`289`), 2020 (`408`) | **PASS** |
| `temporal_unseen_site_test` | 2,071 | 30 | 35 | 125 | 99 | 214 | 2021 (`1,338`), 2022 (`78`), 2023 (`655`) | **PASS** |

All **10 mandatory integrity checks passed**:
1. Frozen manifest checksums (`19 / 19` entries in `data/metadata/dataset_integrity_manifest.csv` verified).
2. `sample_id` uniqueness within every split and `0` cross-split sample overlaps.
3. `0` cross-split `leakage_group_id` overlaps.
4. `0` cross-split `physical_site_id` overlaps.
5. `0` cross-split `landfill_id` overlaps.
6. `0` cross-split `duplicate_group_id` overlaps.
7. `0` geographic polygon footprint overlaps (`STRtree` check).
8. Strict acquisition-year bounds (`{2018, 2019, 2020}` vs. `{2021, 2022, 2023}`).
9. `0` missing image or annotation files.
10. Mask class validity confirmed (`{0, 1, 2}` on raw foreground PNGs; `{0, 1, 2, 255}` with alpha boundary ignore masking).

---

## 3. Pilot Validation & Full Training Summary (2018–2020)

### 3.1 Configuration (`configs/training/temporal_unseen_site_segformer_pretrained.yaml`)
Preserved recommended Phase 4C.3 SegFormer hyperparameters with temporal train/validation manifests only (`test` intentionally absent from training config):
- `encoder_lr = 6e-5`, `decoder_lr = 3e-4`, `AdamW (weight_decay = 0.01)`, `cosine_with_warmup (warmup_ratio = 0.05)`
- Loss: `ce_plus_foreground_dice (0.5 CE + 0.5 FG Dice, ignore_index = 255)`
- Sampling: `fg_40_bg_60`, `batch_size = 8`, `grad_accum_steps = 2` (effective batch 16), FP16 AMP, `max_epochs = 40`, `patience = 8`, `seed = 42`

### 3.2 One-Epoch Pilot Acceptance (`reports/phase4d/temporal_unseen_site/pilot_results.json`)
- **All 12 / 12 gates PASSED** (`val_foreground_miou = 0.334525`, `train_loss = 0.712214`, `val_loss = 0.243663`, `max_weight_delta = 0.974688`, `checkpoint_max_abs_diff = 0.0`, `peak_allocated_vram_mib = 2306.78`, `peak_reserved_vram_mib = 2812.0`).

### 3.3 Fresh Full Temporal Training (`models/checkpoints/temporal_unseen_site_segformer_b0/`)
- **Completed Epochs:** `18` (early stopping triggered after patience `8`)
- **Best Validation Epoch (zero-indexed):** `9`
- **Total Training Duration:** `7,087.43 s` (~1 h 58 min)
- **Peak GPU Memory:** `2,307.12 MiB` allocated / `2,868.00 MiB` reserved (mean GPU utilization `10.28%`, CPU-bound raster I/O at `num_workers = 0`)
- **Best Checkpoint SHA-256:** `b093a7f414006ee638775be86bef91a6ddf9721dd578254ce1615f7bcd477ff8`

**Validation Metrics at Frozen Best Epoch 9 (`data/splits/temporal_unseen_site_validation.csv`, 985 images):**
- **Validation Foreground mIoU:** **`0.501936`**
- **Validation All-Class mIoU:** `0.665117` | **Overall Pixel Accuracy:** `0.991554` | **Val Loss:** `0.116492`
- **Validation Waste (`2`):** IoU `0.407139`, F1 `0.578677`, Precision `0.740242`, Recall `0.475002`
- **Validation Leachate (`1`):** IoU `0.596732`, F1 `0.747442`, Precision `0.619027`, Recall `0.943081`

---

## 4. Independent Temporal Unseen-Site Test Evaluation (2021–2023)

Evaluated **once** after checkpoint freeze on `data/splits/temporal_unseen_site_test.csv` (`2,071` images, `542,900,224` valid pixels, `0` ignored pixels, inference time `277.92 s`, peak VRAM `1,429.95 MiB` allocated / `1,556.00 MiB` reserved):

### 4.1 Overall & Per-Class Performance vs. All-Background Baseline

| Metric | All-Background Baseline | Temporal SegFormer-B0 (2021–2023 Test) | Group Bootstrap Mean [95% CI] (`n=30`, 2,000 reps) |
| :--- | :---: | :---: | :---: |
| **Foreground mIoU** | `0.000000` | **`0.667011`** | `0.6606` **`[0.5685, 0.7428]`** |
| **All-Class mIoU** | `0.330290` | **`0.776907`** | `0.7726 [0.7106, 0.8276]` |
| **Overall Pixel Accuracy** | `0.990871` | **`0.996703`** | `0.9967 [0.9958, 0.9976]` |
| **Background IoU** | `0.990871` | `0.996701` | — |
| **Waste IoU** | `0.000000` | **`0.576484`** | `0.5658 [0.4348, 0.6962]` |
| **Waste F1 (Dice)** | `0.000000` | **`0.731354`** | `0.7198 [0.6060, 0.8209]` |
| **Waste Precision / Recall** | — / `0.000000` | `0.740073` / `0.722838` | P `[0.5831, 0.8370]`, R `[0.5951, 0.8285]` |
| **Leachate IoU** | `0.000000` | **`0.757537`** | `0.7554 [0.6224, 0.8815]` |
| **Leachate F1 (Dice)** | `0.000000` | **`0.862044`** | `0.8591 [0.7672, 0.9370]` |
| **Leachate Precision / Recall** | — / `0.000000` | `0.925259` / `0.806915` | P `[0.8557, 0.9683]`, R `[0.6518, 0.9216]` |

### 4.2 Confusion Matrix & False-Positive Metrics
- **Pixel Confusion (`[GT BG, GT Leachate, GT Waste]` x `[Pred BG, Pred Leachate, Pred Waste]`):**
  - `GT Background`: TP `537,271,985`, FP-as-Leachate `198,535`, FP-as-Waste `473,634` (`background_fpr = 0.001250`)
  - `GT Leachate`: FN-as-BG `576,796`, TP `2,457,759`, Confused-as-Waste `11,316`
  - `GT Waste`: FN-as-BG `529,434`, Confused-as-Leachate **`0`**, TP `1,380,765`
- **Waste Pixel False-Positive Rate:** `0.000896` (`484,950` FP waste pixels out of `540,990,025` non-waste pixels).
- **Background-Only Patch False Alarms (`1,857` patches in `temporal_unseen_site_test`):** `55` patches (`2.9618%`) contained >= 1 false-positive waste pixel; `27` contained false-positive leachate.

---

## 5. Year-Wise & Geographic Generalization Analysis

### 5.1 Acquisition Year Breakdown (`2021–2023`, `reports/phase4d/temporal_unseen_site/per_year_metrics.csv`)

| Year | Images (FG / Waste / Leachate) | Foreground mIoU | Waste IoU (Prec / Rec) | Leachate IoU (Prec / Rec) |
| :---: | :---: | :---: | :---: | :---: |
| **2021** | 1,338 (142 / 66 / 84) | **0.638611** | **0.516870** (`0.7155` / `0.6506`) | **0.760352** (`0.9369` / `0.8014`) |
| **2022** | 78 (14 / 10 / 6) | **0.644531** | **0.568497** (`0.9298` / `0.5940`) | **0.720564** (`0.9070` / `0.7780`) |
| **2023** | 655 (58 / 49 / 9) | **0.697298** | **0.653053** (`0.7586` / `0.8244`) | **0.741544** (`0.8416` / `0.8618`) |

**Key Finding:** Despite never seeing imagery after **2020** or any test site during training, SegFormer-B0 exhibits **no temporal degradation across 2021 -> 2022 -> 2023**; in fact, foreground mIoU increases from `0.6386` in 2021 to `0.6973` in 2023 (driven by strong `0.6531` Waste IoU on `49` waste-containing 2023 patches).

### 5.2 Geographic Generalization (`30` Unseen Leakage Groups / `35` Sites)
- Across `29` unseen leakage groups containing foreground pixels (`LKG_0066` has 0 foreground pixels in 2021–2023):
  - **Median group FG mIoU:** **`0.578673`**
  - **Range:** **`0.0000`** (`LKG_0005`, `LKG_0019`, `LKG_0071`, `LKG_0073`) to **`0.897663`** (`LKG_0069`) and **`0.825489`** (`LKG_0116`)
  - Large multi-tile facilities generalize well: `LKG_0051` (`441` imgs: `0.7632`), `LKG_0107` (`181` imgs: `0.7032`), `LKG_0096` (`602` imgs: `0.6322`), `LKG_0091` (`331` imgs: `0.5787`).
  - Conversely, isolated sparse-waste groups with small or weathered deposits (`LKG_0005`, `LKG_0019`, `LKG_0071`, `LKG_0073`, `LKG_0009`: `0.0198`) remain challenging on completely unseen sites.

---

## 6. Contextual Reference vs. Phase 4C Spatial Experiment (Non-Controlled)

| Experiment | Training Years | Val Split / Size | Val FG mIoU | Test Split / Size | Test FG mIoU | Test Waste IoU | Test Leachate IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 4C.3/4C.5 Spatial SegFormer-B0** | 2018–2023 (`9,768` imgs) | `spatial_validation` (`2,240`) | `0.538772` | `spatial_test` (`3,061`) | `0.668216` | `0.544010` | `0.792422` |
| **Phase 4D.1 Temporal SegFormer-B0** | **2018–2020 only (`4,298` imgs)** | `temporal_unseen_site_validation` (`985`) | **`0.501936`** | `temporal_unseen_site_test` (`2,071`, **2021–2023 only**) | **`0.667011`** | **`0.576484`** | **`0.757537`** |

*Scientific Caveat:* These two test scores are **separate experimental measurements, not a controlled head-to-head comparison**, because `temporal_unseen_site_test.csv` (`2,071` post-2020 images) is a strict subset of `spatial_test.csv` (`3,061` all-year images) and the temporal model was trained on `4,298` pre-2021 images vs. `9,768` all-year images. Remarkably, training solely on 2018–2020 imagery achieves nearly identical unseen-site foreground performance on 2021–2023 (`0.6670` vs `0.6682`).

---

## 7. Remaining Scientific Limitations & Restrictions

1. **Sparse/Small-Deposit Blind Spots:** Four unseen-site test groups (`LKG_0005`, `LKG_0019`, `LKG_0071`, `LKG_0073`) yielded `0.0` foreground IoU, confirming missed detections on small, fragmented, or bare-soil-blended waste piles.
2. **2022 Small Sample Size:** Only `78` images (`10` waste, `6` leachate) exist in 2022 within `temporal_unseen_site_test.csv`, widening per-year variance in 2022.
3. **2020 Validation Shift:** `temporal_unseen_site_validation.csv` (2018–2020) scored lower (`0.501936`) than the `2021–2023` unseen-site test set (`0.667011`), reflecting harder 2018–2020 validation clusters and higher image quality/contrast in later PNOA surveys.
4. **No Legal/Regulatory Attribution:** Semantic segmentation detects surface visual signatures consistent with waste and leachate; it does **not** establish illegality, permitting status, or regulatory noncompliance without independent site verification.
5. **Single-Architecture Temporal Evaluation:** Only SegFormer-B0 was trained temporally in Phase 4D.1; comparative U-Net temporal runs, known-site adaptation, and multitemporal change modeling remain out of scope for this phase.

---

## 8. Artifact Index

- Configuration: `configs/training/temporal_unseen_site_segformer_pretrained.yaml`
- Pipeline Script: `ml/scripts/run_phase4d1_temporal_unseen_site.py`
- Automated Tests: `tests/test_phase4d_temporal.py`
- Frozen Checkpoint & Logs: `models/checkpoints/temporal_unseen_site_segformer_b0/`
- Frozen Selection Metadata: `data/metadata/temporal_model_selection.json`
- Audit & Metrics JSON/CSVs: `reports/phase4d/temporal_unseen_site/` (`split_audit.json`, `SPLIT_AUDIT_REPORT.md`, `pilot_results.json`, `training_results.json`, `test_metrics.json`, `confidence_intervals.json`, `per_year_metrics.csv`, `per_geographic_group_metrics.csv`, `per_physical_site_metrics.csv`, `per_image_metrics.parquet`, `gallery_manifest.json`)
- Plots (`10` PNGs): `reports/phase4d/temporal_unseen_site/plots/`
- 5-Panel Galleries (`21` PNGs across all 7 categories): `reports/phase4d/temporal_unseen_site/galleries/`
