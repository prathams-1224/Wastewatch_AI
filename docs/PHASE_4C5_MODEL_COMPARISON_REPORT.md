# Phase 4C.5 — Model Comparison and Independent Spatial Evaluation Report

**Date:** 2026-12-06  
**Phase:** 4C.5 (Independent Spatial Test Evaluation & Pre-Temporal Freeze)  
**Hardware / Environment:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), Windows 11, Python 3.12.10, PyTorch `2.14.1+cu126`, CUDA `12.6`

---

## 1. Executive Summary & Pre-Evaluation Model Selection

Prior to accessing or running inference on `data/splits/spatial_test.csv`, primary model selection was frozen in `data/metadata/model_selection.json` strictly on Phase 4C.3 / 4C.4 validation metrics (`data/splits/spatial_validation.csv`):

| Role | Architecture | Parameters | Best Epoch | Val FG mIoU | Val Waste IoU | Val Leachate IoU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Primary Selected Model** | **SegFormer-B0** (`nvidia/mit-b0`) | 3,714,915 | 10 / 19 | **0.538772** | **0.464766** | 0.612778 |
| **Comparative Baseline** | **U-Net ResNet34** (`smp-hub/resnet34.imagenet`) | 24,436,659 | 2 / 11 | 0.480057 | 0.323767 | **0.636346** |

- **Independent Spatial Test Result:** On the held-out `spatial_test.csv` split (**3,061 images**, **30 independent leakage groups**, **35 physical sites**, **802,422,784 valid pixels**), **SegFormer-B0 achieved 0.668216 foreground mIoU** (+0.064189 over U-Net ResNet34's 0.604027), outperforming U-Net on both **Waste IoU (0.544010 vs. 0.495986)** and **Leachate IoU (0.792422 vs. 0.712068)**.
- **Statistical Significance:** A 2,000-replicate paired cluster bootstrap resampled at the `leakage_group_id` level (`n=30`, `seed=42`) confirms a statistically positive foreground mIoU advantage for SegFormer-B0: mean delta **+0.059569**, 95% CI **[+0.000592, +0.107449]** (`P(SegFormer > U-Net) = 0.9750`, excludes zero).
- **Decision Integrity:** SegFormer-B0 remains the frozen primary spatial segmentation model for downstream Phase 4C.6 temporal monitoring, with U-Net ResNet34 retained as the CNN baseline.

---

## 2. Independent Test Split Integrity Verification

Verified prior to inference against frozen manifests:
- `data/splits/spatial_test.csv` (SHA-256 `fce2f3d501105c4ef32ec004560c4753aca89f334f898e2ff178dcbbd061791d`): **3,061 images** (`189` containing waste, `129` containing leachate, `2,757` background-only).
- **Zero leakage:** `0` shared `leakage_group_id`s between `spatial_test.csv` and `spatial_train.csv` or `spatial_validation.csv`.
- **Class support in `spatial_test`:**
  - Background (`0`): `795,856,386` pixels (99.1817%)
  - Leachate (`1`): `3,708,020` pixels (0.4621%)
  - Waste (`2`): `2,858,378` pixels (0.3562%)
  - Ignored (`255`): `0` pixels
- **Multitemporal Pair Coverage:** All **1,494** unique observation prefixes across the **747** pairs in `data/splits/multitemporal_test_pairs.csv` reside inside `spatial_test.csv` (100% coverage; zero overlap with spatial training or validation).

---

## 3. Headline Quantitative Comparison (Validation vs. Independent Test)

### 3.1 Independent Spatial Test Metrics (`512x512`, `batch_size=8`, argmax)

| Metric | All-Background Baseline | U-Net ResNet34 (Test) | SegFormer-B0 (Test) | Delta (SegFormer - U-Net) |
| :--- | :---: | :---: | :---: | :---: |
| **Foreground mIoU** | 0.000000 | 0.604027 | **0.668216** | **+0.064189** |
| **All-Class mIoU** | 0.330606 | 0.734700 | **0.777651** | **+0.042951** |
| **Overall Pixel Accuracy** | 0.991817 | 0.996063 | **0.996530** | +0.000467 |
| **Background IoU** | 0.991817 | 0.996046 | **0.996522** | +0.000475 |
| **Background FPR** | 0.000000 | **0.001869** | 0.002202 | +0.000334 |
| **Leachate IoU** | 0.000000 | 0.712068 | **0.792422** | **+0.080354** |
| **Leachate F1 (Dice)** | 0.000000 | 0.831822 | **0.884191** | +0.052369 |
| **Leachate Precision** | — | 0.869476 | **0.906903** | +0.037427 |
| **Leachate Recall** | 0.000000 | 0.797294 | **0.862589** | +0.065295 |
| **Waste IoU** | 0.000000 | 0.495986 | **0.544010** | **+0.048025** |
| **Waste F1 (Dice)** | 0.000000 | 0.663089 | **0.704672** | +0.041583 |
| **Waste Precision** | — | **0.648746** | 0.619239 | -0.029506 |
| **Waste Recall** | 0.000000 | 0.678081 | **0.817451** | **+0.139370** |

### 3.2 Pixel Confusion Summary (`802,422,784` total valid pixels)

| Model | Waste TP | Waste FP | Waste FN | Leachate TP | Leachate FP | Leachate FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SegFormer-B0** | **2,336,583** | 1,436,729 | **521,795** | **3,198,499** | **328,339** | **509,521** |
| **U-Net ResNet34** | 1,938,211 | **1,049,418** | 920,167 | 2,956,382 | 443,807 | 751,638 |

Cross-class foreground confusion remains low for SegFormer on `GT Waste -> Leachate` (**17 px** vs. **2,842 px** for U-Net), though SegFormer exhibits slightly higher `GT Leachate -> Waste` confusion (**12,222 px** vs. **3,108 px** for U-Net).

### 3.3 Why Overall Accuracy Is Misleading on WastePNOA
Even an all-background trivial predictor achieves **99.1817%** overall pixel accuracy because foreground pixels account for only **0.8183%** of `spatial_test`. Foreground mIoU (0.0000 baseline -> **0.6682** SegFormer, **0.6040** U-Net) and per-class IoU/Precision/Recall therefore govern all evaluation decisions.

---

## 4. Paired Group Bootstrap Uncertainty (`leakage_group_id`, 2,000 Replicates)

Resampling entire geographic leakage clusters (`n = 30`, `seed = 42`) accounts for within-site spatial autocorrelation:

| Metric | SegFormer Mean [95% CI] | U-Net Mean [95% CI] | Paired Diff (SegFormer - U-Net) [95% CI] | `P(SegFormer > U-Net)` |
| :--- | :---: | :---: | :---: | :---: |
| **Foreground mIoU** | 0.6608 [0.5677, 0.7512] | 0.6012 [0.5235, 0.6740] | **+0.0596 [+0.0006, +0.1074]** | **0.9750** |
| **Waste IoU** | 0.5402 [0.4230, 0.6401] | 0.4938 [0.3661, 0.5994] | +0.0464 [-0.0045, +0.0804] | 0.9695 |
| **Waste F1** | 0.6997 [0.5945, 0.7806] | 0.6588 [0.5360, 0.7496] | +0.0409 [-0.0037, +0.0775] | 0.9695 |
| **Leachate IoU** | 0.7814 [0.6629, 0.8987] | 0.7087 [0.6503, 0.7577] | +0.0727 [-0.0226, +0.1644] | 0.9105 |

---

## 5. Geodesic Physical Area Error Analysis (Patch-Level)

Physical areas are computed on WGS84 geodesic patch polygons (via `WGS84_GEOD.geometry_area_perimeter`) divided equally across 262,144 pixels per patch — never converted linearly from EPSG:4326 degrees. *Important caveat:* metrics below are **patch-level without spatial overlap deduplication** across neighboring sliding-window tiles.

| Class & Model | Nonzero GT Patches | Mean GT Area (m^2) | Mean Pred Area (m^2) | Signed Bias (m^2) | MAE All (m^2) | RMSE All (m^2) | Nonzero-Ref MAE (m^2) | Nonzero-Ref Median Abs Rel Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Waste — SegFormer-B0** | 189 | 86.17 | 105.16 | +18.99 | **41.28** | **233.86** | **389.27** | **0.2565** |
| **Waste — U-Net ResNet34** | 189 | 86.17 | 81.06 | -5.11 | 44.23 | 233.96 | 461.53 | 0.4500 |
| **Leachate — SegFormer-B0** | 129 | 79.44 | 76.52 | -2.92 | **18.09** | **229.98** | **276.22** | **0.0560** |
| **Leachate — U-Net ResNet34** | 129 | 79.44 | 74.69 | -4.75 | 26.48 | 256.46 | 427.78 | 0.0904 |

SegFormer reduces nonzero-reference median relative area error on **waste from 45.0% to 25.6%** and on **leachate from 9.0% to 5.6%**, although it exhibits a positive patch-level signed waste bias (`+18.99 m^2` per patch) driven by background false positives.

---

## 6. Stratified Generalization Breakdowns

### 6.1 By Acquisition Year (`reports/phase4c/comparison/per_year_metrics.csv`)

| Year | Images (FG / Waste / Leachate) | SegFormer FG mIoU | U-Net FG mIoU | SegFormer Waste IoU | U-Net Waste IoU | SegFormer Leachate IoU | U-Net Leachate IoU |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2018** | 348 (45 / 27 / 20) | **0.7908** | 0.6628 | **0.6786** | 0.6366 | **0.9031** | 0.6889 |
| **2019** | 42 (10 / 6 / 6) | **0.6867** | 0.4523 | **0.4708** | 0.2839 | **0.9025** | 0.6207 |
| **2020** | 600 (35 / 31 / 4) | **0.4946** | 0.4324 | **0.5642** | 0.4812 | **0.4249** | 0.3836 |
| **2021** | 1,338 (142 / 66 / 84) | **0.6122** | 0.5461 | **0.4393** | 0.3739 | **0.7851** | 0.7184 |
| **2022** | 78 (14 / 10 / 6) | **0.5761** | 0.5650 | **0.6338** | 0.5598 | 0.5184 | **0.5702** |
| **2023** | 655 (58 / 49 / 9) | 0.6949 | **0.7243** | 0.6306 | **0.6517** | 0.7591 | **0.7970** |

SegFormer leads cleanly in **2018–2022** (notably +0.2344 FG mIoU in 2019 and +0.1281 in 2018), while U-Net edges ahead slightly in **2023** (`0.7243` vs `0.6949`, where both models perform strongly).

### 6.2 By Pixel Spacing, Foreground Coverage, and Component Size

| Stratification Bin | Images | SegFormer FG mIoU | U-Net FG mIoU | SegFormer Waste IoU | U-Net Waste IoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Spacing: Fine (`<=0.22m`)** | 532 | **0.6626** | 0.6257 | 0.3959 | **0.4478** |
| **Spacing: Medium (`0.22-0.28m`)** | 2,230 | **0.6444** | 0.5860 | **0.5361** | 0.4794 |
| **Spacing: Coarse (`>0.28m`)** | 299 | **0.6823** | 0.5748 | **0.6517** | 0.5710 |
| **Coverage: Dense (`>10%`)** | 70 | **0.7966** | 0.7295 | **0.7306** | 0.6925 |
| **Coverage: Moderate (`2-10%`)** | 142 | **0.7026** | 0.6616 | **0.5986** | 0.5287 |
| **Coverage: Sparse (`0-2%`)** | 92 | **0.4276** | 0.4058 | **0.3147** | 0.2404 |
| **Component: Large (`>5000px`)** | 183 | **0.7674** | 0.7109 | **0.6857** | 0.6484 |
| **Component: Medium (`500-5000px`)** | 114 | **0.5759** | 0.4872 | **0.4334** | 0.3202 |
| **Component: Small (`<500px`)** | 7 | **0.0228** | 0.0143 | 0.0228 | **0.0285** |

### 6.3 Geographic Heterogeneity (`leakage_group_id`, `n = 30`)
Across the 30 independent leakage clusters, SegFormer foreground mIoU ranges from **0.9442** (`LKG_0042`, leachate-rich) and **0.8074** (`LKG_0107`, 292 images, mixed waste/leachate) down to **0.0000–0.0703** on isolated single-image / tiny-deposit sites (`LKG_0019`, `LKG_0005`, `LKG_0073`, `LKG_0009`), highlighting sensitivity to sparse cluttered scenes.

---

## 7. Failure Mode & Error Analysis (`spatial_test` Scope Only)

From `reports/phase4c/comparison/error_analysis.json` (explicitly scoped to annotated `spatial_test` patches, **not** extrapolated to city-wide deployment):
- **Background-Only False Alarms (`2,757` patches):**
  - SegFormer predicts >=1 waste pixel on **172 / 2,757 patches (6.24%)**, totaling `685,599` FP pixels (`248.68 px/patch`, non-deduplicated patch sum `44,526.99 m^2`), and predicts leachate on `39` patches.
  - U-Net predicts waste on **216 / 2,757 patches (7.83%)**, totaling `677,060` FP pixels (`45,149.25 m^2`), and leachate on `71` patches.
- **Completely Missed Waste Deposits (`189` GT waste patches):**
  - SegFormer produces zero true-positive waste pixels on **27 patches (14.29%)** vs. **48 patches (25.40%)** for U-Net.
  - Missed waste area distribution on SegFormer (`mean = 260.88 m^2`, `median = 76.39 m^2`, `p90 = 572.70 m^2`) is nearly half U-Net's missed area (`mean = 472.03 m^2`, `median = 155.54 m^2`, `p90 = 1,406.90 m^2`).
- **Measured RGB/HSV Error-Patch Cues:** Across `24` high-FP background patches vs. `24` high-FN waste patches for SegFormer, high-FP patches had higher mean brightness (`HSV V = 176.32` vs `161.10`), slightly higher green vegetation fraction (`0.7868` vs `0.6922`), and lower edge density (`0.1593` vs `0.1958`), consistent with bright bare/disturbed ground adjacent to vegetation triggering false alarms while shadowed/textured industrial clutter masks sparse waste.

---

## 8. Computational & Deployment Efficiency

Measured sequentially on RTX 4060 Laptop GPU (`512x512`) and bounded CPU (`inference_benchmark.json`):

| Efficiency Metric | SegFormer-B0 | U-Net ResNet34 | Comparison |
| :--- | :---: | :---: | :--- |
| **Total Parameters** | **3,714,915** | 24,436,659 | **6.58x fewer** |
| **Checkpoint Disk Size** | **42.78 MiB** | 279.96 MiB | **6.54x smaller** |
| **GPU `bs=1` Latency** | 17.49 ms | **11.79 ms** | U-Net 1.48x faster at `bs=1` |
| **GPU `bs=8` Batch Latency** | **41.80 ms** | 54.05 ms | SegFormer **1.29x faster** |
| **GPU `bs=8` Model Throughput** | **191.41 img/s** | 148.01 img/s | +29.3% higher throughput |
| **End-to-End Test Throughput** | **48.35 img/s** (113.13s) | 47.60 img/s (129.83s) | I/O-bound at ~48 img/s |
| **Peak Allocated GPU VRAM** | 1,425.30 MiB | **895.47 MiB** | Both <= 1.5 GB |
| **CPU `bs=1` Latency (bounded)** | **136.86 ms** | 203.91 ms | SegFormer **1.49x faster on CPU** |

---

## 9. Temporal Isolation & Cached Prediction Reuse

- **Strict Temporal Isolation:** All temporal splits (`multitemporal_train_pairs.csv`, `multitemporal_validation_pairs.csv`, `multitemporal_test_pairs.csv`) remain unmodified and unused for training.
- **Lossless Prediction Cache Ready:** `run_phase4c5_spatial_evaluation.py` cached **1,494** lossless `uint8` PNG masks (`0=Background, 1=Leachate, 2=Waste, 255=Invalid/Ignore`) for **both** SegFormer-B0 and U-Net ResNet34 covering all **747** pairs in `data/splits/multitemporal_test_pairs.csv`, indexed at `data/interim/multitemporal_predictions/multitemporal_prediction_manifest.parquet`.

---

## 10. Artifact Index

- Model Selection Freeze: `data/metadata/model_selection.json`
- Comparison Summary: `reports/phase4c/comparison/model_comparison.json`, `reports/phase4c/comparison/model_comparison.csv`
- Per-Model Test Metrics: `reports/phase4c/comparison/segformer_test_metrics.json`, `reports/phase4c/comparison/unet_test_metrics.json`
- Stratifications & Per-Image Parquet: `reports/phase4c/comparison/area_error_metrics.json`, `reports/phase4c/comparison/per_year_metrics.csv`, `reports/phase4c/comparison/per_geographic_group_metrics.csv`, `reports/phase4c/comparison/per_image_metrics.parquet`
- Bootstrap & Errors & Benchmarks: `reports/phase4c/comparison/confidence_intervals.json`, `reports/phase4c/comparison/error_analysis.json`, `reports/phase4c/comparison/inference_benchmark.json`
- Plots (`8` PNGs): `reports/phase4c/comparison/plots/`
- Visual Galleries (`24` representative + `12` failure 7-panel PNGs): `reports/phase4c/comparison/galleries/`
- Model Cards: `docs/SEGFORMER_MODEL_CARD.md`, `docs/UNET_MODEL_CARD.md`
