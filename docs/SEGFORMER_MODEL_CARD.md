# Model Card — WasteWatch AI SegFormer-B0 Spatial Segmentation Model

## 1. Model Details
- **Model Name:** SegFormer-B0 (`segformer_b0`)
- **Role:** Primary selected spatial semantic segmentation model
- **Architecture:** SegFormer MiT-B0 hierarchical transformer encoder + All-MLP decode head
- **Pretrained Initialization:** `nvidia/mit-b0` (HuggingFace revision `80983a413c30d36a39c20203974ae7807835e2b4`), 3-class semantic head (`0=Background`, `1=Leachate`, `2=Waste`)
- **Parameters:** 3,714,915
- **Checkpoint:** `models/checkpoints/segformer_b0/best_checkpoint.pt` (`44,861,061` bytes / `42.78 MiB`, SHA-256 `762540cd2f25a0873fc56c7644059be7227ecb3ac491747a23d6825faf4da8e6`)
- **Configs:** `configs/models/segformer_b0_pretrained.yaml`, `configs/training/spatial_segformer_pretrained_recommended.yaml`

---

## 2. Intended Use
- **Primary Task:** Multi-class semantic segmentation of RGB orthorectified aerial imagery (`512x512` tiles at ~0.19–0.42 m/px ground sampling distance) into **Background**, **Leachate**, and **Waste** surfaces for environmental monitoring and downstream multitemporal landfill/dump change detection.
- **Out-of-Scope Uses:**
  - Autonomous enforcement, legal citation, or regulatory action without human verification.
  - Non-orthorectified oblique drone/satellite imagery outside the Spanish PNOA RGB resolution and spectral domain without domain adaptation.
  - Pixel-level confidence without human screening on sparse scenes (`<500 px` deposits).

---

## 3. Training Procedure & Data
- **Training Split:** `data/splits/spatial_train.csv` (frozen, zero spatial overlap with validation or test).
- **Validation Split:** `data/splits/spatial_validation.csv` (used strictly for early stopping and checkpoint selection).
- **Sampling Strategy:** `fg_40_bg_60` (40% foreground target ratio, `max_group_oversample_factor = 3.0`).
- **Optimization:** AdamW (`encoder_lr = 6e-5`, `decoder_lr = 3e-4`, `weight_decay = 0.01`), cosine schedule with 5% warmup, AMP enabled, `batch_size = 8`, `grad_accum_steps = 2` (effective batch 16).
- **Loss Function:** `ce_plus_foreground_dice` (`ce_weight = 0.5`, `dice_weight = 0.5`, `ignore_index = 255`).
- **Training Outcome:** Stopped after 19 epochs; best checkpoint restored from **epoch 10** (`training_duration_sec = 17,489.0`).

---

## 4. Quantitative Performance (Validation vs. Independent Spatial Test)

### 4.1 Validation Selection Metrics (`data/splits/spatial_validation.csv`)
- Validation Foreground mIoU: **0.538772**
- Validation Waste IoU: **0.464766** (Precision `0.680085`, Recall `0.594807`)
- Validation Leachate IoU: **0.612778**

### 4.2 Independent Held-Out Spatial Test Metrics (`data/splits/spatial_test.csv`, 3,061 images, 30 groups)
- **Foreground mIoU:** **0.668216** (2,000-rep group bootstrap mean `0.6608`, 95% CI `[0.5677, 0.7512]`)
- **All-Class mIoU:** **0.777651**
- **Overall Pixel Accuracy:** **0.996530** (vs. `0.991817` all-background trivial baseline)
- **Leachate (`1`):** IoU **0.792422**, F1 **0.884191**, Precision **0.906903**, Recall **0.862589**
- **Waste (`2`):** IoU **0.544010**, F1 **0.704672**, Precision **0.619239**, Recall **0.817451**
- **Background (`0`):** IoU **0.996522**, Background FPR **0.002202**
- **Physical Area Error (Patch-Level Geodesic):** Waste MAE **41.28 m^2** (nonzero-ref median relative error **25.65%**), Leachate MAE **18.09 m^2** (nonzero-ref median relative error **5.60%**).

---

## 5. Computational Efficiency (RTX 4060 8 GB / CPU)
- **GPU `bs=1` latency:** `17.49 ms`
- **GPU `bs=8` model throughput:** `191.41 samples/s` (`41.80 ms` per batch); end-to-end test throughput `48.35 samples/s`
- **GPU peak allocated VRAM (inference):** `1,425.30 MiB` (`1,528.00 MiB` reserved)
- **CPU `bs=1` latency (bounded benchmark):** `136.86 ms`

---

## 6. Known Limitations & Failure Modes
1. **Small-Object Recall Loss (`<500 px` components):** Across 7 test images whose largest foreground component is `<500 px`, foreground IoU drops sharply to **0.0228** (all-waste, Recall `2.31%`).
2. **Sparse-Coverage Precision Drop (`0–2%` coverage):** Waste precision drops to `0.4034` (IoU `0.3147`) in sparsely covered scenes.
3. **Background False Positives:** Predicts false waste pixels on **6.24%** (`172 / 2,757`) of background-only `spatial_test` patches (`16.15 m^2` mean FP area per background patch, non-deduplicated).
4. **Year-to-Year Shift:** Strongest in 2018 (`0.7908` FG mIoU) and 2023 (`0.6949`), lowest in 2020 (`0.4946`, where leachate support is very small: 4 images).
5. **Multitemporal Overlap Caveat:** Patch-level area estimates do not deduplicate overlapping tile regions; downstream spatial aggregation must dissolve polygon predictions at site level.
