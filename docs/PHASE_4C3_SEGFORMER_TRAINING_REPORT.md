# Phase 4C.3 — SegFormer-B0 Pilot & Full GPU Training Report

**Project:** WasteWatch AI  
**Date:** 2026-12-05  
**Experiment:** `spatial_segformer_b0_pretrained_recommended` (`configs/training/spatial_segformer_pretrained_recommended.yaml`)  
**Pretrained Provenance:** `nvidia/mit-b0` @ revision `80983a413c30d36a39c20203974ae7807835e2b4` (`3,714,915` trainable parameters)  
**Overall Verdict:** **PASS** *(Pilot passed all 9 acceptance gates; fresh full training completed 19 epochs with early stopping, achieving best `val_foreground_miou = 0.538772` at Epoch 10; `spatial_test.csv` untouched.)*

---

## 1. Pilot Acceptance Results (`reports/phase4c/pilot/pilot_results.json`)

Executed 1 full epoch on the entire `data/splits/spatial_train.csv` (`9,768` images) and `data/splits/spatial_validation.csv` (`2,240` images):

| Pilot Gate | Result | Observed Evidence |
| :--- | :---: | :--- |
| 1. Complete training epoch | **PASS** | `611` optimizer steps completed in `931.11 s` (`train_loss = 0.593378`) |
| 2. Complete validation pass | **PASS** | `2,240` validation images evaluated (`val_loss = 0.159984`) |
| 3. No CUDA OOM | **PASS** | `0` OOM events at `512x512`, `batch_size = 8`, `grad_accum_steps = 2`, FP16 AMP |
| 4. Finite loss | **PASS** | `train_loss = 0.593378`, `val_loss = 0.159984` |
| 5. Finite metrics | **PASS** | `val_foreground_miou = 0.395942` (`leachate IoU = 0.496204`, `waste IoU = 0.295679`) |
| 6. Model weights updated | **PASS** | `max_weight_delta = 0.964477` |
| 7. Checkpoint save & restore | **PASS** | `checkpoint_max_abs_diff = 0.0` (`reports/phase4c/pilot_checkpoints/best_checkpoint.pt`) |
| 8. VRAM within safe limits | **PASS** | `2,306.22 MiB` peak allocated / `2,806.0 MiB` peak reserved |
| 9. Dataset integrity valid | **PASS** | `19/19` entries in `dataset_integrity_manifest.csv` verified |

---

## 2. Full SegFormer-B0 Training Summary

Initialized a **fresh** SegFormer-B0 model from `nvidia/mit-b0` (not from the pilot checkpoint) and trained on `spatial_train.csv` / `spatial_validation.csv`:

| Metric | Value |
| :--- | :--- |
| **Full Training Duration** | `17,489.0 s` (`~4.86 hours`) |
| **Epochs Completed** | `19` (`Epochs 0–18`; early stopping patience `8` triggered after Epoch 18) |
| **Best Validation Epoch** | `10` (0-indexed; 11th epoch) |
| **Best Validation `foreground_miou`** | **`0.538772`** |
| **Best Validation `val_loss`** | `0.102454` |
| **Best Validation `overall_pixel_accuracy`** | `0.991959` |
| **Best Validation `all_class_miou`** | `0.689808` |
| **Best Checkpoint** | `models/checkpoints/segformer_b0/best_checkpoint.pt` (`44,861,061` bytes) |
| **Latest Resumable Checkpoint** | `models/checkpoints/segformer_b0/last_checkpoint.pt` (`44,861,061` bytes) |
| **Training Results JSON** | `reports/phase4c/segformer_b0/training_results.json` |
| **Training CSV / JSON Logs** | `reports/phase4c/segformer_b0/training_log.csv`, `training_log.json` |

---

## 3. Best Checkpoint Validation Metrics (`Epoch 10`, `spatial_validation.csv`)

| Class | IoU | F1 / Dice | Precision | Recall | Support Pixels |
| :--- | :---: | :---: | :---: | :---: | ---: |
| **Background (`0`)** | 0.991882 | 0.995924 | 0.996795 | 0.995056 | 579,722,055 |
| **Leachate pond (`1`)** | 0.612778 | 0.759904 | 0.649319 | 0.915887 | 3,631,770 |
| **Waste pile (`2`)** | 0.464766 | 0.634594 | 0.680085 | 0.594807 | 3,824,735 |

- **Background-Only Validation Samples (`1,919` images):** `2,197,934` false-positive foreground pixels.
- **Per-Year Validation Foreground mIoU:** `2018: 0.4122`, `2019: 0.6236`, `2020: 0.3435`, `2021: 0.2889`, `2022: 0.6426`, `2023: 0.4032`.
- **Reproducibility & Held-Out Policy:** Restored `models/checkpoints/segformer_b0/best_checkpoint.pt` and re-evaluated on `spatial_validation.csv` — reproduced `foreground_miou = 0.538771861725462` (`val_loss = 0.102454`). `spatial_test.csv` was **not** evaluated.

---

## 4. Monitoring Plots & GPU Memory Observations

- **Generated Plots (`reports/phase4c/segformer_b0/`):**
  - `loss_curve.png`
  - `foreground_miou.png`
  - `waste_iou.png`
  - `leachate_iou.png`
  - `learning_rates.png`
  - `gpu_memory.png`
- **GPU Memory & Throughput:** Across all `19` epochs, peak allocated VRAM remained constant at `2,304.62 MiB` and peak reserved VRAM at `2,862.0 MiB` (`> 5,300 MiB` free headroom on `8,187.5 MiB` RTX 4060 Laptop GPU). Epoch times ranged from `636.39 s` to `1,425.09 s` (`8.55` to `19.16 samples/s`) depending on laptop thermal/power state.
- **Warnings / Limitations:** Validation loss plateaued and began increasing slightly after Epoch 10 (`0.102454 -> 0.138732` by Epoch 18) as `train_loss` continued decreasing (`0.056375 -> 0.036175`), indicating mild overfitting after Epoch 10 that early stopping (`patience=8`) cleanly halted.

---

## 5. Next Step

- Stop here and await explicit user approval before starting **U-Net ResNet34** full GPU training.
