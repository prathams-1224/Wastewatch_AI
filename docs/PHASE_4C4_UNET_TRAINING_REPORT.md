# Phase 4C.4 — U-Net ResNet34 One-Epoch Pilot & Full GPU Training Report

**Project:** WasteWatch AI  
**Date:** 2026-12-06  
**Experiment:** `spatial_unet_resnet34_pretrained_recommended` (`configs/training/spatial_unet_pretrained_recommended.yaml`)  
**Pretrained Provenance:** `smp-hub/resnet34.imagenet` @ revision `7a57b34f723329ff020b3f8bc41771163c519d0c` (`24,436,659` trainable parameters; `3,151,987` trainable decoder/head parameters)  
**Orchestration Script:** `ml/scripts/run_phase4c4_unet.py`  
**Overall Verdict:** **PASS** *(Stage A and all 9 pilot acceptance gates passed; fresh full training completed 11 epochs with early stopping, reproducing `val_foreground_miou = 0.480057` from `best_checkpoint.pt` at Epoch 2; frozen splits preserved and `spatial_test.csv` untouched.)*

---

## 1. Stage A & Pilot Acceptance Results (`reports/phase4c/unet_pilot/pilot_results.json`)

Executed 1 full epoch on the entire frozen `data/splits/spatial_train.csv` (`9,768` images) and `data/splits/spatial_validation.csv` (`2,240` images):

| Pilot Gate | Status | Observed Evidence |
| :--- | :---: | :--- |
| 1. `frozen_splits_used` | **PASS** | `9,768` train (`spatial_train.csv`), `2,240` val (`spatial_validation.csv`), `19/19` manifest checks passed |
| 2. `pretrained_encoder_initialized` | **PASS** | `encoder_weights="imagenet"` loaded offline (`encoder_max_diff_vs_scratch = 1.223181`) |
| 3. `three_class_output_dimensions` | **PASS** | `[1, 3, 512, 512]` verified under FP16 AMP |
| 4. `finite_losses` | **PASS** | `train_loss = 0.63387`, `val_loss = 0.201317` |
| 5. `finite_gradients` | **PASS** | All parameters and gradients finite |
| 6. `optimizer_updated` | **PASS** | `global_step = 611` (`AdamW` differential LR: `5.008e-5` enc / `1.502e-4` dec) |
| 7. `meaningful_parameter_updates` | **PASS** | `max_weight_delta = 29.53611` |
| 8. `checkpoint_save_restore` | **PASS** | `checkpoint_max_abs_diff = 0.0` (`reports/phase4c/unet_pilot_checkpoints/best_checkpoint.pt`) |
| 9. `validation_finite_foreground_metrics` | **PASS** | `val_foreground_miou = 0.372016` (`leachate IoU = 0.465883`, `waste IoU = 0.278148`), `2,434.0 MiB` peak reserved VRAM |

- **Pilot Passed:** `true` (`9/9` gates `PASS`; `1,744.27 s` pilot epoch duration).

---

## 2. Full U-Net ResNet34 Training Summary

Initialized a **fresh** U-Net ResNet34 model from cached `smp-hub/resnet34.imagenet` weights (not resumed from the pilot checkpoint) and trained using `spatial_unet_pretrained_recommended.yaml`:

| Metric | Value |
| :--- | :--- |
| **Full Training Duration** | `7,076.58 s` (`~1.97 hours`) |
| **Completed Epochs** | `11` (`Epochs 0–10`) |
| **Early Stopping Result** | Triggered after Epoch 10 (`early_stopping_counter = 8/8`, patience `8`) |
| **Best Validation Epoch** | `2` (0-indexed; 3rd epoch) |
| **Best Validation `foreground_miou`** | **`0.480057`** (`0.4800568080111852`) |
| **Best Epoch Train / Val Loss** | `0.162058` / `0.135354` (final Epoch 10: `0.051909` / `0.143135`) |
| **Best Epoch `overall_pixel_accuracy`** | `0.991795` (`all_class_miou = 0.650615`) |
| **Peak Allocated / Reserved VRAM** | `2,249.92`–`2,252.17 MiB` allocated / `2,434.0 MiB` reserved across all 11 epochs |
| **Best Checkpoint** | `models/checkpoints/unet_resnet34/best_checkpoint.pt` (`293,555,991` bytes) |
| **Latest Resumable Checkpoint** | `models/checkpoints/unet_resnet34/last_checkpoint.pt` (`293,555,991` bytes) |
| **Config Snapshot** | `models/checkpoints/unet_resnet34/config_snapshot.yaml`, `reports/phase4c/unet_resnet34/config_snapshot.yaml` |
| **Results & Logs** | `reports/phase4c/unet_resnet34/training_results.json`, `training_log.csv`, `training_log.json` |

---

## 3. Best Checkpoint Validation Metrics (`Epoch 2`, `spatial_validation.csv`)

| Class | IoU | F1 / Dice | Precision | Recall | Support Pixels |
| :--- | :---: | :---: | :---: | :---: | ---: |
| **Background (`0`)** | 0.991730 | 0.995848 | 0.995126 | 0.996571 | 579,722,055 |
| **Leachate pond (`1`)** | 0.636346 | 0.777765 | 0.697112 | 0.879522 | 3,631,770 |
| **Waste pile (`2`)** | 0.323767 | 0.489160 | 0.704796 | 0.374561 | 3,824,735 |

- **Background-Only Validation Samples (`1,919` images):** `1,560,189` false-positive foreground pixels.
- **Per-Year Validation Foreground mIoU:** `2018: 0.2240`, `2019: 0.6541`, `2020: 0.2536`, `2021: 0.2871`, `2022: 0.5692`, `2023: 0.2875`.

---

## 4. Checkpoint Verification, Monitoring Plots & Safeguards

- **Checkpoint Verification:** Restored `models/checkpoints/unet_resnet34/best_checkpoint.pt` (`expected_model_name="unet_resnet34"`, `expected_num_classes=3`) and re-evaluated on `spatial_validation.csv` only: reproduced `foreground_miou = 0.4800568080111852` (`checkpoint_repro_diff = 0.0`). Both `best_checkpoint.pt` and `last_checkpoint.pt` are preserved, and `models/checkpoints/segformer_b0/` was not overwritten.
- **Generated Plots (`reports/phase4c/unet_resnet34/`):** `loss_curve.png`, `foreground_miou.png`, `waste_iou.png`, `leachate_iou.png`, `learning_rates.png`, `gpu_memory.png`.
- **Frozen Split & Test Isolation Confirmation:** `dataset_integrity_manifest.csv` passed `19/19` checks before training (`test_frozen_split_integrity_and_portability` also passes after training). `data/splits/spatial_test.csv` was **never opened, loaded, or evaluated** (`spatial_test_accessed: false`).
- **Environment & Test Results:** `python -m pip check` (`No broken requirements found.`) and `python -m pytest -v` (`34 passed`) verified after final implementation and documentation updates.
