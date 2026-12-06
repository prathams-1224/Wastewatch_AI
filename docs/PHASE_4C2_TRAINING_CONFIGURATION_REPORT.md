# Phase 4C.2 — GPU Training Configuration & Memory Benchmarking Report

**Project:** WasteWatch AI  
**Date:** 2026-12-05  
**GPU:** `NVIDIA GeForce RTX 4060 Laptop GPU` (`8,187.5 MiB` total VRAM, Ada Lovelace `sm_89`, FP16 AMP)  
**Benchmark Outputs:** `reports/phase4c/gpu_training_benchmark.json`, `reports/phase4c/dataloader_benchmark.json`  
**Overall Verdict:** **PASS** *(Both pretrained architectures run safely at `512x512` up to `batch_size=8` under FP16 AMP with `> 5,100 MiB` VRAM reserve; `num_workers=0, pin_memory=true` avoids Windows `spawn` overhead and achieves `38.07 samples/s`.)*

---

## 1. GPU Batch Size Benchmark (`512x512`, FP16 AMP, Real WastePNOA Data)

All configurations passed with `0` OOMs, finite loss, and finite gradients:

| Model | Batch Size | Peak Alloc (MiB) | Peak Reserved (MiB) | VRAM Reserve Left (MiB) | Mean Step (s) | Throughput (samples/s) | Status |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **SegFormer-B0** | `1` | 346.74 | 422.0 | 7,765.5 | 0.0671 | 14.91 | **PASS** |
| **SegFormer-B0** | `2` | 624.24 | 752.0 | 7,435.5 | 0.0758 | 26.37 | **PASS** |
| **SegFormer-B0** | `4` | 1,180.17 | 1,428.0 | 6,759.5 | 0.1731 | 23.11 | **PASS** |
| **SegFormer-B0** | `8` | 2,290.83 | 2,854.0 | 5,333.5 | 0.1953 | 40.97 | **PASS** |
| **U-Net ResNet34** | `1` | 579.50 | 650.0 | 7,537.5 | 0.0645 | 15.50 | **PASS** |
| **U-Net ResNet34** | `2` | 807.75 | 878.0 | 7,309.5 | 0.0772 | 25.91 | **PASS** |
| **U-Net ResNet34** | `4` | 1,259.63 | 1,318.0 | 6,869.5 | 0.1186 | 33.72 | **PASS** |
| **U-Net ResNet34** | `8` | 2,175.88 | 2,256.0 | 5,931.5 | 0.1960 | 40.82 | **PASS** |

---

## 2. Gradient Accumulation Benchmark (`batch_size=4`, `512x512`, FP16 AMP)

| Model | `grad_accum_steps` | Effective Batch | Peak Alloc (MiB) | Peak Reserved (MiB) | Optimizer Step Wall (s) | Effective Throughput (samples/s) | Gradients Finite |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| **SegFormer-B0** | `1` | `4` | 1,139.15 | 1,416.0 | 0.2124 | 18.84 | `true` |
| **SegFormer-B0** | `2` | `8` | 1,165.60 | 1,416.0 | 0.2056 | 38.92 | `true` |
| **SegFormer-B0** | `4` | `16` | 1,165.85 | 1,416.0 | 0.3630 | 44.08 | `true` |
| **SegFormer-B0** | `8` | `32` | 1,165.85 | 1,416.0 | 0.6241 | 51.28 | `true` |
| **U-Net ResNet34** | `1` | `4` | 1,065.30 | 1,130.0 | 0.1425 | 28.07 | `true` |
| **U-Net ResNet34** | `2` | `8` | 1,166.46 | 1,228.0 | 0.2153 | 37.15 | `true` |
| **U-Net ResNet34** | `4` | `16` | 1,166.46 | 1,228.0 | 0.3933 | 40.68 | `true` |
| **U-Net ResNet34** | `8` | `32` | 1,166.46 | 1,228.0 | 0.7508 | 42.62 | `true` |

Peak VRAM remains constant across `grad_accum_steps = 2, 4, 8` because gradients accumulate in-place and `loss / grad_accum_steps` preserves scale.

---

## 3. DataLoader Benchmark (`data/splits/spatial_train.csv`, `48` Samples, `batch_size=4`, `augment=true`)

| `num_workers` | `pin_memory` | `persistent_workers` | `prefetch_factor` | Duration (s) | Batches/s | Samples/s | Notes |
| :---: | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| `0` | `false` | `false` | `—` | 1.7498 | 6.86 | 27.43 | Baseline single-process |
| **`0`** | **`true`** | `false` | `—` | **1.2607** | **9.52** | **38.07** | **Fastest & safest on Windows** |
| `2` | `true` | `true` | `2` | 21.5202 | 0.56 | 2.23 | Windows `spawn` startup/IPC overhead |
| `2` | `true` | `true` | `4` | 21.9512 | 0.55 | 2.19 | Windows `spawn` startup/IPC overhead |
| `4` | `true` | `true` | `2` | 40.7048 | 0.29 | 1.18 | Severe Windows `spawn` overhead |

**Finding:** On Windows, `num_workers=0` with `pin_memory=true` avoids `spawn` process startup and IPC serialization overhead for `512x512` tensors, achieving `38.07 samples/s`—nearly matching `batch_size=8` GPU step throughput (`~40.9 samples/s`) with zero worker RAM duplication.

---

## 4. Recommended Pretrained Training Configurations

Created two separate recommended configurations (preserving all existing configs and frozen splits):
- `configs/training/spatial_segformer_pretrained_recommended.yaml`
- `configs/training/spatial_unet_pretrained_recommended.yaml`

And added backward-compatible support for `encoder_lr` / `decoder_lr`, `pin_memory`, `persistent_workers`, `prefetch_factor`, and `local_files_only` in `ml/scripts/train_segmentation.py`.

| Parameter | SegFormer-B0 (`nvidia/mit-b0`) | U-Net ResNet34 (`imagenet`) |
| :--- | :--- | :--- |
| **Model Config** | `configs/models/segformer_b0_pretrained.yaml` | `configs/models/unet_resnet34_pretrained.yaml` |
| **Sampler / Loss** | `fg_40_bg_60` / `ce_plus_foreground_dice` (`0.5 / 0.5`, `ignore=255`) | `fg_40_bg_60` / `ce_plus_foreground_dice` (`0.5 / 0.5`, `ignore=255`) |
| **Optimizer / Weight Decay** | `AdamW` / `0.01` | `AdamW` / `0.01` |
| **Encoder LR / Decoder-Head LR** | `6e-5` / `3e-4` *(5x head LR for newly initialized `decode_head`)* | `1e-4` / `3e-4` *(3x head LR for newly initialized `decoder` + `segmentation_head`)* |
| **Scheduler** | `cosine_with_warmup` (`warmup_ratio: 0.05`) | `cosine_with_warmup` (`warmup_ratio: 0.05`) |
| **Batch Size / Grad Accum** | `8` / `2` (`effective_batch_size = 16`, `2,854 MiB` reserved, `5,333 MiB` reserve) | `8` / `2` (`effective_batch_size = 16`, `2,256 MiB` reserved, `5,931 MiB` reserve) |
| **Mixed Precision (`AMP`)** | `true` (FP16 + `GradScaler`) | `true` (FP16 + `GradScaler`) |
| **Epochs / Early Stopping** | `40` max / patience `8` on `val_foreground_miou` | `40` max / patience `8` on `val_foreground_miou` |
| **Checkpoint Frequency** | Every epoch (`last_checkpoint.pt` + best `best_checkpoint.pt`) | Every epoch (`last_checkpoint.pt` + best `best_checkpoint.pt`) |
| **DataLoader** | `num_workers: 0`, `pin_memory: true` | `num_workers: 0`, `pin_memory: true` |

---

## 5. Next Step

- Stop here and await explicit user approval before starting **Phase 4C.3** full GPU training.
