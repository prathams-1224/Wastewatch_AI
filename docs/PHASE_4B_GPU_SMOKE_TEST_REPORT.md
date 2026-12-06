# Phase 4B.2 — Real GPU Smoke Test Report

**Project:** WasteWatch AI  
**Date:** 2026-12-05  
**Script:** `ml/scripts/run_phase4b_gpu_smoke_test.py`  
**Results JSON:** `reports/phase4b/gpu_smoke_test_results.json`  
**Overall Verdict:** **PASS** *(Both SegFormer-B0 and U-Net ResNet34 completed real-data `512x512` GPU forward, loss, backward, AdamW update, and checkpoint save/restore checks cleanly under FP16 AMP.)*

---

## 1. GPU Verification

| Metric | Observed Value | Status |
| :--- | :--- | :--- |
| **CUDA Available** | `true` | **PASS** |
| **GPU Model** | `NVIDIA GeForce RTX 4060 Laptop GPU` (Compute Capability `8.9`) | **PASS** |
| **Total GPU VRAM** | `8,187.5 MiB` (`8,585,216,000` bytes) | **PASS** |
| **PyTorch / CUDA / cuDNN** | `2.14.1+cu126` / CUDA `12.6` / cuDNN `91002` | **PASS** |
| **CUDA Tensor Allocation & Compute** | `256x256` float32 matmul on `cuda:0` finite and verified | **PASS** |

---

## 2. Real Dataset Batch

- **Source Manifest:** `data/splits/spatial_train.csv`
- **Sample Tested:** `2018_landfill_10_polygon_1_tile_0044` (real foreground sample with both waste and leachate classes)
- **Batch Size / Resolution:** `1` / `512 x 512` (`input_shape = [1, 3, 512, 512]`, `mask_shape = [1, 512, 512]`)
- **Pipeline Reused:** `WastePNOATorchDataset` with project ImageNet normalization, native `uint8 -> float32` RGB, semantic masks, and `ignore_index = 255`
- **Pretrained Weights:** `pretrained=False` (no pretrained downloads performed)

---

## 3. Per-Model GPU Smoke Test Results (Sequential Execution)

| Metric | SegFormer-B0 (`segformer_b0`) | U-Net ResNet34 (`unet_resnet34`) |
| :--- | :--- | :--- |
| **Verdict** | **PASS** | **PASS** |
| **Encoder** | `mit_b0` | `resnet34` |
| **Total / Trainable Parameters** | `3,714,915` / `3,714,915` | `24,436,659` / `24,436,659` |
| **Resolution Tested** | `512x512` (`oom_at_512: false`) | `512x512` (`oom_at_512: false`) |
| **Mixed Precision (`AMP`)** | `true` (FP16 + `GradScaler`) | `true` (FP16 + `GradScaler`) |
| **Output Logits Shape / Finite** | `[1, 3, 512, 512]` / `true` | `[1, 3, 512, 512]` / `true` |
| **Loss (`ce_plus_foreground_dice`)** | `1.007782` (`finite: true`) | `0.995117` (`finite: true`) |
| **Gradients Finite** | `true` | `true` |
| **Forward Pass Duration** | `1.5979 s` *(includes initial CUDA/cuDNN warmup)* | `0.0553 s` |
| **Backward Pass Duration** | `2.1395 s` | `0.0300 s` |
| **Optimizer Step Duration (`AdamW`)** | `0.0494 s` | `0.0493 s` |
| **Total Model Smoke Duration** | `4.2593 s` | `1.1139 s` |
| **Peak Allocated VRAM** | `304.90 MiB` | `494.30 MiB` |
| **Peak Reserved VRAM** | `396.00 MiB` | `556.00 MiB` |
| **`nvidia-smi` Snapshot** | `529.0 MiB` used / `8,188.0 MiB` total, `12.46 W`, `63.0 C` (`0.0%` post-step idle) | `689.0 MiB` used / `8,188.0 MiB` total, `32.0%` GPU util, `14.0%` mem util, `14.78 W`, `63.0 C` |
| **Temp Checkpoint** | `reports/phase4b/temp_checkpoints/segformer_b0_gpu_smoke.pt` | `reports/phase4b/temp_checkpoints/unet_resnet34_gpu_smoke.pt` |
| **Checkpoint Max Abs Diff** | `0.0` (`consistent: true`) | `0.0` (`consistent: true`) |

---

## 4. Issue Found & Fixed During GPU Verification

- **GPU Checkpoint RNG Restoration Bug (`ml/training/reproducibility.py`):**
  - When `load_checkpoint(..., map_location=cuda)` restored a checkpoint onto GPU, `torch.load` moved `rng_state["torch"]` (and `rng_state["torch_cuda"]`) tensors to `cuda:0`, causing `torch.set_rng_state` to raise `TypeError: RNG state must be a torch.ByteTensor`.
  - Fixed `set_rng_state` in `ml/training/reproducibility.py` to move `torch` and `torch_cuda` RNG state tensors to CPU `torch.uint8` before restoring, unblocking both this smoke test and future GPU `SegmentationTrainer.resume_from()` runs.

---

## 5. Readiness Summary & Next Step

- **SegFormer-B0 Verdict:** **PASS**
- **U-Net ResNet34 Verdict:** **PASS**
- **Total Smoke Script Duration:** `7.4546 s`
- **Next Step:** Await explicit user approval before downloading pretrained weights (`nvidia/mit-b0` / `imagenet`) and starting Phase 4C full GPU training.
