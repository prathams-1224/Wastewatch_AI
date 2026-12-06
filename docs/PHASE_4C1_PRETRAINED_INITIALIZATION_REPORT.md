# Phase 4C.1 — Pretrained Weights Acquisition & Model Integration Report

**Project:** WasteWatch AI  
**Date:** 2026-12-05  
**Results JSON:** `reports/phase4c/pretrained_initialization_results.json`  
**Provenance Doc:** `docs/PRETRAINED_WEIGHT_PROVENANCE.md`  
**Overall Verdict:** **PASS** *(Both SegFormer-B0 (`nvidia/mit-b0`) and U-Net ResNet34 (`imagenet`) pretrained models downloaded to external user cache, verified on CUDA with real `512x512` WastePNOA imagery, and covered by offline unit tests.)*

---

## 1. Implementation & Configuration Summary

- **Model Wrappers & Factory Updated (Existing Classes Reused):**
  - `ml/models/segformer.py`: Added `pretrained_revision`, `local_files_only`, `use_kernels=False` (prevents offline `kernels-community/activation` Hub lookups during `model.train()`), and captured `self.loading_info` via `output_loading_info=True`.
  - `ml/models/unet.py`: Recorded `self.pretrained` and `self.encoder_weights`.
  - `ml/models/model_factory.py`: Updated `build_model(model_config_path, pretrained=None, local_files_only=False)` to read `model.pretrained` from YAML when `pretrained is None` while preserving explicit boolean overrides.
- **Separate Pretrained Configs Created (Scratch & Existing Training Configs Preserved):**
  - `configs/models/segformer_b0_pretrained.yaml`
  - `configs/models/unet_resnet34_pretrained.yaml`
  - `configs/training/spatial_segformer_pretrained.yaml`
  - `configs/training/spatial_unet_pretrained.yaml`

---

## 2. Pretrained Initialization Verification Results (`NVIDIA GeForce RTX 4060 Laptop GPU`)

Tested sequentially on `cuda` under FP16 AMP using real foreground WastePNOA sample `2018_landfill_10_polygon_1_tile_0044` (`512x512`, `batch_size=1`) from `data/splits/spatial_train.csv`:

| Metric | SegFormer-B0 (`nvidia/mit-b0`) | U-Net ResNet34 (`imagenet`) |
| :--- | :--- | :--- |
| **Verdict** | **PASS** | **PASS** |
| **Encoder Weights Loaded** | `true` (`max diff vs scratch = 15.108816`) | `true` (`max diff vs scratch = 1.223181`) |
| **Total / Trainable Parameters** | `3,714,915` / `3,714,915` | `24,436,659` / `24,436,659` |
| **Decoder + Head Trainable Params** | `395,523` / `395,523` | `3,151,987` / `3,151,987` |
| **Output Shape / Finite Logits** | `[1, 3, 512, 512]` / `true` | `[1, 3, 512, 512]` / `true` |
| **Loss (`ce_plus_foreground_dice`)** | `0.977503` (`finite: true`) | `1.021400` (`finite: true`) |
| **Gradients Finite & 1 AdamW Step** | `true` | `true` |
| **Peak Alloc / Reserved VRAM** | `304.90 MiB` / `396.00 MiB` | `494.30 MiB` / `556.00 MiB` |
| **Temp Checkpoint** | `reports/phase4c/temp_checkpoints/segformer_b0_pretrained_init.pt` | `reports/phase4c/temp_checkpoints/unet_resnet34_pretrained_init.pt` |
| **Checkpoint Max Abs Diff** | `0.0` (`consistent: true`) | `0.0` (`consistent: true`) |

### SegFormer-B0 (`nvidia/mit-b0`) Key Audit
- **Loaded:** `192` encoder tensors (`segformer.encoder.*`).
- **Missing (`16` keys — newly initialized for 3-class semantic segmentation):** `decode_head.batch_norm.{bias,num_batches_tracked,running_mean,running_var,weight}`, `decode_head.classifier.{bias,weight}`, `decode_head.linear_fuse.weight`, `decode_head.linear_projections.{0,1,2,3}.proj.{bias,weight}`.
- **Unexpected (`2` keys — discarded ImageNet-1k classification head):** `classifier.bias`, `classifier.weight`.

---

## 3. Next Step

- Stop here and await explicit user approval before starting full Phase 4C GPU model training.
