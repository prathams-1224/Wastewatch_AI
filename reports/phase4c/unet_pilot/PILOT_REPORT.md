# Phase 4C.4 — U-Net ResNet34 One-Epoch Pilot Report

- **Pilot Passed:** `True`
- **Train / Validation Samples:** `9768` / `2240`
- **Pretrained Encoder Max Diff vs Scratch:** `1.223181`
- **Max Weight Delta After Epoch 0:** `29.53611`
- **Checkpoint Restore Max Abs Diff:** `0.0`
- **Train Loss / Val Loss:** `0.63387` / `0.201317`
- **Val Foreground mIoU:** `0.372016` (Leachate IoU `0.465883`, Waste IoU `0.278148`, Background IoU `0.986406`)
- **Peak Allocated / Reserved VRAM:** `2249.92 MiB` / `2434.0 MiB`
- **Duration / Throughput:** `1744.27 s` (`7.01 samples/s`)

## Acceptance Gates

| Gate | Status |
| :--- | :---: |
| 1. `frozen_splits_used` | **PASS** |
| 2. `pretrained_encoder_initialized` | **PASS** |
| 3. `three_class_output_dimensions` | **PASS** |
| 4. `finite_losses` | **PASS** |
| 5. `finite_gradients` | **PASS** |
| 6. `optimizer_updated` | **PASS** |
| 7. `meaningful_parameter_updates` | **PASS** |
| 8. `checkpoint_save_restore` | **PASS** |
| 9. `validation_finite_foreground_metrics` | **PASS** |
