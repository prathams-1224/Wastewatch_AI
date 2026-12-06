# GPU Training Experiment Plan

## Staged Experiment Sequence (GPU Laptop Execution Tracker)
1. **GPU Compatibility & Memory Smoke Test (`Completed` — Phase 4B.0 & 4B.2):** `RTX 4060 Laptop GPU` (`8 GB` VRAM, CUDA `12.6`) verified; both architectures passed `512x512` real-data GPU smoke tests.
2. **Pretrained Weights & GPU Benchmarking (`Completed` — Phase 4C.1 & 4C.2):** Cached `nvidia/mit-b0` and `smp-hub/resnet34.imagenet`; benchmarked `batch_size=8, grad_accum_steps=2`, `num_workers=0, pin_memory=true`, differential AdamW LRs.
3. **SegFormer-B0 Spatial Experiment (`Completed` — Phase 4C.3, `configs/training/spatial_segformer_pretrained_recommended.yaml`):** Pilot passed (`9/9`); full run completed `19` epochs (early stop), best `val_foreground_miou = 0.538772` at Epoch 10 (`models/checkpoints/segformer_b0/best_checkpoint.pt`).
4. **U-Net ResNet34 Spatial Experiment (`Completed` — Phase 4C.4, `configs/training/spatial_unet_pretrained_recommended.yaml`):** Pilot passed (`9/9`); full run completed `11` epochs (early stop), best `val_foreground_miou = 0.480057` at Epoch 2 (`models/checkpoints/unet_resnet34/best_checkpoint.pt`).
5. **Bounded Sampling & Loss Ablations (`Pending`):** Optional ablations on `spatial_validation.csv` only.
6. **Validation-Based Architecture Selection (`Pending`):** Compare frozen checkpoints on `spatial_validation.csv` only (`SegFormer-B0: 0.5388` vs `U-Net ResNet34: 0.4801`).
7. **Temporal Generalization Experiments (`Pending`):** Train and report `temporal_known_site` and `temporal_unseen_site` separately.
8. **Final Held-Out Evaluation (`Pending` — `spatial_test.csv` Untouched):** Single evaluation on `spatial_test.csv` and `multitemporal_test_pairs.csv`.

## Historical & Regulatory Scope Limitations
- Only `8` Tier A held-out historical pairs are currently verified; bounded registration expansion on held-out pairs is planned without using model predictions to cherry-pick favorable cases.
- The segmentation model predicts visible `Leachate pond` (`1`) and `Waste pile` (`2`) only—never a fourth "illegal dumping" class. Legal status requires separate regulatory evidence.
