# GPU Training Experiment Plan

## Staged Experiment Sequence (To Run on GPU Laptop Only)
1. **GPU Compatibility & Memory Smoke Test:** Run `ml/scripts/audit_training_hardware.py` and a 2-step `512x512` forward/backward test.
2. **Small-Subset Overfitting Test:** Overfit 8–16 foreground samples to verify pipeline learnability.
3. **SegFormer-B0 Initial Spatial Experiment (`configs/training/spatial_segformer.yaml`):** `512x512`, `fg_40_bg_60`, `ce_plus_foreground_dice` (`0.5/0.5`), `AdamW` (`lr=6e-5`), up to 40 epochs, early stopping patience 8 on `val_foreground_miou`.
4. **U-Net ResNet34 Initial Spatial Experiment (`configs/training/spatial_unet.yaml`):** Same frozen spatial splits and loss, `AdamW` (`lr=1e-4`).
5. **Bounded Sampling & Loss Ablations:** Compare `natural` vs `fg_40_bg_60` vs `fg_50_bg_50` and `ce_baseline`, `ce_class_weighted`, `ce_plus_foreground_dice`, `focal_ablation` on `spatial_validation.csv`.
6. **Validation-Based Architecture Selection:** Select best model using `spatial_validation.csv` only (never `spatial_test.csv`).
7. **Temporal Generalization Experiments:** Train and report `temporal_known_site` (explicitly non-independent) and `temporal_unseen_site` separately.
8. **Final Held-Out Evaluation:** Single evaluation on `spatial_test.csv` and `multitemporal_test_pairs.csv`.

## Historical & Regulatory Scope Limitations
- Only `8` Tier A held-out historical pairs are currently verified; bounded registration expansion on held-out pairs is planned without using model predictions to cherry-pick favorable cases.
- The segmentation model predicts visible `Leachate pond` (`1`) and `Waste pile` (`2`) only—never a fourth "illegal dumping" class. Legal status requires separate regulatory evidence.
