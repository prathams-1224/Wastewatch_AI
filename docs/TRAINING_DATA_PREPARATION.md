# Training Data Preparation

## Master Sample Manifest & Duplicate Handling
- **Master Manifest:** `data/metadata/master_sample_manifest.parquet` (`15,071` rows, `15,069` training-eligible).
- **Excluded Samples:** `2` redundant within-year duplicates (`2018_landfill_4_polygon_1_tile_0026` and `2021_landfill_4_polygon_1_tile_0026`) recorded in `data/metadata/excluded_samples.csv`; canonical counterparts (`tile_0025`) retained.

## Image & Mask Loading (`ml/datasets/image_mask_loader.py`)
- Reads `512 x 512` RGB via Rasterio `colorinterp` (`uint8`).
- Generates all-zero masks in memory for verified background-only samples.
- Assigns ignore index `255` to invalid/transparent pixels (`alpha == 0`, `nodata`, non-finite).
- Official semantic classes: `0 = Background`, `1 = Leachate pond`, `2 = Waste pile`, `255 = Ignore`.

## Sampling, Augmentation & Normalization
- **Sampling (`ml/datasets/sampling.py`):** Compared `natural` (14.8% FG) vs `fg_40_bg_60` (40.6% FG) and `fg_50_bg_50` (46.9% FG) with per-group oversampling capped at `3.0x` on `spatial_train` only.
- **Augmentation (`configs/preprocessing.yaml`):** Training-only synchronized flips/90-degree rotations and conservative brightness/contrast/HSV jitter; `12` visual examples saved in `reports/phase3/augmentation_examples/`.
- **Normalization:** ImageNet-1k RGB statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) configured for both `segformer_b0` and `unet_resnet34`.
- **Candidate Losses (`configs/training_candidates.yaml`):** `ce_baseline`, `ce_class_weighted` (capped sqrt inverse frequency from `spatial_train` only), `ce_plus_foreground_dice`, and `focal_ablation`.
