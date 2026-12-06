# WasteWatch AI

**Historical Multitemporal Waste Accumulation & Leachate Segmentation in Aerial Orthophotography (Spain, 2018–2023)**

---

## 1. Overview & Problem Statement

Large open landfill facilities and dispersed waste piles pose environmental contamination risks through surface waste expansion and leachate pond formation. Detecting changes reliably across multi-year aerial surveys requires solving three hard problems together:

1. **Severe class imbalance**: Across 2018–2023 WastePNOA aerial imagery, `98.8651%` of valid pixels are background, while leachate ponds (`0.5473%`) and waste piles (`0.5876%`) together form `<1.14%` of pixels.
2. **Geographic & temporal generalization**: Random splits leak overlapping tiles from the same landfill site; models must generalize to unseen sites and forward in time (`2018–2020 -> 2021–2023`).
3. **Registration uncertainty in change analysis**: Historical aerial orthophotos are not uniformly pixel-aligned across years (`~2.536 px` / `0.766 m` median Phase 2 residual displacement, with partial overlaps in some pairs), so naive pixel differencing creates false change alarms.

**WasteWatch AI** addresses all three with leakage-free spatial/temporal data splits, pretrained SegFormer-B0 and U-Net ResNet34 semantic segmentation models, cluster-bootstrap statistical validation, and a registration-aware three-tier historical change detection engine (`Tier_A`, `Tier_B`, `Tier_C`) with structural uncertainty sensitivity envelopes and `Indeterminate` abstention.

> **Important Scope Boundary:** WasteWatch AI performs **historical multitemporal visual surface change analysis** (`2018–2023`). Real-time imagery monitoring is out of scope. All automated change records carry `legal_status: "unverified"` — visual detection does not establish legal authorization, ownership, or physical removal without independent verification.

---

## 2. Key Features

- **Data Integrity & Leakage Control**: Automated raster metadata auditing (`15,071` `512x512` 4-band RGBA `EPSG:4326` TIFFs), spatial clustering into geographic leakage groups (`leakage_group_id`), alpha boundary `255` ignore masking, and SHA-256 frozen CSV splits.
- **Pretrained Semantic Segmentation**: Unified factory & trainer supporting `SegFormer-B0` (`nvidia/mit-b0`, `3.71M` params) and `U-Net ResNet34` (`smp-hub/resnet34.imagenet`, `24.44M` params) with `ce_plus_foreground_dice` loss and `fg_40_bg_60` foreground-aware sampling.
- **Independent Spatial & Temporal Benchmarking**: Dedicated protocols for spatial generalization (Phase 4C.5), unseen-site forward temporal generalization (Phase 4D.1), and known-site temporal generalization (Phase 4D.2) with `2,000`-replicate leakage-group cluster bootstrap confidence intervals.
- **Registration-Aware Change Detection (Phase 4E)**:
  - **Tier A (`8` pairs)**: Pixel-level change overlays and common-support area change.
  - **Tier B (`600` pairs)**: Common-support area totals + `1/3/5 px` boundary morphological sensitivity and softmax probability-margin uncertainty (`Indeterminate` abstention when sensitivity envelopes cross zero).
  - **Tier C (`139` pairs)**: Strict exclusion for partial-overlap (`101`) or uncertain registration (`38`) pairs, emitting `null` area estimates rather than synthetic numbers.
- **Overlap-Aware UTM Site Mosaicking**: Deterministic tile deduplication onto `EPSG:32630` with overlap conflict tracking (avoiding `1.331x–1.415x` naive tile-sum area inflation on overlapping sites).
- **Application-Ready Spatial Exports**: Complete schema-contracted [historical_change_records.parquet](data/processed/historical_change/historical_change_records.parquet) and RFC 7946 `EPSG:4326` [historical_change_features.geojson](data/processed/historical_change/historical_change_features.geojson) (`747` records/features).

---

## 3. Technology Stack

- **Language & Environment**: Python `3.12.10`
- **Deep Learning**: PyTorch `2.14.1+cu126` (CUDA `12.6`), TorchVision `0.29.1+cu126`, Hugging Face `transformers` `5.26.0`, `segmentation-models-pytorch` `0.6.0`, `safetensors` `0.8.0`, `timm` `1.0.31`
- **Geospatial & Computer Vision**: `rasterio` `1.5.2`, `pyproj` `3.8.0`, `shapely` `2.2.0`, `opencv-python-headless` `5.1.0.95`, `pillow` `13.0.0`, `affine` `3.0.1`
- **Data, Statistics & Testing**: `numpy` `2.5.5`, `pandas` `3.1.2`, `pyarrow` `26.0.1`, `scipy` `1.18.1`, `matplotlib` `3.11.2`, `pytest` `9.2.0`
- **Artifact Versioning**: Git LFS (`git-lfs` `3.7.1`) for large PyTorch `.pt` checkpoints

---

## 4. Dataset Information & Source

- **Dataset**: WastePNOA (Spanish PNOA VHR Aerial Imagery for Waste Disposal Site Detection), obtained via authorized researcher access
- **Official Information**: https://m4d.iti.gr/wastepnoa-dataset/
- **Paper**: Tsionkis et al., *"WastePNOA: A Dataset for Waste Disposal Site Detection Using PNOA Imagery"*, MDPI *Remote Sensing* (2026) — https://www.mdpi.com/2072-4292/18/22/4003
- **Official Repository**: https://github.com/GeorgeTsio/WastePNOA
- **Project Subset (2018–2023)**: `15,071` TIFF patches (`2,055` foreground-annotated, `13,016` background-only), `512 x 512`, 4-band RGBA (`uint8`), `EPSG:4326` (`~0.254 m` median geodesic spacing).
- **Raw Data Policy**: Raw imagery (`~15.15 GB`) and intermediate annotation manifests are strictly excluded from Git (`.gitignore`).

| Class ID | Label | Valid Pixels (2018–2023) | Share of Valid Pixels |
| :---: | :--- | ---: | ---: |
| `0` | Background | `3,904,764,091` | `98.8651%` |
| `1` | Leachate pond | `21,615,902` | `0.5473%` |
| `2` | Waste pile | `23,206,231` | `0.5876%` |

---

## 5. Project Architecture

```
WastePNOA Raw Imagery (2018-2023, local only)
   ├──> geospatial/indexing & temporal/  ──> Leakage Groups & 747 Multi-Temporal Pairs
   ├──> ml/datasets/ & preprocessing/    ──> Spatial & Temporal Frozen Splits (ignore=255)
   ├──> ml/models/ & ml/training/        ──> SegFormer-B0 & U-Net ResNet34 Training (FP16 AMP)
   ├──> ml/evaluation/                   ──> Spatial, Temporal & Cluster Bootstrap Evaluation
   └──> ml/evaluation/change_detection.py + geospatial/mosaicking/pilot_mosaic.py
           ├── Tier A (8 pairs): Pixel change + area delta
           ├── Tier B (600 pairs): Common-support area + 1/3/5px & margin sensitivity + Abstention
           ├── Tier C (139 pairs): Diagnostic exclusion (null estimates)
           └── Outputs: data/processed/historical_change/{.parquet,.geojson} + reports/phase4e/
```

---

## 6. Model Architecture & Training Details

Two semantic segmentation architectures were trained on an **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)** using `512 x 512` inputs, `fg_40_bg_60` sampling, and `0.5 * CrossEntropy + 0.5 * ForegroundDice` loss (`ignore_index=255`):

| Model | Backbone | Parameters | Best Val Epoch | Spatial Training Time | Checkpoint Size |
|---|---|---:|---:|---:|---:|
| **SegFormer-B0** | `nvidia/mit-b0` | `3,714,915` | `10 / 19` | `17,489 s` | `42.78 MiB` |
| **U-Net ResNet34** | `smp-hub/resnet34.imagenet` | `24,436,659` | `2 / 11` | `7,076.58 s` | `279.96 MiB` (Git LFS) |

- **SegFormer-B0 hyperparameters**: `encoder_lr = 6e-5`, `decoder_lr = 3e-4`, `AdamW` (`weight_decay = 0.01`), cosine schedule with `5%` warmup, `batch_size = 8`, `grad_accum_steps = 2` (effective batch `16`), FP16 AMP.
- **Temporal Unseen-Site SegFormer-B0 (`temporal_unseen_site_segformer_b0`)**: Fresh `nvidia/mit-b0` trained exclusively on `2018–2020` (`4,298` images / `74` groups, validated on `985` images / `22` groups, `7,087.43 s`, best epoch `9 / 18`) and selected as the frozen primary Phase 4E model.

---

## 7. Training Results & Evaluation Metrics

### 7.1 Independent Spatial Evaluation (`data/splits/spatial_test.csv`, 3,061 images, 30 groups)

| Model | Val FG mIoU | Test FG mIoU | Waste IoU (P / R) | Leachate IoU (P / R) | Pixel Acc |
|---|---:|---:|---|---|---:|
| All-Background Baseline | — | `0.000000` | `0.000000` | `0.000000` | `0.991817` |
| U-Net ResNet34 (Baseline) | `0.480057` | `0.604027` | `0.495986` (`0.6487` / `0.6781`) | `0.712068` (`0.8695` / `0.7973`) | `0.996063` |
| **SegFormer-B0 (Primary)** | **`0.538772`** | **`0.668216`** | **`0.544010`** (`0.6192` / `0.8175`) | **`0.792422`** (`0.9069` / `0.8626`) | **`0.996530`** |

Paired `leakage_group_id` cluster bootstrap (`n=30`, `2,000` reps): SegFormer-B0 outperforms U-Net ResNet34 by **+0.059569 FG mIoU** (`95% CI [+0.000592, +0.107449]`, `P(SegFormer > U-Net) = 0.9750`).

### 7.2 Forward Temporal Evaluation (`2018–2020` -> `2021–2023`, SegFormer-B0)

| Experiment | Train -> Test Scope | Val FG mIoU | Test FG mIoU [95% CI] | Test Waste IoU | Test Leachate IoU |
|---|---|---:|---|---:|---:|
| **Phase 4D.1 Unseen-Site** | `4,298` (`74` grp) -> `2,071` (`30` unseen grp) | `0.501936` | **`0.667011`** `[0.5685, 0.7428]` | `0.576484` | `0.757537` |
| **Phase 4D.2 Known-Site** | `5,297` (`105` grp) -> `8,169` (`124` grp) | `0.612863` | **`0.577180`** `[0.5285, 0.6262]` | `0.503908` | `0.650452` |

In Phase 4D.2, previously observed sites achieved `0.589757` FG mIoU (`6,806` images) vs `0.455214` on validation-only sites (`1,363` images).

### 7.3 Historical Multi-Temporal Change Detection (Phase 4E, `747` Pairs)

Evaluated using the frozen `temporal_unseen_site_segformer_b0` checkpoint ([PHASE_4E_CHANGE_DETECTION_REPORT.md](docs/PHASE_4E_CHANGE_DETECTION_REPORT.md)):

| Subset | Pairs | Net Change MAE (`m^2`) | RMSE (`m^2`) | Pearson `r` | Raw Dir Acc | Determinate (`%`) | Conditional Dir Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| **All Eligible (`Tier_A + Tier_B`)** | `608` | `39.22` | `224.47` | `0.9133` | `0.9359` | `582` (`95.72%`) | **`0.9622`** |
| **Tier B Only** | `600` | `23.04` | `118.72` | `0.9584` | `0.9350` | `574` (`95.67%`) | `0.9617` |
| **Tier A Only** | `8` | `1,252.45` | `1,665.08` | `0.9197` | `1.0000` | `8` (`100.0%`) | `1.0000` |
| **GT Waste-Containing (Eligible)** | `30` | `622.96` | `955.56` | `0.9274` | `0.8000` | `26` (`86.67%`) | `0.8077` |
| **No-GT-Waste (`background_only`)** | `578` | `8.92` | `74.91` | — | `0.9429` | `556` (`96.19%`) | `0.9694` (`3.06%` FP) |

- **Known failure mode**: Small GT waste piles (`< 250 m^2`, `5` pairs) exhibit negative bias (`-347.88 m^2`) and fail direction tracking (`0.20` raw / `0.00` conditional).
- **UTM Spatial Deduplication**: Bounded overlap-aware `EPSG:32630` site mosaicking across `5` sites prevented `1.415x` area overcounting on `SITE_0097` (`4,151.61` vs `2,934.64 m^2`) and `1.331x` on `SITE_0051`.

---

## 8. Trained Model Artifacts & Download Instructions

All 4 trained `best_checkpoint.pt` checkpoints are stored in `models/checkpoints/` via **Git LFS** (necessary because `unet_resnet34/best_checkpoint.pt` is `279.96 MiB`, exceeding GitHub's `100 MiB` standard file limit). See [MODEL_ARTIFACTS_GUIDE.md](docs/MODEL_ARTIFACTS_GUIDE.md) for SHA-256 checksums and selective download instructions.

```bash
git lfs install
git clone https://github.com/prathams-1224/Wastewatch_AI.git
cd Wastewatch_AI
git lfs pull
```

---

## 9. Installation

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Install GPU CUDA 12.6 + ML + geospatial dependencies:
pip install -r requirements-ml-cuda.txt

# Or CPU-only dependencies:
# pip install -r requirements-ml-cpu.txt
```

---

## 10. How to Run the Project

Note: Scripts requiring the WastePNOA imagery dataset expect the local authorized archive under `data/raw/wastepnoa` (see `configs/dataset.yaml`).

```bash
# Run automated verification test suite (requires .venv Python)
python -m pytest -v

# Audit WastePNOA imagery, prepare splits, and verify integrity (when raw data is present)
python ml/scripts/audit_wastepnoa.py
python ml/scripts/prepare_phase3_dataset.py

# Train SegFormer-B0 explicitly on GPU (--full-train guard prevents accidental CPU runs)
python ml/scripts/train_segmentation.py --config configs/training/spatial_segformer_pretrained_recommended.yaml --output-dir models/checkpoints/segformer_b0 --full-train

# Run Phase 4C.5 independent spatial evaluation / Phase 4D.1 temporal / Phase 4E change analysis
python ml/scripts/run_phase4c5_spatial_evaluation.py
python ml/scripts/run_phase4d1_temporal_unseen_site.py
python ml/scripts/run_phase4e_full_analysis.py
```

---

## 11. How to Perform Inference

Run deterministic single-tile inference using the frozen primary SegFormer-B0 checkpoint (`temporal_unseen_site_segformer_b0` or `segformer_b0`):

```python
import numpy as np
import torch
from PIL import Image

from ml.evaluation.change_detection import infer_single_image
from ml.models.model_factory import build_model
from ml.preprocessing.normalization import normalize_rgb_image
from ml.training.checkpointing import load_checkpoint
from ml.training.device import select_device

device = select_device(prefer_gpu=True)
model, model_cfg = build_model("configs/models/segformer_b0_pretrained.yaml", pretrained=False)
load_checkpoint(
    "models/checkpoints/temporal_unseen_site_segformer_b0/best_checkpoint.pt",
    model,
    expected_model_name="segformer_b0",
    expected_num_classes=3,
    map_location="cpu",
    restore_rng=False,
)
model.to(device)

rgb = np.array(Image.open("path/to/tile.tif").convert("RGB"), dtype=np.uint8)
norm = model_cfg["normalization"]
x = torch.from_numpy(normalize_rgb_image(rgb, norm["mean"], norm["std"])).permute(2, 0, 1).contiguous()

pred = infer_single_image(model, x, device=device, use_amp=(device.type == "cuda"))
mask = pred["pred"]    # HxW uint8 class IDs {0: Background, 1: Leachate pond, 2: Waste pile}
probs = pred["probs"]  # 3xHxW float32 class probabilities
```

---

## 12. Repository Folder Structure

```
Wastewatch_AI/
├── .env.example                 # Environment variable template (never commit .env)
├── .gitattributes               # Git LFS tracking for trained best_checkpoint.pt artifacts
├── .gitignore                   # Excludes raw imagery, splits, temp checkpoints, and caches
├── README.md                    # Project documentation and benchmark summary
├── requirements*.txt            # CUDA, CPU, ML, and audit pip requirements
├── configs/                     # Project, dataset, geospatial, model, and training YAML configs
├── data/
│   └── processed/historical_change/  # Final Phase 4E Parquet & GeoJSON exports (747 records)
├── docs/                        # Phase 0–4E reports, model cards, data contracts, LFS guide
├── geospatial/                  # Spatial indexing, registration audit, UTM mosaicking, temporal pairs
├── ml/
│   ├── datasets/                # Dataset manifests, split builders, PyTorch Dataset & Sampler
│   ├── evaluation/              # Spatial, geographic, bootstrap, and change-detection evaluators
│   ├── models/                  # SegFormer-B0, U-Net ResNet34, and model factory
│   ├── preprocessing/           # Normalization and augmentation specifications
│   ├── scripts/                 # Phase 2–4E audit, training, evaluation, and change scripts
│   └── training/                # Trainer, losses, device selection, checkpointing, reproducibility
├── models/checkpoints/          # Final trained checkpoints (Git LFS), configs, and training logs
├── reports/phase4{b,c,d,e}/     # Curated metrics JSON/CSV files and evaluation plots
├── tests/                       # 56 automated tests covering Phases 0–4E
├── backend/                     # Reserved for future API phase
├── frontend/                    # Reserved for future web UI phase
└── notebooks/                   # Reserved for exploratory notebooks
```
