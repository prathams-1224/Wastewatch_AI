# Model Card — WasteWatch AI U-Net ResNet34 Spatial Baseline Model

## 1. Model Details
- **Model Name:** U-Net ResNet34 (`unet_resnet34`)
- **Role:** Comparative CNN baseline (retained alongside primary SegFormer-B0 model)
- **Architecture:** U-Net decoder with ResNet-34 backbone (`segmentation_models_pytorch`)
- **Pretrained Initialization:** `smp-hub/resnet34.imagenet` (HuggingFace revision `7a57b34f723329ff020b3f8bc41771163c519d0c`), 3-class semantic head (`0=Background`, `1=Leachate`, `2=Waste`)
- **Parameters:** 24,436,659
- **Checkpoint:** `models/checkpoints/unet_resnet34/best_checkpoint.pt` (`293,555,991` bytes / `279.96 MiB`, SHA-256 `4bdfca250d7a9b3730e4ba257fd7bf4e0e156f43f2c5795f94c2cc6b224ca4be`)
- **Configs:** `configs/models/unet_resnet34_pretrained.yaml`, `configs/training/spatial_unet_pretrained_recommended.yaml`

---

## 2. Intended Use
- **Primary Role:** Benchmark CNN comparative architecture for validating SegFormer-B0 spatial gains and cross-checking multitemporal predictions in `spatial_test` evaluations.
- **Not Selected as Primary Production Model:** Lower overall validation (`0.480057` vs `0.538772`) and independent test (`0.604027` vs `0.668216`) foreground mIoU, higher waste miss rate (`25.40%` zero-TP waste patches vs `14.29%`), and 6.58x larger parameter footprint.

---

## 3. Training Procedure & Data
- **Training Split:** `data/splits/spatial_train.csv`
- **Validation Split:** `data/splits/spatial_validation.csv`
- **Sampling Strategy:** `fg_40_bg_60` (`foreground_target_ratio = 0.40`, `max_group_oversample_factor = 3.0`)
- **Optimization:** AdamW (`encoder_lr = 1e-4`, `decoder_lr = 3e-4`, `weight_decay = 0.01`), cosine schedule with 5% warmup, AMP enabled, `batch_size = 8`, `grad_accum_steps = 2`.
- **Loss Function:** `ce_plus_foreground_dice` (`ce_weight = 0.5`, `dice_weight = 0.5`, `ignore_index = 255`).
- **Training Outcome:** Completed 11 epochs; best checkpoint restored from **epoch 2** (`training_duration_sec = 7,076.58`).

---

## 4. Quantitative Performance (Validation vs. Independent Spatial Test)

### 4.1 Validation Selection Metrics (`data/splits/spatial_validation.csv`)
- Validation Foreground mIoU: **0.480057**
- Validation Waste IoU: **0.323767** (Precision `0.704796`, Recall `0.374561`)
- Validation Leachate IoU: **0.636346**

### 4.2 Independent Held-Out Spatial Test Metrics (`data/splits/spatial_test.csv`, 3,061 images, 30 groups)
- **Foreground mIoU:** **0.604027** (2,000-rep group bootstrap mean `0.6012`, 95% CI `[0.5235, 0.6740]`)
- **All-Class mIoU:** **0.734700**
- **Overall Pixel Accuracy:** **0.996063**
- **Leachate (`1`):** IoU **0.712068**, F1 **0.831822**, Precision **0.869476**, Recall **0.797294**
- **Waste (`2`):** IoU **0.495986**, F1 **0.663089**, Precision **0.648746**, Recall **0.678081**
- **Background (`0`):** IoU **0.996046**, Background FPR **0.001869**
- **Physical Area Error (Patch-Level Geodesic):** Waste MAE **44.23 m^2** (nonzero-ref median relative error **45.00%**), Leachate MAE **26.48 m^2** (nonzero-ref median relative error **9.04%**).

---

## 5. Computational Efficiency (RTX 4060 8 GB / CPU)
- **GPU `bs=1` latency:** `11.79 ms` (faster single-frame GPU latency than SegFormer due to shallower sequential layers)
- **GPU `bs=8` model throughput:** `148.01 samples/s` (`54.05 ms` per batch); end-to-end test throughput `47.60 samples/s`
- **GPU peak allocated VRAM (inference):** `895.47 MiB` (`1,348.00 MiB` reserved)
- **CPU `bs=1` latency (bounded benchmark):** `203.91 ms` (1.49x slower than SegFormer on CPU)

---

## 6. Known Limitations & Comparative Behavior
1. **High Waste Miss Rate:** Zero true-positive detections on **48 / 189 (25.40%)** ground-truth waste images in `spatial_test` (missed waste area median `155.54 m^2`, p90 `1,406.90 m^2`).
2. **Higher Background-Only Patch False-Positive Count:** Flags waste on **216 / 2,757 (7.83%)** background-only patches and leachate on `71` patches, despite slightly lower pixel-level background FPR (`0.001869` vs `0.002202`) because detections are fragmented rather than spatially coherent.
3. **Weak Medium/Small Component Recall:** Drops from `0.6484` waste IoU on large components (`>5000px`) to `0.3202` on medium (`500–5000px`) and `0.0285` on small (`<500px`).
4. **Early Stopping Behavior:** Peaked at epoch 2 on validation, indicating faster overfitting on high-capacity ResNet34 decoder weights under class imbalance compared to MiT-B0.
