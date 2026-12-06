# Trained Model Artifacts & Git LFS Guide

## 1. Storage Strategy (Git LFS)

`models/checkpoints/unet_resnet34/best_checkpoint.pt` is **279.96 MiB** (`293,555,991` bytes, including `93.29 MiB` model weights plus optimizer/scheduler/scaler states), which exceeds GitHub's standard **100 MiB** per-file push limit.

To keep all four final trained models intact, reproducible with `ml/training/checkpointing.py::load_checkpoint`, and versioned alongside the code, all `models/checkpoints/*/best_checkpoint.pt` artifacts are tracked via **Git LFS** (`.gitattributes`). Resume checkpoints (`last_checkpoint.pt`) and intermediate pilot/smoke checkpoints are excluded via `.gitignore`.

## 2. Trained Checkpoints Inventory

| Checkpoint Path | Experiment / Role | Size | SHA-256 |
|---|---|---|---|
| `models/checkpoints/temporal_unseen_site_segformer_b0/best_checkpoint.pt` | Primary Phase 4D.1 unseen-site temporal & Phase 4E change model (`nvidia/mit-b0`, 3,714,915 params) | `42.78 MiB` | `b093a7f414006ee638775be86bef91a6ddf9721dd578254ce1615f7bcd477ff8` |
| `models/checkpoints/segformer_b0/best_checkpoint.pt` | Phase 4C.3 spatial segmentation (`nvidia/mit-b0`) | `42.78 MiB` | `762540cd2f25a0873fc56c7644059be7227ecb3ac491747a23d6825faf4da8e6` |
| `models/checkpoints/temporal_known_site_segformer_b0/best_checkpoint.pt` | Phase 4D.2 known-site temporal diagnostic (`nvidia/mit-b0`) | `42.78 MiB` | `f5b41ffc1d9498b1488c9bf4817617e20dea73cc9041d73f8d02aa15d3de49fe` |
| `models/checkpoints/unet_resnet34/best_checkpoint.pt` | Phase 4C.4 comparative CNN baseline (`smp-hub/resnet34.imagenet`, 24,436,659 params) | `279.96 MiB` | `4bdfca250d20a0a74fca866cfc5c6f9b3672d468b0a92aa94a58545a61103e` |

## 3. Downloading Checkpoints After Cloning

1. Install [Git LFS](https://git-lfs.com/) (`git lfs install`).
2. Clone the repository normally (or pull LFS objects afterward):

```bash
git clone https://github.com/prathams-1224/Wastewatch_AI.git
cd Wastewatch_AI
git lfs pull
```

To fetch only the primary temporal change-detection model without downloading the 279.96 MiB U-Net checkpoint:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/prathams-1224/Wastewatch_AI.git
cd Wastewatch_AI
git lfs pull --include="models/checkpoints/temporal_unseen_site_segformer_b0/best_checkpoint.pt"
```

## 4. Verifying & Running Inference from a Checkpoint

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

# Example 512x512 RGB patch -> 3-class mask (0=Background, 1=Leachate pond, 2=Waste pile)
rgb = np.array(Image.open("path/to/512x512_tile.tif").convert("RGB"), dtype=np.uint8)
norm = model_cfg["normalization"]
tensor = torch.from_numpy(normalize_rgb_image(rgb, norm["mean"], norm["std"])).permute(2, 0, 1).contiguous()
result = infer_single_image(model, tensor, device=device, use_amp=(device.type == "cuda"))
pred_mask = result["pred"]      # HxW uint8 class IDs {0, 1, 2}
class_probs = result["probs"]   # 3xHxW float32 softmax probabilities
```
