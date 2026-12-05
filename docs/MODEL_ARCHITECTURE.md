# Model Architectures

## 1. Shared Interface (`ml/models/model_factory.py`)
Both architectures expose an identical PyTorch `nn.Module` interface accepting `[B, 3, H, W]` `float32` ImageNet-normalized RGB tensors and returning raw logits `[B, 3, H, W]` (`0 = Background`, `1 = Leachate pond`, `2 = Waste pile`, `ignore_index = 255`).

## 2. SegFormer-B0 (`ml/models/segformer.py`)
- **Framework:** Hugging Face `transformers.SegformerForSemanticSegmentation` (MiT-B0 config: `depths=[2,2,2,2]`, `hidden_sizes=[32,64,160,256]`, `decoder_hidden_size=256`).
- **Parameters:** `3,714,915` total / `3,714,915` trainable.
- **Output Upsampling:** Bilinear interpolation (`align_corners=False`) from 1/4 decoder resolution to full `[B, 3, H, W]` input size.
- **Pretrained Backbone (GPU Phase):** `nvidia/mit-b0` (not downloaded in Phase 4A).

## 3. U-Net with ResNet34 (`ml/models/unet.py`)
- **Framework:** `segmentation_models_pytorch.Unet(encoder_name="resnet34", in_channels=3, classes=3, activation=None)`.
- **Parameters:** `24,436,659` total / `24,436,659` trainable.
- **Pretrained Backbone (GPU Phase):** `imagenet` (not downloaded in Phase 4A).
