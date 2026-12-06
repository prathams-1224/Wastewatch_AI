# Pretrained Weight Provenance

All pretrained weights are stored in the local user Hugging Face Hub cache outside the Git repository and are excluded from version control.

## 1. SegFormer-B0 Backbone (`nvidia/mit-b0`)

| Field | Verified Value |
| :--- | :--- |
| **Model Identifier** | `nvidia/mit-b0` |
| **Source URL** | `https://huggingface.co/nvidia/mit-b0` |
| **Revision / Commit Hash** | `80983a413c30d36a39c20203974ae7807835e2b4` |
| **Download Date** | `2026-12-05` |
| **Local Cache Location** | `%USERPROFILE%\.cache\huggingface\hub\models--nvidia--mit-b0\snapshots\80983a413c30d36a39c20203974ae7807835e2b4` |
| **Primary Weight File** | `pytorch_model.bin` |
| **Weight File Size** | `14,380,029` bytes (`~13.71 MiB`) |
| **SHA-256 Checksum** | `4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc` |
| **License & Attribution** | NVIDIA Source Code License (`license: other`, `NVlabs/SegFormer`; Xie et al., *"SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers"*, NeurIPS 2021) |
| **Initialization Method** | `SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b0", num_labels=3, ignore_mismatched_sizes=True, use_kernels=False)` — loads `192` encoder tensors (`segformer.encoder.*`), discards `2` ImageNet classification head keys (`classifier.weight`, `classifier.bias`), and newly initializes `16` `decode_head.*` tensors for 3-class segmentation (`0: Background`, `1: Leachate pond`, `2: Waste pile`). |

---

## 2. U-Net ResNet34 Encoder (`smp-hub/resnet34.imagenet`)

| Field | Verified Value |
| :--- | :--- |
| **Model Identifier** | `smp-hub/resnet34.imagenet` (via `segmentation_models_pytorch.Unet(..., encoder_name="resnet34", encoder_weights="imagenet")`) |
| **Source URL** | `https://huggingface.co/smp-hub/resnet34.imagenet` |
| **Revision / Commit Hash** | `7a57b34f723329ff020b3f8bc41771163c519d0c` |
| **Download Date** | `2026-12-05` |
| **Local Cache Location** | `%USERPROFILE%\.cache\huggingface\hub\models--smp-hub--resnet34.imagenet\snapshots\7a57b34f723329ff020b3f8bc41771163c519d0c` |
| **Primary Weight File** | `model.safetensors` |
| **Weight File Size** | `87,275,112` bytes (`~83.23 MiB`) |
| **SHA-256 Checksum** | `6549ccd46a2d20a0a74fca866cfc5c6f9b3672d468b0a92aa94a58545a61103e` |
| **License & Attribution** | ImageNet-1k pretrained ResNet34 weights distributed via `segmentation_models_pytorch` (`smp-hub`; He et al., *"Deep Residual Learning for Image Recognition"*, CVPR 2016) |
| **Initialization Method** | `smp.Unet(encoder_name="resnet34", encoder_weights="imagenet", in_channels=3, classes=3, activation=None)` — initializes `self.model.encoder` from ImageNet weights while preserving freshly initialized, trainable U-Net `decoder` and 3-class `segmentation_head`. |
