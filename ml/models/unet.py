"""U-Net with ResNet34 encoder wrapper using Segmentation Models PyTorch."""

from __future__ import annotations

import os

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class UNetResNet34Segmentor(nn.Module):
    """U-Net (ResNet34 encoder) outputting raw logits [B, num_classes, H, W]."""

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: int = 3,
        pretrained: bool = False,
        encoder_weights: str = "imagenet",
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.pretrained = bool(pretrained)
        self.encoder_weights = encoder_weights if pretrained else None
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        if local_files_only:
            os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            self.model = smp.Unet(
                encoder_name="resnet34",
                encoder_weights=self.encoder_weights,
                in_channels=in_channels,
                classes=num_classes,
                activation=None,
            )
        finally:
            if local_files_only:
                if prev_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = prev_offline

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
