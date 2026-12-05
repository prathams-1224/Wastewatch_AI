"""U-Net with ResNet34 encoder wrapper using Segmentation Models PyTorch."""

from __future__ import annotations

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
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        weights = encoder_weights if pretrained else None
        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=weights,
            in_channels=in_channels,
            classes=num_classes,
            activation=None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
