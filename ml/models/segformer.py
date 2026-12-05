"""SegFormer-B0 semantic segmentation model wrapper using Hugging Face Transformers."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation


class SegFormerB0Segmentor(nn.Module):
    """SegFormer-B0 outputting raw full-resolution logits [B, num_classes, H, W]."""

    def __init__(
        self,
        num_classes: int = 3,
        ignore_index: int = 255,
        pretrained: bool = False,
        pretrained_checkpoint: str = "nvidia/mit-b0",
        id2label: dict[int, str] | None = None,
        label2id: dict[str, int] | None = None,
        align_corners: bool = False,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.align_corners = align_corners
        self.id2label = id2label or {0: "Background", 1: "Leachate pond", 2: "Waste pile"}
        self.label2id = label2id or {v: k for k, v in self.id2label.items()}

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                pretrained_checkpoint,
                num_labels=num_classes,
                id2label=self.id2label,
                label2id=self.label2id,
                semantic_loss_ignore_index=ignore_index,
                ignore_mismatched_sizes=True,
            )
        else:
            # Official MiT-B0 architecture configuration
            cfg = SegformerConfig(
                num_channels=3,
                num_encoder_blocks=4,
                depths=[2, 2, 2, 2],
                sr_ratios=[8, 4, 2, 1],
                hidden_sizes=[32, 64, 160, 256],
                patch_sizes=[7, 3, 3, 3],
                strides=[4, 2, 2, 2],
                num_attention_heads=[1, 2, 5, 8],
                mlp_ratios=[4, 4, 4, 4],
                decoder_hidden_size=256,
                num_labels=num_classes,
                id2label=self.id2label,
                label2id=self.label2id,
                semantic_loss_ignore_index=ignore_index,
            )
            self.model = SegformerForSemanticSegmentation(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        out = self.model(pixel_values=x)
        logits = F.interpolate(
            out.logits,
            size=(h, w),
            mode="bilinear",
            align_corners=self.align_corners,
        )
        return logits
