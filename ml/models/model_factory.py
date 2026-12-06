"""Shared model factory and parameter counting interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch.nn as nn
import yaml

from ml.models.segformer import SegFormerB0Segmentor
from ml.models.unet import UNetResNet34Segmentor


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_parameters": int(total), "trainable_parameters": int(trainable)}


def build_model(
    model_config_path: str | Path | dict[str, Any],
    pretrained: bool | None = None,
    local_files_only: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Instantiate SegFormer-B0 or U-Net ResNet34 from YAML config."""
    if isinstance(model_config_path, dict):
        cfg = model_config_path
    else:
        with Path(model_config_path).open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)

    mcfg = cfg["model"]
    name = mcfg["name"]
    num_classes = int(mcfg.get("num_classes", 3))
    ignore_index = int(mcfg.get("ignore_index", 255))
    use_pretrained = bool(mcfg.get("pretrained", False)) if pretrained is None else bool(pretrained)

    if name == "segformer_b0":
        id2label = {int(k): v for k, v in mcfg.get("id2label", {0: "Background", 1: "Leachate pond", 2: "Waste pile"}).items()}
        label2id = {k: int(v) for k, v in mcfg.get("label2id", {"Background": 0, "Leachate pond": 1, "Waste pile": 2}).items()}
        model: nn.Module = SegFormerB0Segmentor(
            num_classes=num_classes,
            ignore_index=ignore_index,
            pretrained=use_pretrained,
            pretrained_checkpoint=mcfg.get("pretrained_checkpoint", "nvidia/mit-b0"),
            pretrained_revision=mcfg.get("pretrained_revision"),
            local_files_only=local_files_only,
            id2label=id2label,
            label2id=label2id,
            align_corners=bool(mcfg.get("align_corners", False)),
        )
    elif name == "unet_resnet34":
        model = UNetResNet34Segmentor(
            num_classes=num_classes,
            in_channels=int(mcfg.get("in_channels", 3)),
            pretrained=use_pretrained,
            encoder_weights=mcfg.get("encoder_weights", "imagenet"),
            local_files_only=local_files_only,
        )
    else:
        raise ValueError(f"Unsupported model name: {name}")

    return model, mcfg
