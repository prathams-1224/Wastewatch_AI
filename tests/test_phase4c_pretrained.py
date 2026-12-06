"""Unit tests for Phase 4C.1 pretrained model configurations, factory, and initialization."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import segmentation_models_pytorch as smp
import torch
import yaml
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from ml.models.model_factory import build_model, count_parameters
from ml.training.checkpointing import load_checkpoint, save_checkpoint
from ml.training.losses import build_loss


def test_pretrained_and_scratch_configs_distinguished() -> None:
    sf_scratch = yaml.safe_load(Path("configs/models/segformer_b0.yaml").read_text(encoding="utf-8"))["model"]
    sf_pre = yaml.safe_load(Path("configs/models/segformer_b0_pretrained.yaml").read_text(encoding="utf-8"))["model"]
    un_scratch = yaml.safe_load(Path("configs/models/unet_resnet34.yaml").read_text(encoding="utf-8"))["model"]
    un_pre = yaml.safe_load(Path("configs/models/unet_resnet34_pretrained.yaml").read_text(encoding="utf-8"))["model"]

    assert sf_scratch.get("pretrained", False) is False
    assert sf_pre["pretrained"] is True
    assert sf_pre["pretrained_checkpoint"] == "nvidia/mit-b0"
    assert sf_pre["num_classes"] == 3

    assert un_scratch.get("pretrained", False) is False
    assert un_pre["pretrained"] is True
    assert un_pre["encoder_weights"] == "imagenet"
    assert un_pre["num_classes"] == 3

    tr_sf = yaml.safe_load(Path("configs/training/spatial_segformer_pretrained.yaml").read_text(encoding="utf-8"))["experiment"]
    tr_un = yaml.safe_load(Path("configs/training/spatial_unet_pretrained.yaml").read_text(encoding="utf-8"))["experiment"]
    assert tr_sf["pretrained"] is True
    assert tr_sf["model_config"] == "configs/models/segformer_b0_pretrained.yaml"
    assert tr_un["pretrained"] is True
    assert tr_un["model_config"] == "configs/models/unet_resnet34_pretrained.yaml"

    # Factory uses config's pretrained flag when pretrained=None, and preserves scratch=False
    m_sf_scratch, _ = build_model("configs/models/segformer_b0.yaml", pretrained=None)
    m_un_scratch, _ = build_model("configs/models/unet_resnet34.yaml", pretrained=None)
    assert m_sf_scratch.pretrained is False
    assert m_un_scratch.pretrained is False


def _fake_segformer_from_pretrained(*args, **kwargs):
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
        num_labels=3,
    )
    model = SegformerForSemanticSegmentation(cfg)
    with torch.no_grad():
        for p in model.segformer.parameters():
            p.fill_(0.05)
    loading_info = {
        "missing_keys": ["decode_head.classifier.weight", "decode_head.classifier.bias"],
        "unexpected_keys": ["classifier.weight", "classifier.bias"],
        "mismatched_keys": [],
        "error_msgs": [],
    }
    return model, loading_info


_REAL_SMP_UNET = smp.Unet


def _fake_smp_unet(*args, **kwargs):
    assert kwargs.get("encoder_weights") == "imagenet"
    model = _REAL_SMP_UNET(
        encoder_name=kwargs["encoder_name"],
        encoder_weights=None,
        in_channels=kwargs["in_channels"],
        classes=kwargs["classes"],
        activation=kwargs["activation"],
    )
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.fill_(0.05)
    return model


def test_pretrained_segformer_and_unet_offline(tmp_path: Path) -> None:
    x = torch.randn(1, 3, 64, 64)
    y = torch.zeros((1, 64, 64), dtype=torch.long)
    y[:, 8:24, 8:24] = 2
    y[:, 0, 0] = 255
    crit = build_loss({"name": "ce_plus_foreground_dice", "ce_weight": 0.5, "dice_weight": 0.5, "ignore_index": 255})

    with patch("ml.models.segformer.SegformerForSemanticSegmentation.from_pretrained", side_effect=_fake_segformer_from_pretrained):
        sf_model, sf_cfg = build_model("configs/models/segformer_b0_pretrained.yaml", pretrained=None, local_files_only=True)
    assert sf_model.pretrained is True
    assert sf_model.loading_info is not None
    assert "classifier.weight" in sf_model.loading_info["unexpected_keys"]
    assert any(k.startswith("decode_head.") for k in sf_model.loading_info["missing_keys"])
    assert all(torch.allclose(p, torch.full_like(p, 0.05)) for p in sf_model.model.segformer.parameters())
    assert all(p.requires_grad for p in sf_model.model.decode_head.parameters())

    with patch("ml.models.unet.smp.Unet", side_effect=_fake_smp_unet):
        un_model, un_cfg = build_model("configs/models/unet_resnet34_pretrained.yaml", pretrained=None)
    assert un_model.pretrained is True
    assert un_model.encoder_weights == "imagenet"
    assert all(torch.allclose(p, torch.full_like(p, 0.05)) for p in un_model.model.encoder.parameters())
    assert all(p.requires_grad for p in un_model.model.decoder.parameters())
    assert all(p.requires_grad for p in un_model.model.segmentation_head.parameters())

    for model, cfg, cfg_path in (
        (sf_model, sf_cfg, "configs/models/segformer_b0_pretrained.yaml"),
        (un_model, un_cfg, "configs/models/unet_resnet34_pretrained.yaml"),
    ):
        assert count_parameters(model)["trainable_parameters"] > 0
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(x)
        assert out.shape == (1, 3, 64, 64)
        loss = crit(out, y)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        opt.step()

        model.eval()
        with torch.no_grad():
            ref_before = model(x).clone()
        ckpt = tmp_path / f"{cfg['name']}.pt"
        save_checkpoint(ckpt, model, opt, None, None, epoch=0, global_step=1, best_val_score=0.0, metadata={"model_config": cfg})
        restored, _ = build_model(cfg_path, pretrained=False)
        load_checkpoint(ckpt, restored, expected_model_name=cfg["name"], expected_num_classes=3)
        restored.eval()
        with torch.no_grad():
            ref_after = restored(x)
        assert torch.allclose(ref_before, ref_after, atol=1e-6)
