"""Unit tests for Phase 4A PyTorch datasets, samplers, models, losses, trainer, and checkpoints."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
import yaml
from PIL import Image
from rasterio.transform import from_origin
from torch.utils.data import DataLoader

from ml.datasets.torch_dataset import WastePNOATorchDataset
from ml.datasets.torch_sampler import WastePNOASampler
from ml.evaluation.evaluator import evaluate_model
from ml.models.model_factory import build_model, count_parameters
from ml.training.checkpointing import load_checkpoint, save_checkpoint
from ml.training.device import select_device
from ml.training.losses import build_loss
from ml.training.trainer import SegmentationTrainer


def test_torch_dataset_and_sampler(tmp_path: Path) -> None:
    for i in range(4):
        tif_p = tmp_path / f"img_{i}.tif"
        arr = np.full((4, 16, 16), 120, dtype=np.uint8)
        arr[3] = 255
        if i == 0:
            arr[3, 0, :2] = 0
        with rasterio.open(tif_p, "w", driver="GTiff", height=16, width=16, count=4, dtype="uint8", crs="EPSG:4326", transform=from_origin(-3.7, 40.4, 1e-4, 1e-4)) as dst:
            dst.write(arr)
        if i < 2:
            m = np.zeros((16, 16), dtype=np.uint8)
            m[2:6, 2:6] = 2
            Image.fromarray(m).save(tmp_path / f"lbl_{i}.png")

    df = pd.DataFrame(
        [
            {
                "sample_id": f"s{i}",
                "image_path": f"img_{i}.tif",
                "semantic_mask_path": f"lbl_{i}.png" if i < 2 else "",
                "annotation_status": "valid_foreground_annotation" if i < 2 else "valid_background_only",
                "leakage_group_id": f"LKG_{i}",
                "acquisition_year": 2020,
                "has_foreground": i < 2,
                "has_waste": i < 2,
                "has_leachate": False,
            }
            for i in range(4)
        ]
    )
    ds = WastePNOATorchDataset(df, workspace_root=tmp_path, augment=True, seed=42, expected_shape=(16, 16))
    item0 = ds[0]
    assert item0["image"].shape == (3, 16, 16)
    assert item0["image"].dtype == torch.float32
    assert item0["mask"].shape == (16, 16)
    assert item0["mask"].dtype == torch.int64
    assert int((item0["mask"] == 255).sum()) == 2

    s1 = list(WastePNOASampler(df, strategy="fg_50_bg_50", samples_per_epoch=6, seed=42))
    s2 = list(WastePNOASampler(df, strategy="fg_50_bg_50", samples_per_epoch=6, seed=42))
    assert s1 == s2


def test_models_losses_and_edge_cases() -> None:
    x = torch.randn(2, 3, 64, 64)
    for cfg_path in ("configs/models/segformer_b0.yaml", "configs/models/unet_resnet34.yaml"):
        model, _ = build_model(cfg_path, pretrained=False)
        params = count_parameters(model)
        assert params["total_parameters"] > 0
        out = model(x)
        assert out.shape == (2, 3, 64, 64)
        assert torch.isfinite(out).all()

    # Losses: normal, empty foreground, and all-invalid (255) batches
    logits = torch.randn(2, 3, 16, 16, requires_grad=True)
    for loss_name in ("ce_baseline", "ce_class_weighted", "ce_plus_foreground_dice", "focal_ablation"):
        cw = [0.1, 5.0, 5.0] if loss_name == "ce_class_weighted" else None
        crit = build_loss({"name": loss_name, "ignore_index": 255}, class_weights=cw)

        # Empty foreground
        y_bg = torch.zeros((2, 16, 16), dtype=torch.long)
        l_bg = crit(logits, y_bg)
        assert torch.isfinite(l_bg)

        # All-invalid batch
        y_inv = torch.full((2, 16, 16), 255, dtype=torch.long)
        l_inv = crit(logits, y_inv)
        assert torch.isfinite(l_inv)

        # Mixed valid + ignore
        y_mix = torch.zeros((2, 16, 16), dtype=torch.long)
        y_mix[:, 2:6, 2:6] = 2
        y_mix[:, 0, 0] = 255
        l_mix = crit(logits, y_mix)
        l_mix.backward()
        assert torch.isfinite(logits.grad).all()
        logits.grad.zero_()


def test_trainer_grad_accum_checkpoint_and_safeguard(tmp_path: Path) -> None:
    device = select_device(prefer_gpu=False, cpu_threads=2)
    assert device.type == "cpu"

    model, mcfg = build_model("configs/models/unet_resnet34.yaml", pretrained=False)
    crit = build_loss({"name": "ce_plus_foreground_dice", "ignore_index": 255})
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Full training safeguard blocks unrestricted run without flag
    with pytest.raises(RuntimeError):
        SegmentationTrainer(
            model, crit, opt, None, device, tmp_path / "blocked", {"model_config": mcfg},
            max_steps=None, allow_full_training=False, require_full_training_flag=True,
        )

    # Synthetic 3-sample loader with grad_accum_steps=2 (tests incomplete last window flush)
    class _SynDS(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 5
        def __getitem__(self, idx: int) -> dict:
            m = torch.zeros((64, 64), dtype=torch.long)
            m[8:20, 8:20] = 2
            return {
                "image": torch.randn(3, 64, 64),
                "mask": m,
                "sample_id": f"s{idx}",
                "leakage_group_id": "LKG_1",
                "acquisition_year": 2020,
            }

    loader = DataLoader(_SynDS(), batch_size=2, shuffle=False)
    trainer = SegmentationTrainer(
        model, crit, opt, None, device, tmp_path / "run", {"model_config": mcfg},
        grad_accum_steps=2, max_steps=2, allow_full_training=False, require_full_training_flag=True,
    )
    res = trainer.train(loader, loader, max_epochs=1, max_val_batches=1)
    assert res["global_step"] == 2
    assert (tmp_path / "run/best_checkpoint.pt").is_file()

    # Restore checkpoint and check deterministic equality
    model2, _ = build_model("configs/models/unet_resnet34.yaml", pretrained=False)
    load_checkpoint(tmp_path / "run/best_checkpoint.pt", model2, expected_model_name="unet_resnet34", expected_num_classes=3)
    model.eval()
    model2.eval()
    with torch.no_grad():
        inp = torch.randn(1, 3, 64, 64)
        assert torch.allclose(model(inp), model2(inp), atol=1e-6)

    ev = evaluate_model(model, loader, device, max_batches=1)
    assert "foreground_miou" in ev


TEXT_CHECK_EXTENSIONS = frozenset(
    {".yaml", ".yml", ".txt", ".csv", ".json", ".md", ".py", ".toml", ".ini", ".cfg"}
)


def _verify_file_sha256(path: Path, expected_sha256: str) -> bool:
    """Verify SHA-256 against raw bytes, with CRLF-to-LF fallback for recognized text files."""
    raw_bytes = path.read_bytes()
    if hashlib.sha256(raw_bytes).hexdigest() == expected_sha256:
        return True
    if path.suffix.lower() in TEXT_CHECK_EXTENSIONS:
        normalized_bytes = raw_bytes.replace(b"\r\n", b"\n")
        return hashlib.sha256(normalized_bytes).hexdigest() == expected_sha256
    return False


def test_frozen_split_integrity_and_portability() -> None:
    integ = pd.read_csv("data/metadata/dataset_integrity_manifest.csv")
    for r in integ.itertuples(index=False):
        p = Path(r.rel_path)
        assert p.is_file()
        assert _verify_file_sha256(p, r.sha256), f"SHA-256 mismatch for {r.rel_path}"

    smoke_cfg = yaml.safe_load(Path("configs/training/cpu_smoke_test.yaml").read_text(encoding="utf-8"))
    assert smoke_cfg["experiment"]["training"]["max_steps"] == 2


def test_checksum_newline_normalization_policy(tmp_path: Path) -> None:
    lf_content = b"project:\n  name: WasteWatch AI\n  seed: 42\n"
    crlf_content = lf_content.replace(b"\n", b"\r\n")
    altered_lf = b"project:\n  name: WasteWatch AI\n  seed: 43\n"
    altered_crlf = altered_lf.replace(b"\n", b"\r\n")
    expected_lf_hash = hashlib.sha256(lf_content).hexdigest()
    expected_crlf_hash = hashlib.sha256(crlf_content).hexdigest()

    lf_yaml = tmp_path / "sample_lf.yaml"
    crlf_yaml = tmp_path / "sample_crlf.yaml"
    altered_lf_yaml = tmp_path / "sample_altered_lf.yaml"
    altered_crlf_yaml = tmp_path / "sample_altered_crlf.yaml"
    lf_yaml.write_bytes(lf_content)
    crlf_yaml.write_bytes(crlf_content)
    altered_lf_yaml.write_bytes(altered_lf)
    altered_crlf_yaml.write_bytes(altered_crlf)

    assert _verify_file_sha256(lf_yaml, expected_lf_hash) is True
    assert _verify_file_sha256(crlf_yaml, expected_lf_hash) is True
    assert _verify_file_sha256(crlf_yaml, expected_crlf_hash) is True
    assert _verify_file_sha256(altered_lf_yaml, expected_lf_hash) is False
    assert _verify_file_sha256(altered_crlf_yaml, expected_lf_hash) is False

    # Binary files must only match raw SHA-256 and never undergo newline normalization
    for ext in (".tif", ".png", ".parquet", ".pt"):
        bin_file = tmp_path / f"binary{ext}"
        bin_file.write_bytes(crlf_content)
        assert _verify_file_sha256(bin_file, expected_crlf_hash) is True
        assert _verify_file_sha256(bin_file, expected_lf_hash) is False
