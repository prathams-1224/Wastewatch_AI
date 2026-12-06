"""CLI entrypoint for future GPU segmentation training (blocked from unrestricted CPU runs)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from ml.datasets.torch_dataset import WastePNOATorchDataset
from ml.datasets.torch_sampler import WastePNOASampler
from ml.models.model_factory import build_model
from ml.training.device import select_device
from ml.training.losses import build_loss
from ml.training.reproducibility import set_deterministic_seed
from ml.training.trainer import SegmentationTrainer, build_warmup_cosine_scheduler


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WastePNOA semantic segmentation model.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("models/checkpoints/run"))
    parser.add_argument("--full-train", action="store_true", help="Required flag to launch full training.")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    with (WORKSPACE_ROOT / args.config).open("r", encoding="utf-8") as fh:
        exp_cfg = yaml.safe_load(fh)["experiment"]

    if exp_cfg["training"].get("require_full_training_flag", True) and args.max_steps is None and not args.full_train:
        raise SystemExit(
            "Refusing to start unrestricted full training without --full-train or --max-steps."
        )

    set_deterministic_seed(int(exp_cfg.get("seed", 42)))
    device = select_device(prefer_gpu=True, cpu_threads=exp_cfg["training"].get("cpu_threads"))

    model, model_cfg = build_model(
        WORKSPACE_ROOT / exp_cfg["model_config"],
        pretrained=bool(exp_cfg.get("pretrained", False)),
        local_files_only=bool(exp_cfg.get("local_files_only", False)),
    )
    norm = model_cfg["normalization"]
    target_size = tuple(exp_cfg["input_size"]) if exp_cfg.get("input_size") else None

    train_df = pd.read_csv(WORKSPACE_ROOT / exp_cfg["splits"]["train"])
    train_ds = WastePNOATorchDataset(
        train_df, WORKSPACE_ROOT, mean=norm["mean"], std=norm["std"], augment=True, seed=int(exp_cfg["seed"]), target_size=target_size
    )
    val_ds = WastePNOATorchDataset(
        exp_cfg["splits"]["validation"], WORKSPACE_ROOT, mean=norm["mean"], std=norm["std"], augment=False, target_size=target_size
    )

    samp_cfg = exp_cfg["sampling"]
    sampler = WastePNOASampler(
        train_df,
        strategy=samp_cfg["strategy"],
        max_group_oversample_factor=float(samp_cfg.get("max_group_oversample_factor", 3.0)),
        samples_per_epoch=samp_cfg.get("samples_per_epoch"),
        seed=int(exp_cfg["seed"]),
    )

    tr_cfg = exp_cfg["training"]
    nw = int(tr_cfg.get("num_workers", 0))
    pin_mem = bool(tr_cfg.get("pin_memory", device.type == "cuda"))
    dl_kwargs: dict = {"num_workers": nw, "pin_memory": pin_mem}
    if nw > 0:
        if tr_cfg.get("persistent_workers") is not None:
            dl_kwargs["persistent_workers"] = bool(tr_cfg["persistent_workers"])
        if tr_cfg.get("prefetch_factor") is not None:
            dl_kwargs["prefetch_factor"] = int(tr_cfg["prefetch_factor"])

    train_loader = DataLoader(train_ds, batch_size=int(tr_cfg["batch_size"]), sampler=sampler, **dl_kwargs)
    val_loader = DataLoader(val_ds, batch_size=int(tr_cfg["batch_size"]), shuffle=False, **dl_kwargs)

    criterion = build_loss(exp_cfg["loss"])
    opt_cfg = exp_cfg["optimizer"]
    base_lr = float(opt_cfg["lr"])
    wd = float(opt_cfg["weight_decay"])
    enc_lr = opt_cfg.get("encoder_lr")
    dec_lr = opt_cfg.get("decoder_lr")
    if enc_lr is not None and dec_lr is not None and hasattr(model, "model"):
        if model_cfg["name"] == "segformer_b0":
            enc_params = list(model.model.segformer.parameters())
            dec_params = list(model.model.decode_head.parameters())
        elif model_cfg["name"] == "unet_resnet34":
            enc_params = list(model.model.encoder.parameters())
            dec_params = list(model.model.decoder.parameters()) + list(model.model.segmentation_head.parameters())
        else:
            enc_params, dec_params = list(model.parameters()), []
        param_groups = [{"params": enc_params, "lr": float(enc_lr)}]
        if dec_params:
            param_groups.append({"params": dec_params, "lr": float(dec_lr)})
        optimizer = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=wd)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=wd)
    total_steps = max(1, (len(train_loader) // int(tr_cfg.get("grad_accum_steps", 1))) * int(tr_cfg["max_epochs"]))
    scheduler = build_warmup_cosine_scheduler(optimizer, total_steps, float(exp_cfg.get("scheduler", {}).get("warmup_ratio", 0.05)))

    trainer = SegmentationTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        output_dir=WORKSPACE_ROOT / args.output_dir,
        metadata={"model_config": model_cfg, "experiment": exp_cfg["name"]},
        grad_accum_steps=int(tr_cfg.get("grad_accum_steps", 1)),
        grad_clip_norm=tr_cfg.get("grad_clip_norm", 1.0),
        use_amp=bool(tr_cfg.get("amp", False)),
        patience=int(tr_cfg.get("early_stopping_patience", 8)),
        max_steps=args.max_steps or tr_cfg.get("max_steps"),
        allow_full_training=args.full_train,
        require_full_training_flag=bool(tr_cfg.get("require_full_training_flag", True)),
    )
    if args.resume:
        trainer.resume_from(WORKSPACE_ROOT / args.resume)

    res = trainer.train(train_loader, val_loader, max_epochs=int(tr_cfg["max_epochs"]))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
