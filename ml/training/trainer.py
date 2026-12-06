"""Reusable PyTorch training engine with gradient accumulation, AMP, early stopping, and CPU safety."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.evaluation.evaluator import evaluate_model
from ml.training.checkpointing import load_checkpoint, save_checkpoint


def _query_gpu_utilization_pct() -> float | None:
    """Query instantaneous GPU utilization via nvidia-smi if available."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay."""
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if total_steps > 1 else 0

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class SegmentationTrainer:
    """Shared training engine for SegFormer-B0 and U-Net ResNet34."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any | None,
        device: torch.device,
        output_dir: str | Path,
        metadata: dict[str, Any],
        grad_accum_steps: int = 1,
        grad_clip_norm: float | None = 1.0,
        use_amp: bool = False,
        patience: int = 8,
        max_steps: int | None = None,
        allow_full_training: bool = False,
        require_full_training_flag: bool = True,
    ) -> None:
        if require_full_training_flag and max_steps is None and not allow_full_training:
            raise RuntimeError(
                "Unrestricted full training blocked: pass allow_full_training=True (--full-train) or set max_steps."
            )

        self.model = model.to(device)
        self.criterion = criterion.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metadata = metadata
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.grad_clip_norm = grad_clip_norm
        self.use_amp = bool(use_amp and device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.patience = int(patience)
        self.max_steps = max_steps

        self.start_epoch = 0
        self.global_step = 0
        self.best_val_score = -1.0
        self.best_epoch = -1
        self.best_val_metrics: dict[str, Any] = {}
        self.history: list[dict[str, Any]] = []

    def resume_from(self, ckpt_path: str | Path) -> None:
        payload = load_checkpoint(
            ckpt_path,
            self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler if self.use_amp else None,
            map_location=self.device,
        )
        self.start_epoch = int(payload["epoch"]) + 1
        self.global_step = int(payload["global_step"])
        self.best_val_score = float(payload["best_val_score"])

    def _optimizer_step(self) -> None:
        if self.grad_clip_norm is not None:
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)

        if self.use_amp:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        self.optimizer.zero_grad(set_to_none=True)
        if self.scheduler is not None:
            self.scheduler.step()
        self.global_step += 1

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        max_epochs: int = 1,
        max_val_batches: int | None = None,
    ) -> dict[str, Any]:
        no_improve = 0
        csv_path = self.output_dir / "training_log.csv"
        json_path = self.output_dir / "training_log.json"

        for epoch in range(self.start_epoch, max_epochs):
            epoch_t0 = time.perf_counter()
            if hasattr(train_loader, "sampler") and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            batch_count = 0
            samples_seen = 0
            pending_accum = 0

            for batch in train_loader:
                if self.max_steps is not None and self.global_step >= self.max_steps:
                    break

                images = batch["image"].to(self.device, non_blocking=self.device.type == "cuda")
                masks = batch["mask"].to(self.device, non_blocking=self.device.type == "cuda")

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits = self.model(images)
                    loss = self.criterion(logits, masks)

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss encountered at step {self.global_step}: {loss.item()}")

                scaled_loss = loss / float(self.grad_accum_steps)
                if self.use_amp:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                running_loss += float(loss.item())
                batch_count += 1
                samples_seen += int(images.shape[0])
                pending_accum += 1

                if pending_accum >= self.grad_accum_steps:
                    self._optimizer_step()
                    pending_accum = 0

            # Flush incomplete accumulation window at epoch end
            if pending_accum > 0 and (self.max_steps is None or self.global_step < self.max_steps):
                self._optimizer_step()

            train_dur = max(1e-6, time.perf_counter() - epoch_t0)
            avg_train_loss = running_loss / max(1, batch_count)
            val_fg_miou = 0.0
            val_metrics: dict[str, Any] = {}
            if val_loader is not None:
                val_metrics = evaluate_model(
                    self.model,
                    val_loader,
                    self.device,
                    max_batches=max_val_batches,
                    criterion=self.criterion,
                    use_amp=self.use_amp,
                )
                val_fg_miou = float(val_metrics.get("foreground_miou") or 0.0)

            epoch_dur = time.perf_counter() - epoch_t0
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                peak_alloc_mib = round(torch.cuda.max_memory_allocated(self.device) / (1024 ** 2), 2)
                peak_res_mib = round(torch.cuda.max_memory_reserved(self.device) / (1024 ** 2), 2)
                gpu_util_pct = _query_gpu_utilization_pct()
            else:
                peak_alloc_mib = 0.0
                peak_res_mib = 0.0
                gpu_util_pct = None

            lrs = [float(pg["lr"]) for pg in self.optimizer.param_groups]
            per_cls = val_metrics.get("per_class", {})
            bg_cls = per_cls.get("background", {})
            leach_cls = per_cls.get("leachate", {})
            waste_cls = per_cls.get("waste", {})

            row = {
                "epoch": epoch,
                "global_step": self.global_step,
                "train_loss": round(avg_train_loss, 6),
                "val_loss": val_metrics.get("val_loss"),
                "val_foreground_miou": round(val_fg_miou, 6),
                "val_background_iou": bg_cls.get("iou"),
                "val_leachate_iou": leach_cls.get("iou"),
                "val_waste_iou": waste_cls.get("iou"),
                "val_leachate_precision": leach_cls.get("precision"),
                "val_leachate_recall": leach_cls.get("recall"),
                "val_waste_precision": waste_cls.get("precision"),
                "val_waste_recall": waste_cls.get("recall"),
                "encoder_lr": lrs[0] if lrs else None,
                "decoder_lr": lrs[1] if len(lrs) > 1 else (lrs[0] if lrs else None),
                "epoch_duration_sec": round(epoch_dur, 2),
                "train_samples_per_sec": round(samples_seen / train_dur, 2),
                "peak_allocated_vram_mib": peak_alloc_mib,
                "peak_reserved_vram_mib": peak_res_mib,
                "gpu_utilization_pct": gpu_util_pct,
                "early_stopping_counter": no_improve + 1 if val_fg_miou < self.best_val_score else 0,
            }
            self.history.append(row)

            # Save last checkpoint
            save_checkpoint(
                self.output_dir / "last_checkpoint.pt",
                self.model,
                self.optimizer,
                self.scheduler,
                self.scaler if self.use_amp else None,
                epoch,
                self.global_step,
                self.best_val_score,
                self.metadata,
            )

            # Best checkpoint selection by validation foreground mIoU
            if val_fg_miou >= self.best_val_score:
                self.best_val_score = val_fg_miou
                self.best_epoch = epoch
                self.best_val_metrics = val_metrics
                no_improve = 0
                save_checkpoint(
                    self.output_dir / "best_checkpoint.pt",
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    self.scaler if self.use_amp else None,
                    epoch,
                    self.global_step,
                    self.best_val_score,
                    self.metadata,
                )
            else:
                no_improve += 1

            # Flush logs after every epoch for live monitoring
            fieldnames = list(self.history[0].keys())
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.history)
            with json_path.open("w", encoding="utf-8") as fh:
                json.dump(self.history, fh, indent=2)

            if self.max_steps is not None and self.global_step >= self.max_steps:
                break
            if no_improve >= self.patience:
                break

        return {
            "epochs_run": len(self.history),
            "global_step": self.global_step,
            "best_epoch": self.best_epoch,
            "best_val_foreground_miou": self.best_val_score,
            "best_val_metrics": self.best_val_metrics,
            "history": self.history,
        }
