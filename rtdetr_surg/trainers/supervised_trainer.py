"""Supervised training logic for RTDetrSeg."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from rtdetr_surg.models import RTDetrSeg


def compute_segmentation_metrics(
    preds: torch.Tensor, targets: torch.Tensor, num_classes: int
) -> Tuple[float, float]:
    """Compute mean IoU and Dice scores."""
    preds_classes = preds.argmax(dim=1)
    miou, dice = 0.0, 0.0
    for cls in range(num_classes):
        pred_mask = preds_classes == cls
        target_mask = targets == cls
        intersection = (pred_mask & target_mask).sum().item()
        union = (pred_mask | target_mask).sum().item() + 1e-6
        denom = pred_mask.sum().item() + target_mask.sum().item() + 1e-6
        miou += intersection / union
        dice += 2 * intersection / denom
    return miou / num_classes, dice / num_classes


class SupervisedTrainer:
    """Handles standard supervised finetuning."""

    def __init__(
        self,
        model: RTDetrSeg,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler | None,
        device: torch.device,
        log_dir: str,
        num_classes: int,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.num_classes = num_classes
        self.writer = SummaryWriter(log_dir=log_dir)
        self.global_step = 0
        self.best_miou = 0.0

    def _compute_loss(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Placeholder loss combining logits and masks.

        TODO: Replace with RT-DETR detection + mask losses.
        """
        logits = outputs["pred_logits"]
        masks = outputs["pred_masks"]
        target_masks = batch["masks"].to(self.device)
        cls_targets = target_masks.view(target_masks.size(0), -1).mean(dim=1)
        cls_targets = torch.clamp(cls_targets, 0, self.num_classes - 1).long()
        cls_loss = torch.nn.functional.cross_entropy(logits, cls_targets)
        resized_targets = torch.nn.functional.one_hot(
            target_masks, num_classes=self.num_classes
        ).permute(0, 3, 1, 2).float()
        resized_targets = torch.nn.functional.interpolate(
            resized_targets, size=masks.shape[-2:], mode="nearest"
        )
        mask_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            masks, resized_targets
        )
        return cls_loss + mask_loss

    def train_one_epoch(
        self,
        epoch: int,
        dataloader: DataLoader,
        val_loader: DataLoader,
        checkpoint_dir: Path,
    ) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        for batch in dataloader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            outputs = self.model(batch)
            loss = self._compute_loss(outputs, batch)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.optimizer.step()
            total_loss += loss.item()
            if self.scheduler:
                self.scheduler.step()
            self.writer.add_scalar("train/loss", loss.item(), self.global_step)
            self.global_step += 1
        val_metrics = self.validate(val_loader)
        avg_loss = total_loss / max(1, len(dataloader))
        self.writer.add_scalar("val/mIoU", val_metrics["miou"], epoch)
        self.writer.add_scalar("val/dice", val_metrics["dice"], epoch)
        self.writer.add_scalar("val/loss", val_metrics["loss"], epoch)
        if val_metrics["miou"] > self.best_miou:
            self.best_miou = val_metrics["miou"]
            self._save_checkpoint(checkpoint_dir / "best_miou.pt", epoch)
        return {"loss": avg_loss, **val_metrics}

    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        total_miou = 0.0
        total_dice = 0.0
        with torch.no_grad():
            for batch in dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(batch)
                loss = self._compute_loss(outputs, batch)
                total_loss += loss.item()
                probs = torch.softmax(outputs["pred_masks"], dim=1)
                miou, dice = compute_segmentation_metrics(
                    probs.detach(), batch["masks"], self.num_classes
                )
                total_miou += miou
                total_dice += dice
        size = max(1, len(dataloader))
        return {
            "loss": total_loss / size,
            "miou": total_miou / size,
            "dice": total_dice / size,
        }

    def _save_checkpoint(self, path: Path, epoch: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epoch": epoch,
                "best_miou": self.best_miou,
            },
            path,
        )
