"""Supervised trainer for RTDetrSeg."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter


def compute_semantic_metrics(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> Tuple[float, float]:
    """Compute mIoU and Dice across classes (ignoring background)."""
    miou_total = 0.0
    dice_total = 0.0
    denom_classes = max(1, num_classes)
    for cls in range(1, num_classes + 1):
        pred_mask = pred == cls
        target_mask = target == cls
        intersection = (pred_mask & target_mask).sum().item()
        union = (pred_mask | target_mask).sum().item() + 1e-6
        denom = pred_mask.sum().item() + target_mask.sum().item() + 1e-6
        miou_total += intersection / union
        dice_total += 2 * intersection / denom
    return miou_total / denom_classes, dice_total / denom_classes


class SupervisedTrainer:
    """Handles Stage-1 supervised finetuning with TensorBoard logging."""

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader,
        val_loader,
        device: torch.device,
        cfg: Dict,
        log_dir: str,
        checkpoint_dir: Path,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.cfg = cfg
        self.training_cfg = cfg["training"]
        self.num_classes = cfg["model"]["num_classes"]
        self.writer = SummaryWriter(log_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.training_cfg.get("learning_rate", 5e-4),
            weight_decay=self.training_cfg.get("weight_decay", 1e-4),
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.training_cfg.get("epochs", 50)
        )
        self.scaler = GradScaler(enabled=device.type == "cuda")
        self.global_step = 0
        self.best_miou = 0.0

    def train(self) -> None:
        epochs = self.training_cfg.get("epochs", 50)
        for epoch in range(epochs):
            train_stats = self._train_one_epoch()
            val_stats = self._evaluate()
            self.scheduler.step()
            self._log_epoch(epoch, train_stats, val_stats)
            if val_stats["miou"] > self.best_miou:
                self.best_miou = val_stats["miou"]
                self._save_checkpoint(epoch, best=True)
            print(
                f"Epoch {epoch+1}/{epochs} - loss: {train_stats.get('loss_total', 0):.4f} "
                f"val_mIoU: {val_stats['miou']:.4f} val_Dice: {val_stats['dice']:.4f}"
            )
        self._save_checkpoint(epochs, best=False)

    def _train_one_epoch(self) -> Dict[str, float]:
        self.model.train()
        metrics = defaultdict(float)
        for images, targets in self.train_loader:
            images = images.to(self.device, non_blocking=True)
            targets = self._move_targets(targets)
            self.optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=self.device.type == "cuda"):
                outputs = self.model(images, targets)
                loss = outputs["loss_total"]
            self.scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            for key, value in outputs.items():
                if key.startswith("loss"):
                    metrics[key] += value.item()
            self.global_step += 1
        num_batches = max(1, len(self.train_loader))
        return {k: v / num_batches for k, v in metrics.items()}

    def _evaluate(self) -> Dict[str, float]:
        self.model.eval()
        loss_tracker = defaultdict(float)
        total_miou = 0.0
        total_dice = 0.0
        with torch.no_grad():
            for images, targets in self.val_loader:
                images = images.to(self.device, non_blocking=True)
                targets = self._move_targets(targets)
                outputs = self.model(images, targets)
                for key, value in outputs.items():
                    if key.startswith("loss"):
                        loss_tracker[key] += value.item()
                pred_masks = torch.sigmoid(outputs["pred_masks"]) > 0.5
                semantic_pred = self._compose_semantic(pred_masks, outputs["pred_logits"])
                target_semantic = torch.stack([t["semantic_mask"] for t in targets]).to(self.device)
                miou, dice = compute_semantic_metrics(semantic_pred, target_semantic, self.num_classes)
                total_miou += miou
                total_dice += dice
        num_batches = max(1, len(self.val_loader))
        val_stats = {k: v / num_batches for k, v in loss_tracker.items()}
        val_stats["miou"] = total_miou / num_batches
        val_stats["dice"] = total_dice / num_batches
        return val_stats

    def _compose_semantic(self, pred_masks: torch.Tensor, pred_logits: torch.Tensor) -> torch.Tensor:
        scores = torch.softmax(pred_logits, dim=-1)[..., :-1]
        conf, labels = scores.max(dim=-1)
        b, q, h, w = pred_masks.shape
        semantic = torch.zeros((b, h, w), dtype=torch.long, device=pred_masks.device)
        for query in range(q):
            mask = pred_masks[:, query]
            label = labels[:, query] + 1
            score = conf[:, query]
            mask = mask & (score[:, None, None] > 0.3)
            semantic = torch.where(mask, label[:, None, None], semantic)
        return semantic

    def _log_epoch(self, epoch: int, train_stats: Dict[str, float], val_stats: Dict[str, float]) -> None:
        for key, value in train_stats.items():
            self.writer.add_scalar(f"train/{key}", value, epoch)
        for key, value in val_stats.items():
            self.writer.add_scalar(f"val/{key}", value, epoch)

    def _move_targets(self, targets: List[Dict[str, torch.Tensor]]) -> List[Dict[str, torch.Tensor]]:
        moved: List[Dict[str, torch.Tensor]] = []
        for target in targets:
            moved.append({k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in target.items()})
        return moved

    def _save_checkpoint(self, epoch: int, best: bool = False) -> None:
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epoch": epoch,
            "best_miou": self.best_miou,
        }
        path = self.checkpoint_dir / ("best.pt" if best else "last.pt")
        torch.save(state, path)
