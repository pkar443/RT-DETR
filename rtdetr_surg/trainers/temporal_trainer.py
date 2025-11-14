"""Temporal consistency finetuning utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from rtdetr_surg.models import RTDetrSeg


class TemporalConsistencyTrainer:
    """Finetunes RTDetrSeg using unlabeled video clips."""

    def __init__(
        self,
        model: RTDetrSeg,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        log_dir: str,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.writer = SummaryWriter(log_dir=log_dir)
        self.global_step = 0

    def _compute_temporal_loss(self, outputs_curr: Dict, outputs_prev: Dict) -> torch.Tensor:
        """Placeholder for temporal consistency loss.

        TODO: Swap with optical-flow guided loss or consistency regularizer.
        """
        return torch.nn.functional.mse_loss(outputs_curr["pred_masks"], outputs_prev["pred_masks"].detach())

    def train(self, dataloader: DataLoader, epochs: int, checkpoint_dir: Path) -> None:
        self.model.train()
        prev_outputs: Dict | None = None
        for epoch in range(epochs):
            for batch in dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(batch)
                loss = 0.0
                if prev_outputs is not None:
                    loss = self._compute_temporal_loss(outputs, prev_outputs)
                else:
                    loss = outputs["pred_masks"].mean() * 0
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                prev_outputs = outputs
                self.writer.add_scalar("temporal/loss", loss.item(), self.global_step)
                self.global_step += 1
            self._save_checkpoint(checkpoint_dir / f"temporal_epoch_{epoch}.pt", epoch)

    def _save_checkpoint(self, path: Path, epoch: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.model.state_dict(), "epoch": epoch}, path)
