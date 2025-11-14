"""RT-DETR based segmentation model with optional temporal consistency hooks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from torch import nn


@dataclass
class RTDetrSegConfig:
    """Configuration container for RTDetrSeg construction."""

    num_classes: int
    mask_dim: int = 256
    backbone_name: str = "rtdetr_resnet50"
    pretrained_weights: Optional[str] = None
    freeze_backbone: bool = False
    temporal_consistency: bool = False


class RTDetrSeg(nn.Module):
    """Wrapper around an RT-DETR detector with a lightweight mask head."""

    def __init__(self, cfg: RTDetrSegConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = self._build_backbone()
        self.mask_head = self._build_mask_head()
        self.temporal_module = self._build_temporal_module()

    def _build_backbone(self) -> nn.Module:
        """Construct or import the RT-DETR backbone.

        TODO: Integrate an actual RT-DETR implementation or import a third-party
        package. For now, this returns a placeholder module so the rest
        of the training code can be developed.
        """

        class PlaceholderBackbone(nn.Module):
            def __init__(self, num_classes: int) -> None:
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Conv2d(3, 32, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool2d(1),
                )
                self.cls_head = nn.Linear(32, num_classes)

            def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
                feats = self.encoder(x)
                pooled = feats.flatten(1)
                logits = self.cls_head(pooled)
                return {"pred_logits": logits, "encoder_feats": feats}

        backbone = PlaceholderBackbone(self.cfg.num_classes)
        return backbone

    def _build_mask_head(self) -> nn.Module:
        """Construct lightweight mask projection head."""
        # TODO: Replace with a learnable mask decoder once backbone hooked up.
        return nn.ConvTranspose2d(32, self.cfg.num_classes, kernel_size=2, stride=2)

    def _build_temporal_module(self) -> Optional[nn.Module]:
        """Optional lightweight temporal consistency block."""
        if not self.cfg.temporal_consistency:
            return None
        # TODO: Plug in optical-flow based warping or cross-frame attention module.
        return nn.Identity()

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Forward pass expecting a dict with key ``images``."""
        images = batch["images"]
        features = self.backbone(images)
        masks = self.mask_head(features["encoder_feats"])
        outputs = {
            "pred_logits": features["pred_logits"],
            "pred_masks": masks,
        }
        return outputs

    @classmethod
    def from_config(cls, cfg_dict: Dict[str, Any]) -> "RTDetrSeg":
        """Instantiate the model from a raw config dictionary."""
        cfg = RTDetrSegConfig(**cfg_dict)
        return cls(cfg)

    def load_pretrained(self, ckpt_path: str) -> None:
        """Utility for loading pretrained weights from disk."""
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        self.load_state_dict(checkpoint["model"], strict=False)
