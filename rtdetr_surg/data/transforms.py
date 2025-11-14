"""Augmentation and preprocessing utilities using Albumentations."""
from __future__ import annotations

from typing import Dict, Optional

import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_transforms(cfg: Optional[Dict]) -> Optional[callable]:
    """Create Albumentations transform pipeline from config dict."""
    if cfg is None:
        return None
    aug_list = []
    if cfg.get("resize"):
        resize = cfg["resize"]
        aug_list.append(
            A.Resize(height=resize["height"], width=resize["width"], interpolation=1)
        )
    if cfg.get("hflip", False):
        aug_list.append(A.HorizontalFlip(p=cfg["hflip"]))
    if cfg.get("vflip", False):
        aug_list.append(A.VerticalFlip(p=cfg["vflip"]))
    if cfg.get("color_jitter"):
        params = cfg["color_jitter"]
        aug_list.append(
            A.ColorJitter(
                brightness=params.get("brightness", 0.2),
                contrast=params.get("contrast", 0.2),
                saturation=params.get("saturation", 0.2),
                hue=params.get("hue", 0.1),
                p=params.get("p", 0.5),
            )
        )
    if cfg.get("blur"):
        aug_list.append(A.Blur(blur_limit=3, p=cfg["blur"].get("p", 0.1)))
    aug_list.append(A.Normalize())
    aug_list.append(ToTensorV2())
    return A.Compose(aug_list)
