"""Dataset definitions for laparoscopic surgical segmentation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .transforms import build_transforms


@dataclass
class DatasetConfig:
    name: str
    root: str
    split_file: Optional[str] = None
    transforms: Optional[Dict] = None


class BaseSegmentationDataset(Dataset):
    """Shared logic for segmentation datasets."""

    def __init__(
        self,
        cfg: DatasetConfig,
        transforms: Optional[Callable] = None,
        image_suffix: str = ".png",
        mask_suffix: str = ".png",
    ) -> None:
        self.cfg = cfg
        self.root = Path(cfg.root)
        self.transforms = transforms
        self.image_suffix = image_suffix
        self.mask_suffix = mask_suffix
        self.samples = self._load_samples()

    def _load_samples(self) -> List[Tuple[Path, Path]]:
        """Read split file or infer pairs. Override per dataset if needed."""
        if self.cfg.split_file:
            split_path = Path(self.cfg.split_file)
            with open(split_path, "r", encoding="utf-8") as f:
                entries = json.load(f)
            return [
                (self.root / e["image"], self.root / e["mask"])
                for e in entries
            ]
        # TODO: Replace heuristic discovery with dataset-specific structure.
        images = sorted(self.root.glob(f"**/*{self.image_suffix}"))
        masks = [p.with_suffix(self.mask_suffix) for p in images]
        return list(zip(images, masks))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        image_path, mask_path = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)
        image_np = np.asarray(image)
        mask_np = np.asarray(mask)
        sample = {"image": image_np, "mask": mask_np}
        if self.transforms:
            sample = self.transforms(image=image_np, mask=mask_np)
            image_np = sample["image"]
            mask_np = sample["mask"]
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask_np).long()
        return {"images": image_tensor, "masks": mask_tensor}


class CholecSeg8kDataset(BaseSegmentationDataset):
    """CholecSeg8k dataset loader."""


class EndoscapesDataset(BaseSegmentationDataset):
    """Endoscapes dataset loader."""


class EndoVisDataset(BaseSegmentationDataset):
    """EndoVis instrument segmentation dataset loader."""


def build_dataset(cfg_dict: Dict) -> Dataset:
    """Factory for dataset given a config dictionary."""
    cfg = DatasetConfig(**cfg_dict)
    transforms = build_transforms(cfg.transforms)
    name = cfg.name.lower()
    mapping = {
        "cholecseg8k": CholecSeg8kDataset,
        "endoscapes": EndoscapesDataset,
        "endovis": EndoVisDataset,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dataset: {cfg.name}")
    dataset_cls = mapping[name]
    return dataset_cls(cfg=cfg, transforms=transforms)


def build_dataloaders(
    train_cfg: Dict,
    val_cfg: Dict,
    batch_size: int,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Utility to build train/val dataloaders."""
    train_ds = build_dataset(train_cfg)
    val_ds = build_dataset(val_cfg)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader
