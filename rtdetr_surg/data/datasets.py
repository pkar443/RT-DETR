"""Dataset utilities for laparoscopic surgical segmentation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from .transforms import get_train_transform, get_val_transform

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".bmp"}


@dataclass
class DatasetConfig:
    name: str
    root: str
    split: str = "train"
    num_classes: int = 4
    image_size: int = 640


class BaseSurgicalDataset(Dataset):
    """Shared logic for surgical segmentation datasets."""

    def __init__(
        self,
        cfg: DatasetConfig,
        is_train: bool,
    ) -> None:
        self.cfg = cfg
        self.root = Path(cfg.root)
        self.images_dir = self.root / "images"
        self.masks_dir = self.root / "masks"
        self.image_paths = self._load_files()
        self.transforms = get_train_transform(cfg.image_size) if is_train else get_val_transform(cfg.image_size)

    def _load_files(self) -> List[Path]:
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Missing images directory: {self.images_dir}")
        files = [p for p in sorted(self.images_dir.glob("**/*")) if p.suffix.lower() in ALLOWED_IMAGE_EXTS]
        if not files:
            raise RuntimeError(f"No images found in {self.images_dir}")
        return files

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        image_path = self.image_paths[idx]
        mask_path = self._resolve_mask_path(image_path)
        image = np.array(Image.open(image_path).convert("RGB"))
        mask = np.array(Image.open(mask_path))
        augmented = self.transforms(image=image, mask=mask)
        image = augmented["image"].astype(np.float32)
        mask = augmented["mask"].astype(np.int64)
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous()
        target = self._build_target(mask)
        target["image_id"] = torch.tensor([idx], dtype=torch.int64)
        return image_tensor, target

    def _resolve_mask_path(self, image_path: Path) -> Path:
        candidate = self.masks_dir / image_path.name
        if candidate.exists():
            return candidate
        fallback = self.masks_dir / f"{image_path.stem}.png"
        if not fallback.exists():
            raise FileNotFoundError(f"Mask not found for {image_path.name} in {self.masks_dir}")
        return fallback

    def _build_target(self, mask: np.ndarray) -> Dict[str, torch.Tensor]:
        masks, boxes, labels = [], [], []
        h, w = mask.shape
        unique_ids = np.unique(mask)
        unique_ids = [uid for uid in unique_ids if uid > 0]
        for cls_id in unique_ids:
            binary = (mask == cls_id).astype(np.uint8)
            if binary.sum() == 0:
                continue
            ys, xs = np.where(binary)
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()
            cx = ((x_min + x_max) / 2.0) / w
            cy = ((y_min + y_max) / 2.0) / h
            bw = (x_max - x_min + 1) / w
            bh = (y_max - y_min + 1) / h
            masks.append(torch.from_numpy(binary.astype(np.float32)))
            boxes.append(torch.tensor([cx, cy, bw, bh], dtype=torch.float32))
            labels.append(torch.tensor(cls_id - 1, dtype=torch.int64))
        if masks:
            masks_tensor = torch.stack(masks)
            boxes_tensor = torch.stack(boxes)
            labels_tensor = torch.stack(labels)
        else:
            masks_tensor = torch.zeros((0, h, w), dtype=torch.float32)
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "masks": masks_tensor,
            "semantic_mask": torch.from_numpy(mask.astype(np.int64)),
        }
        return target


class CholecSegEndoscapesDataset(BaseSurgicalDataset):
    """Generic dataset for CholecSeg8k and Endoscapes folder structure."""


class EndoVisDataset(BaseSurgicalDataset):
    """Dataset for EndoVis evaluation splits."""


def _build_dataset(cfg: Dict, split: str) -> Dataset:
    ds_cfg = DatasetConfig(
        name=cfg.get("name", split),
        root=cfg["root"],
        split=split,
        num_classes=cfg.get("num_classes", 4),
        image_size=cfg.get("image_size", 640),
    )
    is_train = split == "train"
    name = ds_cfg.name.lower()
    if name in {"cholecseg8k", "endoscapes", "cholecseg"}:
        return CholecSegEndoscapesDataset(ds_cfg, is_train=is_train)
    if name == "endovis":
        return EndoVisDataset(ds_cfg, is_train=is_train)
    raise ValueError(f"Unsupported dataset: {ds_cfg.name}")


def _collate_fn(batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]) -> Tuple[torch.Tensor, List[Dict[str, torch.Tensor]]]:
    images = torch.stack([sample[0] for sample in batch], dim=0)
    targets = []
    for _, target in batch:
        moved = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in target.items()}
        targets.append(moved)
    return images, targets


def build_dataloaders(
    data_cfg: Dict,
    batch_size: int,
    num_workers: int = 4,
    pin_memory: bool = True,
    image_size: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Build train/val/test dataloaders from config dictionaries."""
    splits = {}
    for split_name in ["train", "val", "test"]:
        if split_name in data_cfg:
            split_cfg = dict(data_cfg[split_name])
            if image_size is not None:
                split_cfg.setdefault("image_size", image_size)
            splits[split_name] = _build_dataset(split_cfg, split=split_name)
    if "train" not in splits or "val" not in splits:
        raise ValueError("Both train and val splits must be provided in the data config")
    train_loader = DataLoader(
        splits["train"],
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=_collate_fn,
    )
    val_loader = DataLoader(
        splits["val"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=_collate_fn,
    )
    test_loader = None
    if "test" in splits:
        test_loader = DataLoader(
            splits["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=_collate_fn,
        )
    return train_loader, val_loader, test_loader
