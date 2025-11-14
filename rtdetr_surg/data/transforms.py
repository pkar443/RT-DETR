"""Albumentations augmentation pipelines for training/validation."""
from __future__ import annotations

from typing import Callable

import albumentations as A
import cv2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transform(image_size: int) -> Callable:
    """Return Albumentations transform pipeline for training."""
    return A.Compose(
        [
            A.LongestMaxSize(max_size=image_size),
            A.PadIfNeeded(image_size, image_size, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0),
            A.RandomCrop(height=image_size, width=image_size),
            A.HorizontalFlip(p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.8),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.15, rotate_limit=10, p=0.9, border_mode=cv2.BORDER_REFLECT101),
            A.MotionBlur(p=0.2),
            A.ElasticTransform(alpha=1.0, sigma=50, alpha_affine=20, border_mode=cv2.BORDER_REFLECT101, p=0.1),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
        ]
    )


def get_val_transform(image_size: int) -> Callable:
    """Return Albumentations transform pipeline for validation/test."""
    return A.Compose(
        [
            A.LongestMaxSize(max_size=image_size),
            A.PadIfNeeded(image_size, image_size, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0),
            A.CenterCrop(height=image_size, width=image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD, max_pixel_value=255.0),
        ]
    )
