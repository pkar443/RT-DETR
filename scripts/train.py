"""Entry point for supervised Stage-1 finetuning of RTDetrSeg."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from rtdetr_surg.data import build_dataloaders
from rtdetr_surg.models import RTDetrSeg
from rtdetr_surg.trainers import SupervisedTrainer
from rtdetr_surg.utils import set_random_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RTDetrSeg")
    parser.add_argument("--config", type=str, required=True, help="Model/training config")
    parser.add_argument("--data-config", type=str, required=True, help="Dataset config")
    parser.add_argument("--run-name", type=str, default="debug", help="TensorBoard run name")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    return parser.parse_args()


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    data_cfg = load_yaml(args.data_config)
    set_random_seed(cfg["training"].get("seed", 42))

    device_name = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    model = RTDetrSeg.from_config(cfg["model"]).to(device)

    image_size_cfg = cfg["training"].get("image_size", 640)
    if isinstance(image_size_cfg, (list, tuple)):
        image_size = int(image_size_cfg[0])
    else:
        image_size = int(image_size_cfg)

    train_loader, val_loader, _ = build_dataloaders(
        data_cfg=data_cfg,
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["training"].get("num_workers", 4),
        pin_memory=True,
        image_size=image_size,
    )

    log_dir = Path(cfg.get("logging", {}).get("log_dir", "runs")) / args.run_name
    checkpoint_dir = Path(cfg["training"].get("checkpoint_dir", "checkpoints")) / args.run_name

    trainer = SupervisedTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        cfg=cfg,
        log_dir=str(log_dir),
        checkpoint_dir=checkpoint_dir,
    )
    trainer.train()


if __name__ == "__main__":
    main()
