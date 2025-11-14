"""Entry point for supervised Stage-1 finetuning of RTDetrSeg."""
from __future__ import annotations

import argparse
import pprint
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
    print("Loaded config:")
    pprint.pprint(cfg)
    set_random_seed(cfg["training"].get("seed", 42))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = RTDetrSeg.from_config(cfg["model"]).to(device)

    train_loader, val_loader = build_dataloaders(
        train_cfg=data_cfg["train"],
        val_cfg=data_cfg["val"],
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["training"].get("num_workers", 4),
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"].get("weight_decay", 0.0),
        betas=tuple(cfg["training"].get("betas", [0.9, 0.999])),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["training"]["epochs"] * max(1, len(train_loader)),
    )

    log_dir = Path(cfg.get("logging", {}).get("log_dir", "runs")) / args.run_name
    checkpoint_dir = Path(cfg["training"].get("checkpoint_dir", "checkpoints")) / args.run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    trainer = SupervisedTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        log_dir=str(log_dir),
        num_classes=cfg["model"]["num_classes"],
    )

    for epoch in range(cfg["training"]["epochs"]):
        metrics = trainer.train_one_epoch(
            epoch=epoch,
            dataloader=train_loader,
            val_loader=val_loader,
            checkpoint_dir=checkpoint_dir,
        )
        print(f"Epoch {epoch}: loss={metrics['loss']:.4f} mIoU={metrics['miou']:.4f} dice={metrics['dice']:.4f}")

    final_ckpt = checkpoint_dir / "final_model.pt"
    torch.save({"model": model.state_dict()}, final_ckpt)
    print(f"Training complete. Final checkpoint saved to {final_ckpt}")


if __name__ == "__main__":
    main()
