"""Evaluation script computing mIoU, Dice, mAP, etc."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from rtdetr_surg.data import build_dataset
from rtdetr_surg.models import RTDetrSeg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RTDetrSeg")
    parser.add_argument("--config", required=True, help="Model config YAML")
    parser.add_argument("--data-config", required=True, help="Dataset config YAML")
    parser.add_argument("--split", default="val", help="Which split in the data config to evaluate")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint path")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_metrics(preds: torch.Tensor, targets: torch.Tensor, num_classes: int) -> dict:
    preds_classes = preds.argmax(dim=1)
    miou, dice = 0.0, 0.0
    for cls in range(num_classes):
        pred_mask = preds_classes == cls
        target_mask = targets == cls
        inter = (pred_mask & target_mask).sum().item()
        union = (pred_mask | target_mask).sum().item() + 1e-6
        denom = pred_mask.sum().item() + target_mask.sum().item() + 1e-6
        miou += inter / union
        dice += 2 * inter / denom
    return {"miou": miou / num_classes, "dice": dice / num_classes}


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    data_cfg = load_yaml(args.data_config)
    dataset_cfg = data_cfg[args.split]

    dataset = build_dataset(dataset_cfg)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)

    model = RTDetrSeg.from_config(cfg["model"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=False)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    total_metrics = {"miou": 0.0, "dice": 0.0}
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(batch)
            probs = torch.softmax(outputs["pred_masks"], dim=1)
            metrics = compute_metrics(probs, batch["masks"], cfg["model"]["num_classes"])
            for k, v in metrics.items():
                total_metrics[k] += v
    size = max(1, len(dataloader))
    averaged = {k: v / size for k, v in total_metrics.items()}
    print("Evaluation metrics:")
    for k, v in averaged.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
