"""Stage-2 temporal consistency finetuning entry point."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from rtdetr_surg.models import RTDetrSeg
from rtdetr_surg.trainers import TemporalConsistencyTrainer
from rtdetr_surg.utils import set_random_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Temporal finetuning")
    parser.add_argument("--config", required=True, help="Model config YAML")
    parser.add_argument("--clip-config", required=True, help="Dataset config for video clips")
    parser.add_argument("--checkpoint", required=True, help="Supervised checkpoint path")
    parser.add_argument("--run-name", default="temporal_debug")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=5)
    return parser.parse_args()


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    set_random_seed(cfg.get("training", {}).get("seed", 42))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model = RTDetrSeg.from_config(cfg["model"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=False)
    model.to(device)

    # TODO: define a video clip dataset for unlabeled data.
    dataloader = torch.utils.data.DataLoader([], batch_size=1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"].get("learning_rate", 5e-5))
    trainer = TemporalConsistencyTrainer(
        model=model,
        optimizer=optimizer,
        device=device,
        log_dir=str(Path(cfg.get("logging", {}).get("log_dir", "runs")) / args.run_name),
    )
    checkpoint_dir = Path(cfg["training"].get("checkpoint_dir", "checkpoints/temporal")) / args.run_name
    trainer.train(dataloader=dataloader, epochs=args.epochs, checkpoint_dir=checkpoint_dir)


if __name__ == "__main__":
    main()
