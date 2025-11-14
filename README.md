# RT-DETR-Surg

Real-time surgical video segmentation research scaffold built around RT-DETR with lightweight mask heads and temporal consistency regularization.

## Repo bootstrap commands (WSL)

```bash
mkdir -p rtdetr-surg && cd rtdetr-surg
python3 -m venv .venv && source .venv/bin/activate  # optional
git init
curl -o .gitignore https://raw.githubusercontent.com/github/gitignore/main/Python.gitignore
# or copy the provided .gitignore template from this repo
```

## Project structure

```
rtdetr_surg/
  models/
  data/
  trainers/
  utils/
configs/
scripts/
notebooks/
```

## Installation (Colab or local)

```bash
pip install -r requirements.txt
```

## Stage-1 Training

```bash
python scripts/train.py \
  --config configs/rtdetr_seg_base.yaml \
  --data-config configs/datasets_cholecseg_endoscapes.yaml \
  --run-name finetune_rtdetr_seg_640
```

> Data layout: each dataset root should contain `images/` and `masks/` folders with
> identical file names (e.g., `images/frame_001.png` and `masks/frame_001.png`).

## Stage-2 Temporal Consistency (placeholder)

```bash
python scripts/train_temp.py --config configs/rtdetr_seg_base.yaml \
  --clip-config configs/datasets_cholecseg_endoscapes.yaml \
  --checkpoint checkpoints/stage1/finetune_rtdetr_seg_640/best_miou.pt
```

## Evaluation

```bash
python scripts/eval.py --config configs/rtdetr_seg_base.yaml \
  --data-config configs/datasets_cholecseg_endoscapes.yaml \
  --split val \
  --checkpoint checkpoints/stage1/finetune_rtdetr_seg_640/best_miou.pt
```

## TensorBoard on Colab

```python
%load_ext tensorboard
%tensorboard --logdir runs
```

## Colab notebook

See `notebooks/colab_rtdetr_surg_starter.ipynb` for a ready-to-run workflow that clones the repo, installs dependencies, mounts datasets, launches training, and visualizes TensorBoard.

## Next steps

- Replace placeholder RT-DETR backbone with official implementation.
- Flesh out dataset readers for each surgical benchmark.
- Implement metric suite (mAP, temporal IoU) and inference scripts.
- Add dataloaders for unlabeled temporal clips for Stage-2 training.
