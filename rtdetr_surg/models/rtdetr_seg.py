"""Ultralytics RT-DETR backbone with prototype-based mask head for segmentation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn
import torch.nn.functional as F
from torchvision.ops import generalized_box_iou

from ultralytics import RTDETR


@dataclass
class RTDetrSegConfig:
    """Configuration container for RTDetrSeg construction."""

    num_classes: int
    input_size: int = 640
    num_queries: int = 300
    num_prototypes: int = 32
    pretrained_variant: str = "rtdetr-l.pt"
    freeze_backbone: bool = False
    eos_coef: float = 0.1
    bbox_loss_coef: float = 5.0
    giou_loss_coef: float = 2.0
    mask_bce_coef: float = 1.0
    mask_dice_coef: float = 1.0
    cls_loss_coef: float = 1.0


class RTDetrSeg(nn.Module):
    """Wrapper around Ultralytics RT-DETR with a lightweight prototype mask head."""

    def __init__(
        self,
        cfg: RTDetrSegConfig,
        body_layers: List[nn.Module],
        head_module: nn.Module,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.body = nn.ModuleList(body_layers)
        self.head = head_module
        self.head_indices = getattr(self.head, "f", [])
        self.prototype_source = self.head_indices[0] if self.head_indices else None
        self.hidden_dim = getattr(self.head.decoder, "hidden_dim", 256)

        proto_in_channels = getattr(self.head.input_proj[0][0], "in_channels", 256)
        self.proto_net = nn.Sequential(
            nn.Conv2d(proto_in_channels, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, cfg.num_prototypes, kernel_size=1),
        )
        self.coeff_head = nn.Linear(self.hidden_dim, cfg.num_prototypes)

        if cfg.freeze_backbone:
            for param in self.body.parameters():
                param.requires_grad = False

        matcher = HungarianMatcher(
            cost_class=cfg.cls_loss_coef,
            cost_bbox=cfg.bbox_loss_coef,
            cost_giou=cfg.giou_loss_coef,
            cost_mask=cfg.mask_bce_coef,
            cost_dice=cfg.mask_dice_coef,
        )
        weight_dict = {
            "loss_ce": cfg.cls_loss_coef,
            "loss_bbox": cfg.bbox_loss_coef,
            "loss_giou": cfg.giou_loss_coef,
            "loss_mask_bce": cfg.mask_bce_coef,
            "loss_mask_dice": cfg.mask_dice_coef,
        }
        self.criterion = SetCriterion(
            num_classes=cfg.num_classes,
            matcher=matcher,
            weight_dict=weight_dict,
            eos_coef=cfg.eos_coef,
        )

        self._decoder_hidden: Optional[Tensor] = None
        if hasattr(self.head, "decoder") and getattr(self.head.decoder, "layers", None):
            self.head.decoder.layers[-1].register_forward_hook(self._cache_decoder_hidden)

    def _cache_decoder_hidden(self, module: nn.Module, inputs: Tuple[Tensor, ...], output: Tensor) -> None:
        self._decoder_hidden = output

    def _gather_layer_outputs(self, images: Tensor) -> Dict[int, Tensor]:
        outputs: Dict[int, Tensor] = {-1: images}
        x: Tensor = images
        for module in self.body:
            if module.f != -1:
                if isinstance(module.f, int):
                    inp = outputs[module.f]
                else:
                    inp = [outputs[idx] if idx != -1 else images for idx in module.f]
            else:
                inp = x
            x = module(inp)
            outputs[module.i] = x
        return outputs

    def forward(
        self, images: Tensor, targets: Optional[List[Dict[str, Tensor]]] = None
    ) -> Dict[str, Tensor]:
        layer_outputs = self._gather_layer_outputs(images)
        if not self.head_indices:
            raise RuntimeError("Head feature indices are not defined for RT-DETR head")
        head_inputs = [layer_outputs[idx] if idx != -1 else images for idx in self.head_indices]

        # Force decoder to run in inference mode for consistent outputs
        head_training_state = self.head.training
        self.head.train(False)
        head_out = self.head(head_inputs, batch=None)
        self.head.train(head_training_state)

        if isinstance(head_out, tuple) and len(head_out) == 2:
            _, aux = head_out
            dec_bboxes, dec_scores = aux[0], aux[1]
        else:
            dec_bboxes, dec_scores = head_out[0], head_out[1]

        pred_boxes = dec_bboxes[-1]
        pred_logits = dec_scores[-1]

        if self.prototype_source is None:
            raise RuntimeError("Prototype source index is undefined")
        proto_feats = layer_outputs[self.prototype_source]
        prototypes = self.proto_net(proto_feats)
        if self._decoder_hidden is None:
            raise RuntimeError("Decoder hidden states were not captured")
        coeffs = self.coeff_head(self._decoder_hidden)
        pred_masks = self._combine_masks(coeffs, prototypes, images.shape[-2:])
        self._decoder_hidden = None

        outputs: Dict[str, Tensor] = {
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
            "pred_masks": pred_masks,
        }

        if targets is not None:
            losses = self.criterion(outputs, targets)
            outputs.update(losses)
        return outputs

    def _combine_masks(self, coeffs: Tensor, prototypes: Tensor, target_size: Tuple[int, int]) -> Tensor:
        mask_logits = torch.einsum("bqp,bphw->bqhw", coeffs, prototypes)
        return F.interpolate(mask_logits, size=target_size, mode="bilinear", align_corners=False)

    @classmethod
    def from_config(cls, cfg_dict: Dict[str, Any]) -> "RTDetrSeg":
        cfg = RTDetrSegConfig(**cfg_dict)
        pretrained = RTDETR(cfg.pretrained_variant)
        detector_model = pretrained.model
        modules = list(detector_model.model)
        body_layers = modules[:-1]
        head = modules[-1]
        model = cls(cfg, body_layers, head)
        del pretrained
        return model

    def load_pretrained_backbone(self) -> None:
        pretrained = RTDETR(self.cfg.pretrained_variant)
        detector_model = pretrained.model
        modules = list(detector_model.model)
        with torch.no_grad():
            for target, source in zip(self.body, modules[:-1]):
                target.load_state_dict(source.state_dict(), strict=False)
            self.head.load_state_dict(modules[-1].state_dict(), strict=False)
        del pretrained


class HungarianMatcher(nn.Module):
    """Computes the optimal assignment between targets and predictions."""

    def __init__(
        self,
        cost_class: float = 1.0,
        cost_bbox: float = 5.0,
        cost_giou: float = 2.0,
        cost_mask: float = 1.0,
        cost_dice: float = 1.0,
    ) -> None:
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice

    @torch.no_grad()
    def forward(self, outputs: Dict[str, Tensor], targets: List[Dict[str, Tensor]]) -> List[Tuple[Tensor, Tensor]]:
        bs, num_queries = outputs["pred_logits"].shape[:2]
        out_prob = outputs["pred_logits"].sigmoid()
        out_bbox = outputs["pred_boxes"]
        out_masks = outputs["pred_masks"]

        indices: List[Tuple[Tensor, Tensor]] = []
        for b in range(bs):
            tgt_ids = targets[b]["labels"]
            tgt_bbox = targets[b]["boxes"]
            tgt_masks = targets[b]["masks"].float()
            if tgt_ids.numel() == 0:
                indices.append((torch.as_tensor([], dtype=torch.int64), torch.as_tensor([], dtype=torch.int64)))
                continue

            cost_class = -out_prob[b][:, tgt_ids]
            cost_bbox = torch.cdist(out_bbox[b], tgt_bbox, p=1)
            cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox[b]), box_cxcywh_to_xyxy(tgt_bbox))

            pred_masks = torch.sigmoid(out_masks[b])
            pred_masks = F.interpolate(pred_masks.unsqueeze(1), size=(64, 64), mode="bilinear", align_corners=False).flatten(2)
            tgt_masks_resized = F.interpolate(tgt_masks.unsqueeze(1), size=(64, 64), mode="nearest").flatten(2)
            cost_mask = batch_sigmoid_ce_loss(pred_masks, tgt_masks_resized)
            cost_dice = batch_dice_loss(pred_masks, tgt_masks_resized)

            total_cost = (
                self.cost_bbox * cost_bbox
                + self.cost_class * cost_class
                + self.cost_giou * cost_giou
                + self.cost_mask * cost_mask
                + self.cost_dice * cost_dice
            )
            total_cost = total_cost.cpu()
            row_ind, col_ind = linear_sum_assignment(total_cost)
            indices.append((torch.as_tensor(row_ind, dtype=torch.int64), torch.as_tensor(col_ind, dtype=torch.int64)))
        return indices


class SetCriterion(nn.Module):
    """Computes DETR-style matching losses."""

    def __init__(
        self,
        num_classes: int,
        matcher: HungarianMatcher,
        weight_dict: Dict[str, float],
        eos_coef: float,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef

    def forward(self, outputs: Dict[str, Tensor], targets: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
        indices = self.matcher(outputs, targets)
        loss_ce = self.loss_labels(outputs, targets, indices)
        loss_bbox, loss_giou = self.loss_boxes(outputs, targets, indices)
        loss_mask_bce, loss_mask_dice = self.loss_masks(outputs, targets, indices)
        total = (
            self.weight_dict["loss_ce"] * loss_ce
            + self.weight_dict["loss_bbox"] * loss_bbox
            + self.weight_dict["loss_giou"] * loss_giou
            + self.weight_dict["loss_mask_bce"] * loss_mask_bce
            + self.weight_dict["loss_mask_dice"] * loss_mask_dice
        )
        return {
            "loss_ce": loss_ce,
            "loss_bbox": loss_bbox,
            "loss_giou": loss_giou,
            "loss_mask_bce": loss_mask_bce,
            "loss_mask_dice": loss_mask_dice,
            "loss_total": total,
        }

    def loss_labels(self, outputs: Dict[str, Tensor], targets: List[Dict[str, Tensor]], indices: List[Tuple[Tensor, Tensor]]) -> Tensor:
        src_logits = outputs["pred_logits"]
        target = torch.zeros_like(src_logits)
        batch_idx, src_idx = self._get_src_permutation_idx(indices)
        if batch_idx.numel() > 0:
            target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices) if J.numel() > 0], dim=0)
            target_hot = F.one_hot(target_classes_o, num_classes=self.num_classes).to(src_logits.dtype)
            target[batch_idx, src_idx] = target_hot
        loss = F.binary_cross_entropy_with_logits(src_logits, target, reduction="mean")
        return loss

    def loss_boxes(self, outputs: Dict[str, Tensor], targets: List[Dict[str, Tensor]], indices: List[Tuple[Tensor, Tensor]]) -> Tuple[Tensor, Tensor]:
        idx = self._get_src_permutation_idx(indices)
        if idx[0].numel() == 0:
            zero = outputs["pred_boxes"].sum() * 0
            return zero, zero
        src_boxes = self._select_by_index(outputs["pred_boxes"], idx)
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none").sum() / src_boxes.shape[0]
        giou = generalized_box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(target_boxes))
        loss_giou = (1 - torch.diag(giou)).mean()
        return loss_bbox, loss_giou

    def loss_masks(self, outputs: Dict[str, Tensor], targets: List[Dict[str, Tensor]], indices: List[Tuple[Tensor, Tensor]]) -> Tuple[Tensor, Tensor]:
        idx = self._get_src_permutation_idx(indices)
        if idx[0].numel() == 0:
            zero = outputs["pred_masks"].sum() * 0
            return zero, zero
        src_masks = self._select_by_index(outputs["pred_masks"], idx)
        target_masks = torch.cat([t["masks"][i] for t, (_, i) in zip(targets, indices)], dim=0)
        src_masks = torch.sigmoid(src_masks)
        target_masks = target_masks.float()
        src_masks = F.interpolate(src_masks.unsqueeze(1), size=target_masks.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        loss_bce = F.binary_cross_entropy(src_masks, target_masks, reduction="mean")
        loss_dice = dice_loss(src_masks, target_masks)
        return loss_bce, loss_dice

    @staticmethod
    def _get_src_permutation_idx(indices: List[Tuple[Tensor, Tensor]]) -> Tuple[Tensor, Tensor]:
        batch_idx = []
        src_idx = []
        for i, (src, _) in enumerate(indices):
            if src.numel() == 0:
                continue
            batch_idx.append(torch.full_like(src, i))
            src_idx.append(src)
        if not batch_idx:
            empty = torch.zeros(0, dtype=torch.int64)
            return empty, empty
        return torch.cat(batch_idx), torch.cat(src_idx)

    @staticmethod
    def _select_by_index(tensor: Tensor, idx: Tuple[Tensor, Tensor]) -> Tensor:
        return tensor[idx[0], idx[1]]


def box_cxcywh_to_xyxy(x: Tensor) -> Tensor:
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h), (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def batch_sigmoid_ce_loss(inputs: Tensor, targets: Tensor) -> Tensor:
    inputs = inputs.float().unsqueeze(1)
    targets = targets.float().unsqueeze(0)
    loss = F.binary_cross_entropy(inputs, targets, reduction="none")
    return loss.mean(dim=2)


def batch_dice_loss(inputs: Tensor, targets: Tensor) -> Tensor:
    inputs = inputs.float().unsqueeze(1)
    targets = targets.float().unsqueeze(0)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    return 1 - (numerator + 1) / (denominator + 1)


def dice_loss(inputs: Tensor, targets: Tensor) -> Tensor:
    inputs = inputs.flatten(1)
    targets = targets.flatten(1)
    numerator = 2 * (inputs * targets).sum(dim=1)
    denominator = inputs.sum(dim=1) + targets.sum(dim=1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.mean()
