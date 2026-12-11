"""FLARE-Det losses (AGENT.md Phase 2): varifocal/focal objectness, CIoU + DFL boxes,
forgery-type BCE, stride-4 mask and boundary BCE + Dice, optional auxiliary gate-mask loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from flare.det.assigner import TaskAlignedAssigner
from flare.det.boxes import bbox2dist, bbox_iou_aligned, dist2bbox, make_anchors


def varifocal_loss(logits: Tensor, target: Tensor, alpha: float = 0.75, gamma: float = 2.0) -> Tensor:
    """Sum of VFL (Zhang et al. 2021): positives weighted by their IoU-aware target q,
    negatives down-weighted by alpha * p^gamma."""
    p = logits.sigmoid()
    weight = alpha * p.pow(gamma) * (target <= 0) + target * (target > 0)
    return (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight.detach()).sum()


def focal_loss(logits: Tensor, target: Tensor, alpha: float = 0.25, gamma: float = 2.0) -> Tensor:
    """Sum of the sigmoid focal loss with soft targets."""
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)
    a_t = alpha * target + (1 - alpha) * (1 - target)
    return (a_t * (1 - p_t).pow(gamma) * ce).sum()


def dfl_loss(pred_dist: Tensor, target: Tensor, reg_max: int) -> Tensor:
    """Distribution focal loss (Li et al. 2020). pred_dist (N, 4*reg_max), target (N, 4) in bins."""
    pred = pred_dist.view(-1, reg_max)
    t = target.reshape(-1)
    tl = t.long()
    tr = (tl + 1).clamp(max=reg_max - 1)
    wl = tr.float() - t
    wr = 1 - wl
    loss = F.cross_entropy(pred, tl, reduction="none") * wl + F.cross_entropy(pred, tr, reduction="none") * wr
    return loss.view(-1, 4).mean(-1)


def dice_loss(logits: Tensor, target: Tensor, eps: float = 1.0) -> Tensor:
    p = logits.sigmoid().flatten(1)
    t = target.flatten(1)
    return (1 - (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)).mean()


def seg_loss(logits: Tensor, target: Tensor) -> Tensor:
    """BCE + Dice for a (B, 1, h, w) logit map against a soft target in [0, 1]."""
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)


@dataclass
class LossWeights:
    box: float = 7.5
    dfl: float = 1.5
    obj: float = 1.0
    cls: float = 0.5
    mask: float = 1.0
    boundary: float = 1.0
    gate: float = 0.0   # optional auxiliary gate-mask supervision (AGENT.md: ablation only)


def flatten_levels(levels, reg_max: int):
    """Per-level (box, obj, cls) maps -> (B, A, 4*reg_max), (B, A, 1), (B, A, K) or None, and (h, w) list."""
    boxes, objs, clss, hw = [], [], [], []
    for box, obj, cls in levels:
        b, _, h, w = box.shape
        hw.append((h, w))
        boxes.append(box.flatten(2).transpose(1, 2))
        objs.append(obj.flatten(2).transpose(1, 2))
        if cls is not None:
            clss.append(cls.flatten(2).transpose(1, 2))
    return torch.cat(boxes, 1), torch.cat(objs, 1), (torch.cat(clss, 1) if clss else None), hw


def decode_dist(box_logits: Tensor, reg_max: int) -> Tensor:
    """(B, A, 4*reg_max) -> (B, A, 4) expected ltrb in bins."""
    B, A, _ = box_logits.shape
    prob = box_logits.view(B, A, 4, reg_max).softmax(-1)
    return (prob * torch.arange(reg_max, device=prob.device, dtype=prob.dtype)).sum(-1)


class DetLoss:
    """Computes the total FLARE-Det loss and its parts for a batch.

    targets: list (one per image) of dicts with
      boxes  (G, 4) xyxy pixels, labels (G,) long (class index; 0 if no types),
      mask   (H, W) float forged-pixel mask in [0, 1] (optional),
      boundary (H, W) float blending-boundary map in [0, 1] (optional).
    """

    def __init__(self, reg_max: int = 16, n_types: int = 0, weights: LossWeights | None = None,
                 obj_loss: Literal["varifocal", "focal"] = "varifocal", topk: int = 10) -> None:
        self.reg_max = reg_max
        self.n_types = n_types
        self.w = weights or LossWeights()
        self.obj_loss = obj_loss
        self.assigner = TaskAlignedAssigner(topk=topk)

    def __call__(self, out: dict, targets: list[dict], image_hw: tuple[int, int]) -> tuple[Tensor, dict[str, float]]:
        box_l, obj_l, cls_l, hw = flatten_levels(out["levels"], self.reg_max)
        box_l, obj_l = box_l.float(), obj_l.float()          # AMP-safe: losses and assignment in fp32
        cls_l = cls_l.float() if cls_l is not None else None
        B, A, _ = box_l.shape
        dev = box_l.device
        anchors, strides = make_anchors(hw, out["strides"], device=dev, dtype=box_l.dtype)
        pd_dist = decode_dist(box_l, self.reg_max)
        pd_boxes = dist2bbox(pd_dist, anchors, strides)

        G = max([len(t["boxes"]) for t in targets] + [1])
        gt_boxes = torch.zeros(B, G, 4, device=dev)
        gt_labels = torch.zeros(B, G, dtype=torch.long, device=dev)
        gt_mask = torch.zeros(B, G, dtype=torch.bool, device=dev)
        for i, t in enumerate(targets):
            n = len(t["boxes"])
            if n:
                gt_boxes[i, :n] = t["boxes"].to(dev, torch.float32)
                gt_labels[i, :n] = t["labels"].to(dev).long()
                gt_mask[i, :n] = True

        obj_p = obj_l.sigmoid()
        pd_scores = obj_p * cls_l.sigmoid() if cls_l is not None else obj_p
        asg = self.assigner(pd_scores.detach(), pd_boxes.detach(), anchors, gt_boxes, gt_labels, gt_mask)
        norm = asg.target_scores.sum().clamp(min=1.0)

        obj_fn = varifocal_loss if self.obj_loss == "varifocal" else focal_loss
        l_obj = obj_fn(obj_l.squeeze(-1), asg.target_scores) / norm
        parts = {"obj": l_obj}
        if cls_l is not None:
            onehot = torch.zeros_like(cls_l)
            onehot.scatter_(-1, asg.target_labels[..., None], 1.0)
            onehot = onehot * asg.fg_mask[..., None]
            parts["cls"] = F.binary_cross_entropy_with_logits(cls_l, onehot, reduction="none")[asg.fg_mask].sum() / norm

        fg = asg.fg_mask
        if fg.any():
            weight = asg.target_scores[fg]
            ciou = bbox_iou_aligned(pd_boxes[fg], asg.target_boxes[fg], ciou=True)
            parts["box"] = ((1.0 - ciou) * weight).sum() / norm
            t_dist = bbox2dist(asg.target_boxes, anchors, strides, self.reg_max)[fg]
            parts["dfl"] = (dfl_loss(box_l[fg], t_dist, self.reg_max) * weight).sum() / norm
        else:
            parts["box"] = box_l.sum() * 0.0
            parts["dfl"] = box_l.sum() * 0.0

        seg = out.get("seg")
        if seg is not None:
            seg = seg.float()
            h4, w4 = seg.shape[-2:]
            for ch, key in enumerate(out.get("seg_names", ())):
                if any(key not in t for t in targets):
                    continue
                gt = torch.stack([t[key].to(dev, torch.float32) for t in targets])[:, None]
                gt = F.adaptive_avg_pool2d(gt, (h4, w4)) if gt.shape[-2:] != (h4, w4) else gt
                if key == "boundary":
                    gt = gt / gt.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)  # keep thin seams visible
                parts[key] = seg_loss(seg[:, ch:ch + 1], gt.clamp(0, 1))

        if self.w.gate > 0 and out.get("gates") and all("mask" in t for t in targets):
            gt = torch.stack([t["mask"].to(dev, torch.float32) for t in targets])[:, None]
            losses = []
            for _, _, a_hp in out["gates"]:
                a = a_hp.float().mean(1, keepdim=True).clamp(1e-6, 1 - 1e-6)
                g = F.adaptive_avg_pool2d(gt, a.shape[-2:])
                losses.append(F.binary_cross_entropy(a, g))
            parts["gate"] = torch.stack(losses).mean()

        total = sum(getattr(self.w, k) * v for k, v in parts.items())
        return total, {k: float(v.detach()) for k, v in parts.items()}
