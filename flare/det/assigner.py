"""Task-aligned assigner (TOOD / YOLOv8): picks positive anchors per ground-truth box.

For each GT, candidates are anchors whose centre lies inside the box. Their alignment
metric is s^alpha * IoU^beta (s = predicted score for the GT's class, IoU between the
predicted and GT box); the top-k candidates are positives. An anchor claimed by several
GTs keeps the one it overlaps most. The target score of a positive is its alignment
normalised so the best anchor of each GT gets that GT's best IoU (IoU-aware target for
the varifocal objectness loss).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from flare.det.boxes import box_iou


@dataclass
class Assignment:
    fg_mask: Tensor        # (B, A) bool
    target_boxes: Tensor   # (B, A, 4) xyxy pixels
    target_labels: Tensor  # (B, A) long, class index (0 when n_types == 0)
    target_scores: Tensor  # (B, A) float in [0, 1]
    target_gt_idx: Tensor  # (B, A) long


class TaskAlignedAssigner:
    def __init__(self, topk: int = 10, alpha: float = 0.5, beta: float = 6.0, eps: float = 1e-9) -> None:
        self.topk, self.alpha, self.beta, self.eps = topk, alpha, beta, eps

    @torch.no_grad()
    def __call__(self, pd_scores: Tensor, pd_boxes: Tensor, anchors: Tensor, gt_boxes: Tensor,
                 gt_labels: Tensor, gt_mask: Tensor) -> Assignment:
        """pd_scores (B, A, K) probabilities (K = 1 for objectness only), pd_boxes (B, A, 4),
        anchors (A, 2), gt_boxes (B, G, 4), gt_labels (B, G) long, gt_mask (B, G) bool."""
        B, A, _ = pd_scores.shape
        G = gt_boxes.shape[1]
        dev = pd_scores.device
        if G == 0 or not gt_mask.any():
            z = torch.zeros(B, A, device=dev)
            return Assignment(z.bool(), torch.zeros(B, A, 4, device=dev), z.long(), z, z.long())

        x, y = anchors[:, 0], anchors[:, 1]
        inside = ((x[None, None] > gt_boxes[..., 0:1]) & (x[None, None] < gt_boxes[..., 2:3]) &
                  (y[None, None] > gt_boxes[..., 1:2]) & (y[None, None] < gt_boxes[..., 3:4]))   # (B, G, A)
        inside &= gt_mask[..., None]

        overlaps = box_iou(gt_boxes, pd_boxes).clamp(min=0)                                   # (B, G, A)
        cls_idx = gt_labels.clamp(min=0, max=pd_scores.shape[-1] - 1)
        scores = torch.gather(pd_scores.transpose(1, 2), 1,
                              cls_idx[..., None].expand(B, G, A))                             # (B, G, A)
        align = scores.pow(self.alpha) * overlaps.pow(self.beta) * inside

        k = min(self.topk, A)
        top_idx = align.topk(k, dim=-1).indices
        topk_mask = torch.zeros_like(align, dtype=torch.bool).scatter_(-1, top_idx, True)
        mask_pos = topk_mask & inside

        # an anchor assigned to several GTs keeps the one with the largest IoU
        multi = mask_pos.sum(1, keepdim=True) > 1                                             # (B, 1, A)
        if multi.any():
            best = overlaps.masked_fill(~inside, -1).argmax(1)                                # (B, A)
            only_best = torch.zeros_like(mask_pos).scatter_(1, best[:, None], True)
            mask_pos = torch.where(multi.expand_as(mask_pos), only_best & mask_pos.any(1, keepdim=True), mask_pos)

        fg = mask_pos.any(1)                                                                  # (B, A)
        gt_idx = mask_pos.float().argmax(1)                                                   # (B, A)
        b_idx = torch.arange(B, device=dev)[:, None]
        t_boxes = gt_boxes[b_idx, gt_idx]
        t_labels = gt_labels[b_idx, gt_idx].clamp(min=0)

        align = align * mask_pos
        pos_align_max = align.amax(-1, keepdim=True)
        pos_iou_max = (overlaps * mask_pos).amax(-1, keepdim=True)
        norm = (align * pos_iou_max / (pos_align_max + self.eps)).amax(1)                     # (B, A)
        t_scores = norm * fg
        return Assignment(fg, t_boxes, t_labels, t_scores, gt_idx)
