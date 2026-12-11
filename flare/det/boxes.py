"""Anchor points, distance <-> box conversion and IoU/CIoU for the anchor-free head."""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor


def make_anchors(feat_hw: Sequence[tuple[int, int]], strides: Sequence[int], device=None,
                 dtype=torch.float32, offset: float = 0.5) -> tuple[Tensor, Tensor]:
    """Cell centres in pixels (A, 2) as (x, y) and the stride of each anchor (A, 1)."""
    pts, strd = [], []
    for (h, w), s in zip(feat_hw, strides):
        ys = (torch.arange(h, device=device, dtype=dtype) + offset) * s
        xs = (torch.arange(w, device=device, dtype=dtype) + offset) * s
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        pts.append(torch.stack([xx, yy], -1).reshape(-1, 2))
        strd.append(torch.full((h * w, 1), float(s), device=device, dtype=dtype))
    return torch.cat(pts), torch.cat(strd)


def dist2bbox(dist: Tensor, anchors: Tensor, strides: Tensor) -> Tensor:
    """ltrb distances in stride units (..., A, 4) -> xyxy pixels."""
    lt, rb = dist[..., :2] * strides, dist[..., 2:] * strides
    return torch.cat([anchors - lt, anchors + rb], -1)


def bbox2dist(boxes: Tensor, anchors: Tensor, strides: Tensor, reg_max: int) -> Tensor:
    """xyxy pixels -> ltrb in stride units, clamped to [0, reg_max - 1 - 0.01] for DFL."""
    lt = (anchors - boxes[..., :2]) / strides
    rb = (boxes[..., 2:] - anchors) / strides
    return torch.cat([lt, rb], -1).clamp(0, reg_max - 1 - 0.01)


def box_iou(a: Tensor, b: Tensor, eps: float = 1e-7) -> Tensor:
    """Pairwise IoU (..., N, 4) x (..., M, 4) -> (..., N, M)."""
    lt = torch.maximum(a[..., :, None, :2], b[..., None, :, :2])
    rb = torch.minimum(a[..., :, None, 2:], b[..., None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area_a = (a[..., 2:] - a[..., :2]).clamp(min=0).prod(-1)
    area_b = (b[..., 2:] - b[..., :2]).clamp(min=0).prod(-1)
    return inter / (area_a[..., :, None] + area_b[..., None, :] - inter + eps)


def bbox_iou_aligned(a: Tensor, b: Tensor, ciou: bool = False, eps: float = 1e-7) -> Tensor:
    """Element-wise IoU (or CIoU) of aligned boxes (..., 4)."""
    lt = torch.maximum(a[..., :2], b[..., :2])
    rb = torch.minimum(a[..., 2:], b[..., 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    wa, ha = (a[..., 2] - a[..., 0]).clamp(min=eps), (a[..., 3] - a[..., 1]).clamp(min=eps)
    wb, hb = (b[..., 2] - b[..., 0]).clamp(min=eps), (b[..., 3] - b[..., 1]).clamp(min=eps)
    union = wa * ha + wb * hb - inter + eps
    iou = inter / union
    if not ciou:
        return iou
    cw = torch.maximum(a[..., 2], b[..., 2]) - torch.minimum(a[..., 0], b[..., 0])
    ch = torch.maximum(a[..., 3], b[..., 3]) - torch.minimum(a[..., 1], b[..., 1])
    c2 = cw ** 2 + ch ** 2 + eps
    rho2 = ((a[..., 0] + a[..., 2] - b[..., 0] - b[..., 2]) ** 2 + (a[..., 1] + a[..., 3] - b[..., 1] - b[..., 3]) ** 2) / 4
    v = (4 / math.pi ** 2) * (torch.atan(wb / hb) - torch.atan(wa / ha)) ** 2
    with torch.no_grad():
        alpha = v / (v - iou + (1 + eps))
    return iou - (rho2 / c2 + v * alpha)
