"""Decode FLARE-Det raw maps into boxes, scores and labels (outside the exported graph)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from flare.det.boxes import dist2bbox, make_anchors
from flare.det.losses import decode_dist, flatten_levels


@dataclass
class Detections:
    boxes: Tensor    # (N, 4) xyxy pixels
    scores: Tensor   # (N,)
    labels: Tensor   # (N,) long


def nms(boxes: Tensor, scores: Tensor, iou_thr: float, max_det: int | None = None) -> Tensor:
    """Greedy NMS (indices kept, highest score first; at most ``max_det``).

    Uses torchvision's compiled NMS when installed. The fallback loop runs on the CPU, because it
    needs one Python step per kept box and each would force a GPU sync.
    """
    try:
        from torchvision.ops import nms as tv_nms
    except ImportError:
        return _nms_loop(boxes.cpu(), scores.cpu(), iou_thr, max_det).to(boxes.device)
    return tv_nms(boxes, scores, iou_thr)[:max_det]


def _nms_loop(boxes: Tensor, scores: Tensor, iou_thr: float, max_det: int | None = None) -> Tensor:
    from flare.det.boxes import box_iou

    order = scores.argsort(descending=True)
    keep: list[int] = []
    while order.numel() > 0 and (max_det is None or len(keep) < max_det):
        i = order[0]
        keep.append(int(i))
        if order.numel() == 1:
            break
        ious = box_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def batched_nms(boxes: Tensor, scores: Tensor, labels: Tensor, iou_thr: float,
                max_det: int | None = None) -> Tensor:
    """Class-aware NMS by offsetting boxes per class."""
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    offset = labels.to(boxes.dtype)[:, None] * (boxes.max() + 1)
    return nms(boxes + offset, scores, iou_thr, max_det)


@torch.no_grad()
def decode(out: dict, reg_max: int, image_hw: tuple[int, int], conf_thr: float = 0.05, iou_thr: float = 0.5,
           max_det: int = 100) -> list[Detections]:
    box_l, obj_l, cls_l, hw = flatten_levels(out["levels"], reg_max)
    box_l, obj_l = box_l.float(), obj_l.float()  # half precision cannot hold pixel coordinates exactly
    cls_l = cls_l.float() if cls_l is not None else None
    anchors, strides = make_anchors(hw, out["strides"], device=box_l.device, dtype=box_l.dtype)
    boxes = dist2bbox(decode_dist(box_l, reg_max), anchors, strides)
    h, w = image_hw
    boxes[..., 0::2] = boxes[..., 0::2].clamp(0, w)
    boxes[..., 1::2] = boxes[..., 1::2].clamp(0, h)
    obj = obj_l.sigmoid().squeeze(-1)
    if cls_l is not None:
        cls_p, labels = cls_l.sigmoid().max(-1)
        scores = obj * cls_p
    else:
        scores, labels = obj, torch.zeros_like(obj, dtype=torch.long)
    dets = []
    for b in range(boxes.shape[0]):
        keep = scores[b] > conf_thr
        bx, sc, lb = boxes[b][keep], scores[b][keep], labels[b][keep]
        k = batched_nms(bx, sc, lb, iou_thr, max_det)
        dets.append(Detections(bx[k], sc[k], lb[k]))
    return dets


@torch.no_grad()
def seg_probs(out: dict, image_hw: tuple[int, int]) -> dict[str, np.ndarray]:
    """Stride-4 seg logits -> per-name probability maps upsampled to the image size (B, H, W)."""
    seg = out.get("seg")
    if seg is None:
        return {}
    up = torch.nn.functional.interpolate(seg.float(), size=image_hw, mode="bilinear", align_corners=False).sigmoid()
    return {name: up[:, i].cpu().numpy() for i, name in enumerate(out["seg_names"])}
