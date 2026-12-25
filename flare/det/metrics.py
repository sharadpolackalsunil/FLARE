"""Grounding metrics for AGENT.md Suite 2: mAP@50, mAP@50:95, mask IoU, boundary F1.

AP uses COCO's 101-point interpolated precision; matching is greedy by score with each
ground truth matched at most once, per class. These are self-contained re-implementations
(no pycocotools) and are tested against hand-computed cases; for the paper, also report
numbers from the official OpenForensics/COCO evaluator.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.50, 0.951, 0.05), 2)


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area_a = np.clip(a[:, 2:] - a[:, :2], 0, None).prod(-1)
    area_b = np.clip(b[:, 2:] - b[:, :2], 0, None).prod(-1)
    return inter / (area_a[:, None] + area_b[None] - inter + 1e-12)


def average_precision(preds: Sequence[dict], gts: Sequence[dict], iou_thr: float, label: int) -> float | None:
    """AP for one class at one IoU threshold. preds/gts: per image {boxes, scores?, labels}.
    Returns None when the class has no ground truth."""
    n_gt = 0
    records = []  # (score, is_tp)
    for p, g in zip(preds, gts):
        gb = np.asarray(g["boxes"], float).reshape(-1, 4)[np.asarray(g["labels"]) == label]
        n_gt += len(gb)
        pm = np.asarray(p["labels"]) == label
        pb = np.asarray(p["boxes"], float).reshape(-1, 4)[pm]
        ps = np.asarray(p["scores"], float)[pm]
        order = np.argsort(-ps, kind="mergesort")
        pb, ps = pb[order], ps[order]
        ious = _iou_matrix(pb, gb)
        used = np.zeros(len(gb), bool)
        for i in range(len(pb)):
            j = -1
            if len(gb):
                cand = np.where(~used & (ious[i] >= iou_thr))[0]
                if len(cand):
                    j = cand[np.argmax(ious[i, cand])]
            if j >= 0:
                used[j] = True
            records.append((ps[i], j >= 0))
    if n_gt == 0:
        return None
    if not records:
        return 0.0
    records.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in records])
    fp = np.cumsum([not r[1] for r in records])
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, 1e-12)
    for i in range(len(precision) - 2, -1, -1):           # precision envelope
        precision[i] = max(precision[i], precision[i + 1])
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rs, side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def detection_map(preds: Sequence[dict], gts: Sequence[dict], labels: Sequence[int] | None = None) -> dict[str, float]:
    """mAP@50 and mAP@50:95 averaged over classes that have ground truth, plus per-class AP@50."""
    if labels is None:
        labels = sorted({int(l) for g in gts for l in np.asarray(g["labels"]).tolist()})
    per_class_50, per_class_all = {}, {}
    for c in labels:
        aps = [average_precision(preds, gts, t, c) for t in IOU_THRESHOLDS]
        if aps[0] is None:
            continue
        per_class_50[c] = aps[0]
        per_class_all[c] = float(np.mean(aps))
    out = {"mAP50": float(np.mean(list(per_class_50.values()))) if per_class_50 else float("nan"),
           "mAP50_95": float(np.mean(list(per_class_all.values()))) if per_class_all else float("nan")}
    out.update({f"AP50_class{c}": v for c, v in per_class_50.items()})
    return out


def mask_iou(pred: np.ndarray, gt: np.ndarray, thr: float = 0.5) -> float | None:
    """IoU of forged-pixel masks; None when both are empty (no forgery, none predicted)."""
    p = pred >= thr
    g = gt >= 0.5
    union = np.logical_or(p, g).sum()
    if union == 0:
        return None
    return float(np.logical_and(p, g).sum() / union)


def _boundary(binary: np.ndarray) -> np.ndarray:
    b = binary.astype(np.uint8)
    return (b - cv2.erode(b, np.ones((3, 3), np.uint8))).astype(bool)


def boundary_f1(pred_mask: np.ndarray, gt_mask: np.ndarray, tolerance: int = 2, thr: float = 0.5) -> float | None:
    """Boundary F-score (Perazzi et al. 2016) between the outlines of two masks, with a
    pixel tolerance; None when neither mask has an outline."""
    pb = _boundary(pred_mask >= thr)
    gb = _boundary(gt_mask >= 0.5)
    if not pb.any() and not gb.any():
        return None
    if not pb.any() or not gb.any():
        return 0.0
    k = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    g_dil = cv2.dilate(gb.astype(np.uint8), k).astype(bool)
    p_dil = cv2.dilate(pb.astype(np.uint8), k).astype(bool)
    precision = (pb & g_dil).sum() / pb.sum()
    recall = (gb & p_dil).sum() / gb.sum()
    return float(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))


class SegmentationMeter:
    """Running mask IoU / boundary F1, so a full validation set never has to sit in RAM."""

    def __init__(self, tolerance: int = 2) -> None:
        self.tolerance = tolerance
        self.ious: list[float] = []
        self.f1s: list[float] = []

    def update(self, pred: np.ndarray, gt: np.ndarray) -> None:
        iou, f1 = mask_iou(pred, gt), boundary_f1(pred, gt, self.tolerance)
        if iou is not None:
            self.ious.append(iou)
        if f1 is not None:
            self.f1s.append(f1)

    def compute(self) -> dict[str, float]:
        return {"mask_iou": float(np.mean(self.ious)) if self.ious else float("nan"),
                "boundary_f1": float(np.mean(self.f1s)) if self.f1s else float("nan"),
                "n_mask_images": len(self.ious)}


def segmentation_scores(pred_masks: Sequence[np.ndarray], gt_masks: Sequence[np.ndarray], tolerance: int = 2) -> dict[str, float]:
    meter = SegmentationMeter(tolerance)
    for p, g in zip(pred_masks, gt_masks):
        meter.update(p, g)
    return meter.compute()
