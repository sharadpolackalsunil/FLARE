"""Frame-level self-blended images (SBI) with exact blend masks.

Port of the S-MSDT clip-level generator (smsdt/data/sbi_video.py) to single frames. A
real face is blended with a slightly altered copy of itself inside a soft face mask, so
the only cue is the blending boundary. The mask is returned as well: it gives free
ground truth for grounding (box, mask, boundary map), see :func:`mask_to_targets`.
"""

from __future__ import annotations

import random

import cv2
import numpy as np


def hull_mask(lmk: np.ndarray, h: int, w: int) -> np.ndarray:
    """Binary (h, w) float32 mask of the landmarks' convex hull."""
    m = np.zeros((h, w), np.float32)
    pts = cv2.convexHull(np.asarray(lmk, np.float32).round().astype(np.int32))
    cv2.fillConvexPoly(m, pts, 1.0)
    return m


def sample_params(h: int, rng: random.Random | None = None) -> dict:
    r = rng or random
    return dict(
        ksize=r.choice([15, 25, 35]) | 1,
        dilate=r.randint(-int(0.04 * h), int(0.04 * h)),
        ratio=r.choice([0.25, 0.5, 0.75, 1.0, 1.0, 1.0]),
        hsv=(r.uniform(-0.03, 0.03), r.uniform(-0.1, 0.1), r.uniform(-0.1, 0.1)),
        bc=(r.uniform(0.9, 1.1), r.uniform(-15, 15)),
        scale=r.uniform(0.95, 1.05),
        shift=(r.uniform(-0.02, 0.02) * h, r.uniform(-0.02, 0.02) * h),
        sharpen=r.random() < 0.5,
    )


def _source(frame: np.ndarray, p: dict) -> np.ndarray:
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + p["hsv"][0] * 180) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * (1 + p["hsv"][1]), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * (1 + p["hsv"][2]), 0, 255)
    src = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    src = np.clip(src * p["bc"][0] + p["bc"][1], 0, 255)
    if p["sharpen"]:
        blur = cv2.GaussianBlur(src, (0, 0), 1.0)
        src = np.clip(src * 1.5 - blur * 0.5, 0, 255)
    M = np.float32([[p["scale"], 0, p["shift"][0] + (1 - p["scale"]) * w / 2],
                    [0, p["scale"], p["shift"][1] + (1 - p["scale"]) * h / 2]])
    return cv2.warpAffine(src, M, (w, h), borderMode=cv2.BORDER_REFLECT101)


def sbi_frame(frame_u8: np.ndarray, lmk: np.ndarray, params: dict | None = None,
              rng: random.Random | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(fake uint8 RGB, blend mask float32 in [0, 1]) from one real frame and its landmarks."""
    h, w = frame_u8.shape[:2]
    p = params or sample_params(h, rng)
    m = hull_mask(lmk, h, w)
    kernel = np.ones((3, 3), np.uint8)
    if p["dilate"] > 0:
        m = cv2.dilate(m, kernel, iterations=p["dilate"])
    elif p["dilate"] < 0:
        m = cv2.erode(m, kernel, iterations=-p["dilate"])
    m = cv2.GaussianBlur(m, (p["ksize"], p["ksize"]), 0) * p["ratio"]
    src = _source(frame_u8, p)
    out = src * m[..., None] + frame_u8.astype(np.float32) * (1.0 - m[..., None])
    return np.clip(out, 0, 255).astype(np.uint8), m.astype(np.float32)


def mask_to_targets(mask: np.ndarray, thresh: float = 0.1, boundary_band: tuple[float, float] = (0.05, 0.95)):
    """Grounding targets from a soft blend mask.

    Returns (box_xyxy or None, binary mask uint8, boundary map float32). The boundary map
    follows Face X-ray: B = 4 * M * (1 - M), which peaks on the blending seam; pixels
    whose mask value is inside ``boundary_band`` are where blending happened.
    """
    binary = (mask >= thresh).astype(np.uint8)
    ys, xs = np.nonzero(binary)
    box = None if len(xs) == 0 else (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
    boundary = (4.0 * mask * (1.0 - mask)).astype(np.float32)
    return box, binary, boundary
