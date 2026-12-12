"""Forensic training augmentations (AGENT.md Phase 1: heavy JPEG, resize, blur, noise).

All operate on uint8 RGB numpy images so they can be applied before SBI blending or
after it, and the same instance can be reused across workers (state is in ``rng``).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class ForensicAugment:
    p_flip: float = 0.5
    p_jpeg: float = 0.5
    jpeg_quality: tuple[int, int] = (40, 100)
    p_resize: float = 0.3
    resize_scale: tuple[float, float] = (0.4, 0.9)
    p_blur: float = 0.2
    blur_sigma: tuple[float, float] = (0.2, 1.5)
    p_noise: float = 0.2
    noise_std: tuple[float, float] = (2.0, 8.0)

    def __call__(self, img: np.ndarray, rng: random.Random | None = None, mask: np.ndarray | None = None):
        r = rng or random
        out = img
        if r.random() < self.p_flip:
            out = out[:, ::-1].copy()
            if mask is not None:
                mask = mask[:, ::-1].copy()
        if r.random() < self.p_resize:
            h, w = out.shape[:2]
            s = r.uniform(*self.resize_scale)
            small = cv2.resize(out, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        if r.random() < self.p_blur:
            out = cv2.GaussianBlur(out, (0, 0), r.uniform(*self.blur_sigma))
        if r.random() < self.p_noise:
            noise = np.random.default_rng(r.randrange(2**31)).normal(0, r.uniform(*self.noise_std), out.shape)
            out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if r.random() < self.p_jpeg:
            q = r.randint(*self.jpeg_quality)
            ok, enc = cv2.imencode(".jpg", out[..., ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok:
                out = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1].copy()
        return (out, mask) if mask is not None else out
