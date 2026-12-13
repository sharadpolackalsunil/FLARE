"""Anchor-free decoupled FLARE-Det head (AGENT.md Phase 2, Week 3).

Per detection level (strides 8, 16, 32) and grid cell:
  * box   : 4 * reg_max logits, a distribution over each ltrb distance (DFL, as in YOLOv8)
  * obj   : 1 forgery-objectness logit (focal / varifocal target = IoU-aware score)
  * cls   : n_types forgery-type logits (face-swap, reenactment, ...)
plus a stride-4 segmentation map whose channels are named by ``seg_names``: a forged-pixel
mask (for mask IoU) and a blending-boundary map (BCE + Dice each).

The graph outputs raw convolution maps only. DFL softmax, box decoding and NMS run in
``flare.det.postprocess`` outside the exported graph, so the deploy graph keeps to the
Conv/Add/Mul/Resize whitelist.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

from flare.models.flare_block import ConvBNAct
from flare.models.neck import DWPWBlock

Act = Literal["hardswish", "relu"]


class DecoupledLevelHead(nn.Module):
    def __init__(self, c_in: int, n_types: int, reg_max: int, width: int, act: Act, deploy: bool,
                 prior_prob: float = 0.01) -> None:
        super().__init__()
        self.reg_max = reg_max
        self.n_types = n_types
        self.box_tower = nn.Sequential(DWPWBlock(c_in, width, act=act, deploy=deploy),
                                       DWPWBlock(width, width, act=act, deploy=deploy))
        self.cls_tower = nn.Sequential(DWPWBlock(c_in, width, act=act, deploy=deploy),
                                       DWPWBlock(width, width, act=act, deploy=deploy))
        self.box = nn.Conv2d(width, 4 * reg_max, 1)
        self.obj = nn.Conv2d(width, 1, 1)
        self.cls = nn.Conv2d(width, n_types, 1) if n_types > 0 else None
        bias = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.obj.bias, bias)
        if self.cls is not None:
            nn.init.constant_(self.cls.bias, bias)
        nn.init.zeros_(self.box.bias)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
        b = self.box(self.box_tower(x))
        c = self.cls_tower(x)
        return b, self.obj(c), (self.cls(c) if self.cls is not None else None)


class FLAREDetHead(nn.Module):
    def __init__(self, in_channels: tuple[int, int, int, int], n_types: int = 0, reg_max: int = 16, width: int = 64,
                 act: Act = "hardswish", deploy: bool = False, seg_channels: int = 2) -> None:
        super().__init__()
        if seg_channels < 0:
            raise ValueError("seg_channels must be >= 0")
        cb, c3, c4, c5 = in_channels
        self.reg_max = reg_max
        self.n_types = n_types
        self.deploy = deploy
        self.levels = nn.ModuleList([DecoupledLevelHead(c, n_types, reg_max, width, act, deploy) for c in (c3, c4, c5)])
        # seg_channels == 0 (mask and boundary heads both off): no stride-4 branch at all, so no
        # unused parameters (which break DDP) and no wasted stride-4 compute.
        self.boundary = (nn.Sequential(ConvBNAct(cb, cb, kernel_size=3, act=act, deploy=deploy),
                                       nn.Conv2d(cb, seg_channels, 1)) if seg_channels > 0 else None)

    def forward(self, b4: Tensor | None, feats: tuple[Tensor, Tensor, Tensor]):
        level_outs = [head(f) for head, f in zip(self.levels, feats)]
        if self.boundary is None or b4 is None:
            return level_outs, None
        return level_outs, self.boundary(b4)

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        for m in self.modules():
            if m is not self and hasattr(m, "switch_to_deploy") and not getattr(m, "deploy", True):
                m.switch_to_deploy()
        self.deploy = True


def dfl_expectation(box_logits: Tensor, reg_max: int) -> Tensor:
    """(B, 4*reg_max, H, W) -> (B, 4, H, W) expected ltrb distance in stride units (softmax over bins)."""
    b, _, h, w = box_logits.shape
    prob = box_logits.view(b, 4, reg_max, h, w).softmax(dim=2)
    bins = torch.arange(reg_max, dtype=prob.dtype, device=prob.device).view(1, 1, reg_max, 1, 1)
    return (prob * bins).sum(dim=2)
