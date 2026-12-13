"""Depthwise PAN-lite neck with a stride-4 trace branch (AGENT.md Phase 2, Week 3).

Detection levels N3, N4, N5 (strides 8, 16, 32) come from a top-down then bottom-up
path aggregation built only from depthwise/pointwise ConvBNAct, nearest upsampling and
Add. A separate stride-4 branch fuses the P2 *trace* (the high-pass path of the last
stride-4 FLARE block, so blending seams skip all deeper downsampling) with upsampled N3;
it feeds the blending-boundary head.
"""

from __future__ import annotations

from typing import Literal

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from flare.models.flare_block import ConvBNAct

Act = Literal["hardswish", "relu"]


class DWPWBlock(nn.Module):
    """Depthwise 3x3 ConvBNAct (stride s) -> pointwise ConvBNAct."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1, act: Act = "hardswish", deploy: bool = False) -> None:
        super().__init__()
        self.dw = ConvBNAct(c_in, c_in, kernel_size=3, stride=stride, groups=c_in, act=act, deploy=deploy)
        self.pw = ConvBNAct(c_in, c_out, kernel_size=1, padding=0, act=act, deploy=deploy)
        self.deploy = deploy

    def forward(self, x: Tensor) -> Tensor:
        return self.pw(self.dw(x))

    def switch_to_deploy(self) -> None:
        self.dw.switch_to_deploy()
        self.pw.switch_to_deploy()
        self.deploy = True


def _up2(x: Tensor) -> Tensor:
    return F.interpolate(x, scale_factor=2.0, mode="nearest")


class PANLiteNeck(nn.Module):
    """(P2/trace, P3, P4, P5) -> (B4, N3, N4, N5) with B4 the stride-4 boundary feature."""

    def __init__(self, in_channels: tuple[int, int, int, int], width: int = 64, trace_channels: int | None = None,
                 boundary_width: int = 32, act: Act = "hardswish", deploy: bool = False,
                 boundary: bool = True) -> None:
        super().__init__()
        c2, c3, c4, c5 = in_channels
        self.deploy = deploy
        self.width = width
        self.lat3 = ConvBNAct(c3, width, kernel_size=1, padding=0, act=act, deploy=deploy)
        self.lat4 = ConvBNAct(c4, width, kernel_size=1, padding=0, act=act, deploy=deploy)
        self.lat5 = ConvBNAct(c5, width, kernel_size=1, padding=0, act=act, deploy=deploy)
        self.td4 = DWPWBlock(width, width, act=act, deploy=deploy)
        self.td3 = DWPWBlock(width, width, act=act, deploy=deploy)
        self.down3 = DWPWBlock(width, width, stride=2, act=act, deploy=deploy)
        self.bu4 = DWPWBlock(width, width, act=act, deploy=deploy)
        self.down4 = DWPWBlock(width, width, stride=2, act=act, deploy=deploy)
        self.bu5 = DWPWBlock(width, width, act=act, deploy=deploy)
        self.has_boundary = boundary
        if boundary:
            ct = trace_channels if trace_channels is not None else c2
            self.trace_proj = ConvBNAct(ct, boundary_width, kernel_size=1, padding=0, act=act, deploy=deploy)
            self.n3_proj = ConvBNAct(width, boundary_width, kernel_size=1, padding=0, act=act, deploy=deploy)
            self.boundary = DWPWBlock(boundary_width, boundary_width, act=act, deploy=deploy)
        self.out_channels = (boundary_width if boundary else 0, width, width, width)

    def forward(self, trace: Tensor, p3: Tensor, p4: Tensor, p5: Tensor) -> tuple[Tensor | None, Tensor, Tensor, Tensor]:
        l5 = self.lat5(p5)
        t4 = self.td4(self.lat4(p4) + _up2(l5))
        t3 = self.td3(self.lat3(p3) + _up2(t4))
        n3 = t3
        n4 = self.bu4(t4 + self.down3(n3))
        n5 = self.bu5(l5 + self.down4(n4))
        b4 = self.boundary(self.trace_proj(trace) + _up2(self.n3_proj(n3))) if self.has_boundary else None
        return b4, n3, n4, n5

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        for m in self.modules():
            if m is not self and hasattr(m, "switch_to_deploy") and not getattr(m, "deploy", True):
                m.switch_to_deploy()
        self.deploy = True
