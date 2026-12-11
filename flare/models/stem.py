"""ForensicStem: RGB conv + fixed SRM high-pass + learned zero-DC kernels (AGENT.md Phase 2).

Three full-resolution branches are concatenated before the first stride-2 downsampling,
so residual traces enter the backbone before any blur-and-subsample step:

* ``rgb``    : 3x3 ConvBNAct on the image (content / colour);
* ``srm``    : three fixed SRM residual filters (Fridrich & Kodovsky 2012; Zhou et al. 2018)
               applied to every input channel, all zero-sum;
* ``zdc``    : learned depthwise zero-DC kernels (``RepZeroDCConv``) on ``multiplier``
               copies of the input, so each colour channel gets several learned high-passes.

Then two stride-2 ``ConvBNAct`` layers reach stride 4, like the plain stem. Everything
folds to plain convolutions at deploy time; the graph uses only Conv, Concat and the
activations already on the export whitelist. SRM truncation (a ``Clip`` op) is
optional and off by default because ``Clip`` is not on the strict whitelist.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from flare.models.flare_block import ConvBNAct
from flare.models.ops import RepZeroDCConv

StemType = Literal["plain", "rgb_srm", "forensic"]

# Three classic 5x5 SRM residual kernels (normalised), each sums to zero.
_SRM = [
    [[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0], [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]],
    [[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]],
    [[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
]
_SRM_NORM = (4.0, 12.0, 2.0)


def srm_kernels(in_channels: int) -> Tensor:
    """(3 * in_channels, 1, 5, 5) grouped weight: the 3 SRM filters for each input channel."""
    base = torch.tensor(_SRM, dtype=torch.float64) / torch.tensor(_SRM_NORM, dtype=torch.float64).view(3, 1, 1)
    base = base - base.mean(dim=(-2, -1), keepdim=True)          # exact zero-sum before the float32 cast
    return base.float().unsqueeze(1).repeat(in_channels, 1, 1, 1)


class FixedSRM(nn.Module):
    """Non-trainable SRM filter bank (grouped conv, one group per input channel)."""

    def __init__(self, in_channels: int = 3, clip: float | None = None) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = 3 * in_channels
        self.clip = clip
        self.register_buffer("weight", srm_kernels(in_channels))
        self.deploy = True  # nothing to fold

    def forward(self, x: Tensor) -> Tensor:
        y = F.conv2d(x, self.weight, padding=2, groups=self.in_channels)
        return y.clamp(-self.clip, self.clip) if self.clip is not None else y


class ForensicStem(nn.Module):
    """Stride-4 stem with RGB, SRM and learned zero-DC branches (see module docstring)."""

    def __init__(self, in_channels: int, out_channels: int, *, mid_channels: int | None = None,
                 rgb_channels: int = 16, use_srm: bool = True, zdc_multiplier: int = 4, zdc_kernel: int = 5,
                 srm_clip: float | None = None, act: Literal["hardswish", "relu"] = "hardswish",
                 deploy: bool = False) -> None:
        super().__init__()
        if zdc_multiplier < 0:
            raise ValueError("zdc_multiplier must be >= 0")
        self.in_channels = in_channels
        self.deploy = deploy
        self.zdc_multiplier = zdc_multiplier
        mid = mid_channels or max(16, out_channels // 2)

        self.rgb = ConvBNAct(in_channels, rgb_channels, kernel_size=3, stride=1, act=act, deploy=deploy)
        self.srm = FixedSRM(in_channels, clip=srm_clip) if use_srm else None
        self.zdc = (RepZeroDCConv(in_channels * zdc_multiplier, k=zdc_kernel, zero_dc=True, deploy=deploy)
                    if zdc_multiplier > 0 else None)
        c_cat = rgb_channels + (self.srm.out_channels if self.srm else 0) + in_channels * zdc_multiplier
        self.cat_channels = c_cat
        self.down1 = ConvBNAct(c_cat, mid, kernel_size=3, stride=2, act=act, deploy=deploy)
        self.down2 = ConvBNAct(mid, out_channels, kernel_size=3, stride=2, act=act, deploy=deploy)

    def branches(self, x: Tensor) -> dict[str, Tensor]:
        """Full-resolution branch outputs (for tests and probes)."""
        out = {"rgb": self.rgb(x)}
        if self.srm is not None:
            out["srm"] = self.srm(x)
        if self.zdc is not None:
            out["zdc"] = self.zdc(torch.cat([x] * self.zdc_multiplier, dim=1))
        return out

    def forward(self, x: Tensor) -> Tensor:
        return self.down2(self.down1(torch.cat(list(self.branches(x).values()), dim=1)))

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        for m in (self.rgb, self.zdc, self.down1, self.down2):
            if m is not None:
                m.switch_to_deploy()
        self.deploy = True


def build_stem(stem_type: StemType, in_channels: int, out_channels: int, *, act: Literal["hardswish", "relu"],
               deploy: bool) -> nn.Module:
    """``plain`` = the original two stride-2 ConvBNAct; ``rgb_srm`` = + fixed SRM;
    ``forensic`` = + SRM + learned zero-DC (AGENT.md detector-components ablation)."""
    mid = max(16, out_channels // 2)
    if stem_type == "plain":
        return nn.Sequential(
            ConvBNAct(in_channels, mid, kernel_size=3, stride=2, act=act, deploy=deploy),
            ConvBNAct(mid, out_channels, kernel_size=3, stride=2, act=act, deploy=deploy),
        )
    if stem_type == "rgb_srm":
        return ForensicStem(in_channels, out_channels, mid_channels=mid, use_srm=True, zdc_multiplier=0,
                            act=act, deploy=deploy)
    if stem_type == "forensic":
        return ForensicStem(in_channels, out_channels, mid_channels=mid, use_srm=True, zdc_multiplier=4,
                            act=act, deploy=deploy)
    raise ValueError(f"stem_type must be 'plain', 'rgb_srm' or 'forensic', got {stem_type!r}")
