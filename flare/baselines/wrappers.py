"""Unified 4-stage (P2-P5) backbone wrappers for YOLOv8n, MobileViTv2, EdgeNeXt, and MkfaNet."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

BaselineBackboneName = Literal["yolov8n", "mobilevitv2", "edgenext", "mkfanet"]


class _ConvSiLU(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        s: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=s, padding=k // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(x)))


class _C2fBottleneck(nn.Module):
    def __init__(self, c: int, shortcut: bool = True) -> None:
        super().__init__()
        self.cv1 = _ConvSiLU(c, c, 3, 1)
        self.cv2 = _ConvSiLU(c, c, 3, 1)
        self.add = shortcut

    def forward(self, x: Tensor) -> Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class _C2f(nn.Module):
    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True) -> None:
        super().__init__()
        self.c = c2 // 2
        self.cv1 = _ConvSiLU(c1, 2 * self.c, 1, 1)
        self.cv2 = _ConvSiLU((2 + n) * self.c, c2, 1, 1)
        self.m = nn.ModuleList(_C2fBottleneck(self.c, shortcut=shortcut) for _ in range(n))

    def forward(self, x: Tensor) -> Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class YOLOv8nBackbone(nn.Module):
    """YOLOv8n-style CSPDarknet backbone outputting (P2, P3, P4, P5) at strides (4, 8, 16, 32)."""

    STRIDES: tuple[int, int, int, int] = (4, 8, 16, 32)

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        widths = (32, 64, 128, 256)
        self.out_channels = widths
        self.stem = _ConvSiLU(in_channels, 16, 3, 2)  # stride 2
        self.stage1_down = _ConvSiLU(16, widths[0], 3, 2)  # stride 4
        self.stage1 = _C2f(widths[0], widths[0], n=1, shortcut=True)
        self.stage2_down = _ConvSiLU(widths[0], widths[1], 3, 2)  # stride 8
        self.stage2 = _C2f(widths[1], widths[1], n=2, shortcut=True)
        self.stage3_down = _ConvSiLU(widths[1], widths[2], 3, 2)  # stride 16
        self.stage3 = _C2f(widths[2], widths[2], n=2, shortcut=True)
        self.stage4_down = _ConvSiLU(widths[2], widths[3], 3, 2)  # stride 32
        self.stage4 = _C2f(widths[3], widths[3], n=1, shortcut=True)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = self.stem(x)
        p2 = self.stage1(self.stage1_down(x))
        p3 = self.stage2(self.stage2_down(p2))
        p4 = self.stage3(self.stage3_down(p3))
        p5 = self.stage4(self.stage4_down(p4))
        return p2, p3, p4, p5


class _MultiKernelFreqBlock(nn.Module):
    """Multi-kernel (3x3 + 5x5 + 7x7) frequency-aware depthwise block for MkfaNet."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.dw5 = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.dw7 = nn.Conv2d(channels, channels, 7, padding=3, groups=channels, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.pw1 = nn.Conv2d(channels, channels * 2, 1, bias=False)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: Tensor) -> Tensor:
        hf = self.dw3(x) - self.dw7(x)
        mf = self.dw5(x)
        y = self.bn(hf + mf)
        y = self.bn2(self.pw2(self.act(self.pw1(y))))
        return x + y


class MkfaNetBackbone(nn.Module):
    """Lightweight multi-kernel frequency-aware forensic backbone outputting (P2, P3, P4, P5)."""

    STRIDES: tuple[int, int, int, int] = (4, 8, 16, 32)

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        widths = (32, 64, 128, 256)
        self.out_channels = widths
        self.stem = nn.Sequential(
            _ConvSiLU(in_channels, 16, 3, 2),
            _ConvSiLU(16, widths[0], 3, 2),
        )
        self.downs = nn.ModuleList(
            [
                _ConvSiLU(widths[i], widths[i + 1], 3, 2)
                for i in range(3)
            ]
        )
        depths = (2, 2, 3, 2)
        self.stages = nn.ModuleList(
            [
                nn.Sequential(*(_MultiKernelFreqBlock(widths[i]) for _ in range(depths[i])))
                for i in range(4)
            ]
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        feat = self.stem(x)
        outs: list[Tensor] = []
        for idx, stage in enumerate(self.stages):
            if idx > 0:
                feat = self.downs[idx - 1](feat)
            feat = stage(feat)
            outs.append(feat)
        return outs[0], outs[1], outs[2], outs[3]


class TimmFeatureBackbone(nn.Module):
    """Unified wrapper around timm feature-extractor backbones returning (P2, P3, P4, P5)."""

    def __init__(
        self,
        model_name: str,
        *,
        out_indices: tuple[int, int, int, int],
        in_channels: int = 3,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise RuntimeError(f"timm is required to instantiate {model_name!r}.") from exc

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices,
            in_chans=in_channels,
        )
        self.out_channels: tuple[int, int, int, int] = tuple(self.backbone.feature_info.channels())  # type: ignore[assignment]

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        feats = self.backbone(x)
        return feats[0], feats[1], feats[2], feats[3]


def build_baseline_backbone(
    name: BaselineBackboneName,
    *,
    in_channels: int = 3,
    pretrained: bool = False,
) -> nn.Module:
    """Instantiate a unified baseline backbone returning (P2, P3, P4, P5) at strides (4, 8, 16, 32)."""
    if name == "yolov8n":
        return YOLOv8nBackbone(in_channels=in_channels)
    if name == "mkfanet":
        return MkfaNetBackbone(in_channels=in_channels)
    if name == "mobilevitv2":
        return TimmFeatureBackbone(
            "mobilevitv2_050",
            out_indices=(1, 2, 3, 4),
            in_channels=in_channels,
            pretrained=pretrained,
        )
    if name == "edgenext":
        return TimmFeatureBackbone(
            "edgenext_xx_small",
            out_indices=(0, 1, 2, 3),
            in_channels=in_channels,
            pretrained=pretrained,
        )
    raise ValueError(
        f"Unsupported baseline backbone {name!r}; expected 'yolov8n', 'mobilevitv2', 'edgenext', or 'mkfanet'."
    )
