"""Drop-in baseline gates: SE, ECA, CBAM, ConAM, and MeanContrastGate."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from flare.models.ops import GateType, compute_grid_pool_params


class _StaticGlobalAvgPool2d(nn.Module):
    """Global average pooling that uses fixed AvgPool2d when input_size is configured."""

    def __init__(self, input_size: tuple[int, int] | None = None) -> None:
        super().__init__()
        self.static_input_size: tuple[int, int] | None = None
        self.static_pool: nn.AvgPool2d | None = None
        if input_size is not None:
            self.configure(input_size)

    def configure(self, input_size: tuple[int, int]) -> None:
        h, w = input_size
        self.static_input_size = (h, w)
        self.static_pool = nn.AvgPool2d(kernel_size=(h, w), stride=(h, w))

    def forward(self, x: Tensor) -> Tensor:
        if self.static_pool is not None and (x.shape[-2], x.shape[-1]) == self.static_input_size:
            return self.static_pool(x)
        return x.mean(dim=(-2, -1), keepdim=True)


class SEGate(nn.Module):
    """Squeeze-and-Excitation channel attention baseline applied to (HP + LP)."""

    def __init__(
        self,
        channels: int,
        reduction: int = 4,
        input_size: tuple[int, int] | None = None,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        self.deploy = deploy
        mid = max(channels // reduction, 4)
        self.pool = _StaticGlobalAvgPool2d(input_size=input_size)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.ReLU(),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def switch_to_deploy(self, input_size: tuple[int, int] | None = None) -> None:
        if input_size is not None:
            self.pool.configure(input_size)
        self.deploy = True

    def forward(self, x: Tensor, hp: Tensor, lp: Tensor) -> Tensor:
        feat = hp + lp
        attn = self.fc(self.pool(feat))
        return feat * attn


class ECAGate(nn.Module):
    """Efficient Channel Attention baseline using 1D channel convolution."""

    def __init__(
        self,
        channels: int,
        gamma: int = 2,
        b: int = 1,
        input_size: tuple[int, int] | None = None,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        self.deploy = deploy
        t = int(abs((math.log2(max(channels, 2)) + b) / gamma))
        k = t if t % 2 else t + 1
        k = max(k, 3)
        self.pool = _StaticGlobalAvgPool2d(input_size=input_size)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def switch_to_deploy(self, input_size: tuple[int, int] | None = None) -> None:
        if input_size is not None:
            self.pool.configure(input_size)
        self.deploy = True

    def forward(self, x: Tensor, hp: Tensor, lp: Tensor) -> Tensor:
        feat = hp + lp
        y = self.pool(feat)  # (B, C, 1, 1)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        return feat * self.sigmoid(y)


class CBAMGate(nn.Module):
    """Convolutional Block Attention Module (channel + spatial attention) baseline."""

    def __init__(
        self,
        channels: int,
        reduction: int = 4,
        spatial_kernel: int = 7,
        input_size: tuple[int, int] | None = None,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        self.deploy = deploy
        mid = max(channels // reduction, 4)
        self.avg_pool = _StaticGlobalAvgPool2d(input_size=input_size)
        self.static_input_size = input_size
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(mid, channels, kernel_size=1, bias=False),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=spatial_kernel // 2, bias=False),
            nn.Sigmoid(),
        )
        self.sigmoid = nn.Sigmoid()

    def switch_to_deploy(self, input_size: tuple[int, int] | None = None) -> None:
        if input_size is not None:
            self.avg_pool.configure(input_size)
            self.static_input_size = input_size
        self.deploy = True

    def forward(self, x: Tensor, hp: Tensor, lp: Tensor) -> Tensor:
        feat = hp + lp
        avg_out = self.mlp(self.avg_pool(feat))
        max_pool = feat.amax(dim=(-2, -1), keepdim=True)
        max_out = self.mlp(max_pool)
        ch_attn = self.sigmoid(avg_out + max_out)
        feat = feat * ch_attn

        sp_avg = feat.mean(dim=1, keepdim=True)
        sp_max = feat.amax(dim=1, keepdim=True)
        sp_attn = self.spatial(torch.cat([sp_avg, sp_max], dim=1))
        return feat * sp_attn


class _GridContrastGateBase(nn.Module):
    """Shared local-vs-global grid contrast MLP for MeanContrastGate and ConAMGate."""

    def __init__(
        self,
        channels: int,
        out_channels: int,
        grid_size: int = 4,
        reduction: int = 4,
        input_size: tuple[int, int] | None = None,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.grid_size = grid_size
        self.deploy = deploy

        mid = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(2 * channels, mid, kernel_size=1, bias=True),
            nn.ReLU(),
            nn.Conv2d(mid, out_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.static_input_size: tuple[int, int] | None = None
        self.static_grid_size: tuple[int, int] | None = None
        self.static_pool: nn.AvgPool2d | None = None
        self.static_global_pool: nn.AvgPool2d | None = None
        if input_size is not None:
            self._configure_static_pools(input_size)

    def _configure_static_pools(self, input_size: tuple[int, int]) -> None:
        h, w = input_size
        (kh, kw), (sh, sw), (s_h, s_w) = compute_grid_pool_params(h, w, self.grid_size)
        self.static_input_size = (h, w)
        self.static_grid_size = (s_h, s_w)
        self.static_pool = nn.AvgPool2d(kernel_size=(kh, kw), stride=(sh, sw))
        self.static_global_pool = nn.AvgPool2d(kernel_size=(s_h, s_w), stride=(s_h, s_w))

    def switch_to_deploy(self, input_size: tuple[int, int] | None = None) -> None:
        if input_size is not None:
            self._configure_static_pools(input_size)
        self.deploy = True

    def _compute_attention(self, signal: Tensor) -> Tensor:
        h, w = int(signal.shape[-2]), int(signal.shape[-1])
        if (
            self.static_pool is not None
            and self.static_global_pool is not None
            and (self.deploy or (h, w) == self.static_input_size)
        ):
            assert self.static_input_size is not None and self.static_grid_size is not None
            r = self.static_pool(signal)
            g = self.static_global_pool(r)
            grid_hw = self.static_grid_size
            target_hw = self.static_input_size
        else:
            (kh, kw), (sh, sw), grid_hw = compute_grid_pool_params(h, w, self.grid_size)
            r = F.avg_pool2d(signal, kernel_size=(kh, kw), stride=(sh, sw))
            g = F.avg_pool2d(r, kernel_size=grid_hw, stride=grid_hw)
            target_hw = (h, w)

        attn = self.mlp(torch.cat([r, r - g], dim=1))
        if grid_hw != target_hw:
            attn = F.interpolate(attn, size=target_hw, mode="nearest")
        return attn


class MeanContrastGate(_GridContrastGateBase):
    """Mean-Contrast Gate ablation: pools raw x instead of high-frequency energy |HP(x)|."""

    def __init__(
        self,
        channels: int,
        grid_size: int = 4,
        reduction: int = 4,
        input_size: tuple[int, int] | None = None,
        deploy: bool = False,
    ) -> None:
        super().__init__(
            channels=channels,
            out_channels=2 * channels,
            grid_size=grid_size,
            reduction=reduction,
            input_size=input_size,
            deploy=deploy,
        )

    def forward(self, x: Tensor, hp: Tensor, lp: Tensor) -> Tensor:
        attn = self._compute_attention(x)
        a_hp = attn[:, : self.channels]
        a_lp = attn[:, self.channels :]
        return (1.0 + a_hp) * hp + (1.0 + a_lp) * lp


class ConAMGate(_GridContrastGateBase):
    """Contrast-Aware Attention Module (ConAM) baseline over combined feature map."""

    def __init__(
        self,
        channels: int,
        grid_size: int = 4,
        reduction: int = 4,
        input_size: tuple[int, int] | None = None,
        deploy: bool = False,
    ) -> None:
        super().__init__(
            channels=channels,
            out_channels=channels,
            grid_size=grid_size,
            reduction=reduction,
            input_size=input_size,
            deploy=deploy,
        )

    def forward(self, x: Tensor, hp: Tensor, lp: Tensor) -> Tensor:
        feat = hp + lp
        attn = self._compute_attention(feat)
        return (1.0 + attn) * feat


def build_gate(
    *,
    gate_type: GateType,
    channels: int,
    grid_size: int = 4,
    reduction: int = 4,
    input_size: tuple[int, int] | None = None,
    deploy: bool = False,
) -> nn.Module:
    """Instantiate a baseline gating module by canonical gate_type name."""
    if gate_type == "se":
        return SEGate(channels=channels, reduction=reduction, input_size=input_size, deploy=deploy)
    if gate_type == "eca":
        return ECAGate(channels=channels, input_size=input_size, deploy=deploy)
    if gate_type == "cbam":
        return CBAMGate(channels=channels, reduction=reduction, input_size=input_size, deploy=deploy)
    if gate_type == "conam":
        return ConAMGate(
            channels=channels,
            grid_size=grid_size,
            reduction=reduction,
            input_size=input_size,
            deploy=deploy,
        )
    if gate_type == "mean_contrast":
        return MeanContrastGate(
            channels=channels,
            grid_size=grid_size,
            reduction=reduction,
            input_size=input_size,
            deploy=deploy,
        )
    raise ValueError(f"Unsupported baseline gate_type {gate_type!r}.")
