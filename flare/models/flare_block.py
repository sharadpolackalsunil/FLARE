"""FLAREv2Block and deployable Conv-BN-Activation building blocks."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

from flare.models.ops import EnergyMode, FLAREv2Op, GateType, RepSoftmaxLPConv, fuse_conv2d_bn

ActivationName = Literal["hardswish", "relu", "none"]
OpMode = Literal["flare", "repdw"]


def make_activation(name: ActivationName) -> nn.Module:
    """Create an activation module from a canonical name."""
    if name == "hardswish":
        return nn.Hardswish()
    if name == "relu":
        return nn.ReLU()
    if name == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported activation {name!r}; expected 'hardswish', 'relu', or 'none'.")


def activation_class(name: Literal["hardswish", "relu"]) -> type[nn.Module]:
    """Return the activation class for gate MLPs."""
    if name == "hardswish":
        return nn.Hardswish
    if name == "relu":
        return nn.ReLU
    raise ValueError(f"Unsupported gate activation {name!r}; expected 'hardswish' or 'relu'.")


class ConvBNAct(nn.Module):
    """Standard Conv2d + BatchNorm2d + Activation block with exact BN folding for deploy."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
        act: ActivationName = "hardswish",
        deploy: bool = False,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.deploy = deploy
        self.act: nn.Module | None = None if act == "none" else make_activation(act)

        if deploy:
            self.conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=True,
            )
            self.bn: nn.BatchNorm2d | None = None
        else:
            self.conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            )
            self.bn = nn.BatchNorm2d(out_channels)

    def switch_to_deploy(self) -> None:
        """Fold BatchNorm2d into Conv2d bias and weights."""
        if self.deploy:
            return
        if self.bn is not None:
            self.conv = fuse_conv2d_bn(self.conv, self.bn)
            self.bn = None
        self.deploy = True

    def forward(self, x: Tensor) -> Tensor:
        y = self.conv(x)
        if self.bn is not None:
            y = self.bn(y)
        return self.act(y) if self.act is not None else y


class _RepDWGatedOp(nn.Module):
    """Single-branch RepDW conv optionally paired with a baseline gate."""

    def __init__(
        self,
        channels: int,
        lp_kernel: int,
        grid_size: int,
        gate_reduction: int,
        gate_type: GateType,
        input_size: tuple[int, int] | None,
        deploy: bool,
    ) -> None:
        super().__init__()
        self.conv = RepSoftmaxLPConv(
            channels=channels,
            k=lp_kernel,
            stride=1,
            softmax_lp=False,
            deploy=deploy,
        )
        if gate_type == "none":
            self.gate: nn.Module | None = None
        else:
            from flare.baselines.gates import build_gate

            self.gate = build_gate(
                gate_type=gate_type,
                channels=channels,
                grid_size=grid_size,
                reduction=gate_reduction,
                input_size=input_size,
                deploy=deploy,
            )

    def switch_to_deploy(self, input_size: tuple[int, int] | None = None) -> None:
        self.conv.switch_to_deploy()
        if self.gate is not None and hasattr(self.gate, "switch_to_deploy"):
            self.gate.switch_to_deploy(input_size=input_size)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv(x)
        if self.gate is None:
            return out
        return self.gate(x, out, torch.zeros_like(out))


class FLAREv2Block(nn.Module):
    """Residual FLAREv2 block: FLAREv2Op -> 1x1 expand -> Act -> 1x1 project -> BN -> + x."""

    def __init__(
        self,
        channels: int,
        expand_ratio: float = 2.0,
        hp_kernel: int = 5,
        lp_kernel: int = 7,
        grid_size: int = 4,
        gate_reduction: int = 4,
        energy_mode: EnergyMode = "l1",
        act: Literal["hardswish", "relu"] = "hardswish",
        gate_act: Literal["hardswish", "relu"] = "relu",
        use_zero_dc: bool = True,
        use_softmax_lp: bool = True,
        gate_type: GateType = "hp_energy",
        op_mode: OpMode = "flare",
        input_size: tuple[int, int] | None = None,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}.")
        if expand_ratio <= 0:
            raise ValueError(f"expand_ratio must be > 0, got {expand_ratio}.")
        if op_mode not in ("flare", "repdw"):
            raise ValueError(f"Unsupported op_mode {op_mode!r}; expected 'flare' or 'repdw'.")

        self.channels = channels
        self.op_mode = op_mode
        self.deploy = deploy
        hidden_channels = max(1, int(round(channels * expand_ratio)))

        if op_mode == "flare":
            self.op: nn.Module = FLAREv2Op(
                channels=channels,
                hp_kernel=hp_kernel,
                lp_kernel=lp_kernel,
                stride=1,
                grid_size=grid_size,
                gate_reduction=gate_reduction,
                energy_mode=energy_mode,
                gate_act_layer=activation_class(gate_act),
                use_zero_dc=use_zero_dc,
                use_softmax_lp=use_softmax_lp,
                gate_type=gate_type,
                input_size=input_size,
                deploy=deploy,
            )
        else:
            self.op = _RepDWGatedOp(
                channels=channels,
                lp_kernel=lp_kernel,
                grid_size=grid_size,
                gate_reduction=gate_reduction,
                gate_type=gate_type,
                input_size=input_size,
                deploy=deploy,
            )
        self.expand = nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=True)
        self.act = make_activation(act)

        if deploy:
            self.project = nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=True)
            self.project_bn: nn.BatchNorm2d | None = None
        else:
            self.project = nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False)
            self.project_bn = nn.BatchNorm2d(channels)

    def switch_to_deploy(self, input_size: tuple[int, int] | None = None) -> None:
        """Fold FLAREv2Op/RepDW and project Conv2d+BatchNorm2d for deployment."""
        if self.deploy:
            return
        if isinstance(self.op, (FLAREv2Op, _RepDWGatedOp)):
            self.op.switch_to_deploy(input_size=input_size)
        elif hasattr(self.op, "switch_to_deploy"):
            self.op.switch_to_deploy()
        if self.project_bn is not None:
            self.project = fuse_conv2d_bn(self.project, self.project_bn)
            self.project_bn = None
        self.deploy = True

    def forward(self, x: Tensor) -> Tensor:
        y = self.op(x)
        y = self.act(self.expand(y))
        y = self.project(y)
        if self.project_bn is not None:
            y = self.project_bn(y)
        return x + y
