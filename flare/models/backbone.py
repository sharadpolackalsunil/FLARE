"""4-stage FLAREBackbone producing multi-scale features P2-P5 at strides 4, 8, 16, 32."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch.nn as nn
from torch import Tensor

from flare.models.flare_block import ConvBNAct, FLAREv2Block, OpMode
from flare.models.ops import EnergyMode, GatePlacement, GateType


@dataclass(frozen=True)
class FLAREBackboneConfig:
    """Explicit configuration for FLAREBackbone and controlled ablations."""

    in_channels: int = 3
    widths: tuple[int, int, int, int] = (32, 64, 128, 256)
    depths: tuple[int, int, int, int] = (2, 2, 4, 2)
    expand_ratio: float = 2.0
    hp_kernel: int = 5
    lp_kernel: int = 7
    grid_size: int = 4
    gate_reduction: int = 4
    energy_mode: EnergyMode = "l1"
    act: Literal["hardswish", "relu"] = "hardswish"
    gate_act: Literal["hardswish", "relu"] = "relu"
    use_zero_dc: bool = True
    use_softmax_lp: bool = True
    gate_type: GateType = "hp_energy"
    gate_placement: GatePlacement = "all"
    op_mode: OpMode = "flare"
    input_size: tuple[int, int] | None = None


def _resolve_block_gate(
    gate_type: GateType,
    gate_placement: GatePlacement,
    stage_idx: int,
    block_idx: int,
    stage_depth: int,
) -> GateType:
    if gate_placement == "all":
        return gate_type
    if gate_placement == "stage_end":
        return gate_type if block_idx == stage_depth - 1 else "none"
    if gate_placement == "p2_p3":
        return gate_type if stage_idx < 2 else "none"
    raise ValueError(
        f"Invalid gate_placement {gate_placement!r}; expected 'all', 'stage_end', or 'p2_p3'."
    )


class FLAREBackbone(nn.Module):
    """4-stage edge forensic backbone outputting (P2, P3, P4, P5) at strides (4, 8, 16, 32)."""

    STRIDES: tuple[int, int, int, int] = (4, 8, 16, 32)

    def __init__(
        self,
        config: FLAREBackboneConfig | None = None,
        *,
        deploy: bool = False,
        **overrides: object,
    ) -> None:
        super().__init__()
        if config is None:
            config = FLAREBackboneConfig(**overrides)  # type: ignore[arg-type]
        elif overrides:
            merged = {**config.__dict__, **overrides}
            config = FLAREBackboneConfig(**merged)  # type: ignore[arg-type]

        if len(config.widths) != 4 or len(config.depths) != 4:
            raise ValueError("FLAREBackbone requires exactly 4 stage widths and depths.")
        if any(d < 1 for d in config.depths):
            raise ValueError(f"All stage depths must be >= 1, got {config.depths}.")
        if config.input_size is not None:
            self._validate_input_size(config.input_size)

        self.config = config
        self.out_channels = config.widths
        self.deploy = deploy
        self.input_size = config.input_size

        stem_mid = max(16, config.widths[0] // 2)
        self.stem = nn.Sequential(
            ConvBNAct(
                config.in_channels,
                stem_mid,
                kernel_size=3,
                stride=2,
                act=config.act,
                deploy=deploy,
            ),
            ConvBNAct(
                stem_mid,
                config.widths[0],
                kernel_size=3,
                stride=2,
                act=config.act,
                deploy=deploy,
            ),
        )

        self.downsamplers = nn.ModuleList()
        self.stages = nn.ModuleList()

        for stage_idx in range(4):
            c_stage = config.widths[stage_idx]
            depth = config.depths[stage_idx]
            stride = self.STRIDES[stage_idx]
            stage_hw = (
                (config.input_size[0] // stride, config.input_size[1] // stride)
                if config.input_size is not None
                else None
            )

            if stage_idx > 0:
                c_prev = config.widths[stage_idx - 1]
                self.downsamplers.append(
                    nn.Sequential(
                        ConvBNAct(
                            c_prev,
                            c_prev,
                            kernel_size=3,
                            stride=2,
                            groups=c_prev,
                            act=config.act,
                            deploy=deploy,
                        ),
                        ConvBNAct(
                            c_prev,
                            c_stage,
                            kernel_size=1,
                            stride=1,
                            padding=0,
                            act="none",
                            deploy=deploy,
                        ),
                    )
                )

            blocks = [
                FLAREv2Block(
                    channels=c_stage,
                    expand_ratio=config.expand_ratio,
                    hp_kernel=config.hp_kernel,
                    lp_kernel=config.lp_kernel,
                    grid_size=config.grid_size,
                    gate_reduction=config.gate_reduction,
                    energy_mode=config.energy_mode,
                    act=config.act,
                    gate_act=config.gate_act,
                    use_zero_dc=config.use_zero_dc,
                    use_softmax_lp=config.use_softmax_lp,
                    gate_type=_resolve_block_gate(
                        config.gate_type,
                        config.gate_placement,
                        stage_idx,
                        block_idx,
                        depth,
                    ),
                    op_mode=config.op_mode,
                    input_size=stage_hw,
                    deploy=deploy,
                )
                for block_idx in range(depth)
            ]
            self.stages.append(nn.Sequential(*blocks))

    @staticmethod
    def _validate_input_size(input_size: tuple[int, int]) -> None:
        h, w = input_size
        if h < 32 or w < 32 or h % 32 != 0 or w % 32 != 0:
            raise ValueError(f"input_size must be >= 32 and divisible by 32, got {input_size}.")

    def switch_to_deploy(self, input_size: tuple[int, int] | None = None) -> None:
        """Fold all Conv+BN, RepZeroDCConv, RepSoftmaxLPConv, and gate pooling layers."""
        if self.deploy:
            return

        target_size = input_size if input_size is not None else self.input_size
        if target_size is not None:
            self._validate_input_size(target_size)

        for layer in self.stem:
            if isinstance(layer, ConvBNAct):
                layer.switch_to_deploy()

        for down in self.downsamplers:
            for layer in down:  # type: ignore[attr-defined]
                if isinstance(layer, ConvBNAct):
                    layer.switch_to_deploy()

        for stage_idx, stage in enumerate(self.stages):
            stride = self.STRIDES[stage_idx]
            stage_hw = (target_size[0] // stride, target_size[1] // stride) if target_size is not None else None
            for block in stage:  # type: ignore[attr-defined]
                if isinstance(block, FLAREv2Block):
                    block.switch_to_deploy(input_size=stage_hw)

        self.input_size = target_size
        self.deploy = True

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        feat = self.stem(x)
        outputs: list[Tensor] = []
        for stage_idx, stage in enumerate(self.stages):
            if stage_idx > 0:
                feat = self.downsamplers[stage_idx - 1](feat)
            feat = stage(feat)
            outputs.append(feat)
        return outputs[0], outputs[1], outputs[2], outputs[3]
