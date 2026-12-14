"""FLARE-Det: forensic stem + FLARE backbone + PAN-lite neck + anchor-free head (AGENT.md Phase 2).

Single pass over a full frame: per-cell forgery objectness, boxes (DFL), forgery type,
and a stride-4 blending-boundary map. The P2 trace shortcut routes the high-pass path of
the last stride-4 FLARE block to the boundary branch. Contrast-gate attention maps can be
returned for the optional auxiliary mask supervision.

The stages are run block by block through :func:`block_forward_ex`, which reproduces
``FLAREv2Block.forward`` exactly while also returning the HP map and the HP gate
attention, so the backbone modules (and their checkpoints) are reused unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig
from flare.models.flare_block import FLAREv2Block
from flare.models.head import FLAREDetHead
from flare.models.neck import PANLiteNeck
from flare.models.ops import FLAREv2Op, HPEnergyContrastGate

TYPE_NAMES_DEFAULT = ("face_swap", "reenactment", "gan", "diffusion_edit", "inpainting")


def block_forward_ex(block: FLAREv2Block, x: Tensor) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """(block output, HP map or None, HP gate attention a_hp or None); identical output to block(x)."""
    op = block.op
    hp = a_hp = None
    if isinstance(op, FLAREv2Op):
        hp = op.hp_conv(x)
        lp = op.lp_conv(x)
        if op.gate is None:
            y = hp + lp
        elif isinstance(op.gate, HPEnergyContrastGate):
            a_hp, a_lp = op.gate(hp)
            y = (1.0 + a_hp) * hp + (1.0 + a_lp) * lp
        else:
            y = op.gate(x, hp, lp)
    else:
        y = op(x)
    y = block.act(block.expand(y))
    y = block.project(y)
    if block.project_bn is not None:
        y = block.project_bn(y)
    return x + y, hp, a_hp


@dataclass
class FLAREDetConfig:
    # Gate once per stage: gating every block costs ~46% of latency (CPU ORT profile) and the
    # gate's pooling/upsampling is memory-bound on the Jetson Nano (issue #14).
    backbone: FLAREBackboneConfig = field(
        default_factory=lambda: FLAREBackboneConfig(stem_type="forensic", gate_placement="stage_end"))
    neck_width: int = 64
    boundary_width: int = 32
    head_width: int = 64
    n_types: int = 0                     # 0 = objectness only (real/fake), no type branch
    reg_max: int = 16
    trace_shortcut: bool = True          # ablation: P2 HP trace (True) vs full P2 features (False)
    boundary_head: bool = True           # ablation: boundary map on/off
    mask_head: bool = True               # forged-pixel mask channel (for mask IoU)
    return_gate_attention: bool = False  # for the optional auxiliary gate-mask loss
    act: Literal["hardswish", "relu"] = "hardswish"


class FLAREDet(nn.Module):
    STRIDES = (8, 16, 32)

    def __init__(self, config: FLAREDetConfig | None = None, *, deploy: bool = False) -> None:
        super().__init__()
        self.config = config or FLAREDetConfig()
        cfg = self.config
        if cfg.trace_shortcut and cfg.backbone.op_mode != "flare":
            raise ValueError("trace_shortcut needs op_mode='flare' (the RepDW op has no HP path)")
        self.backbone = FLAREBackbone(cfg.backbone, deploy=deploy)
        c = self.backbone.out_channels
        self.seg_names = tuple(n for n, on in (("mask", cfg.mask_head), ("boundary", cfg.boundary_head)) if on)
        self.neck = PANLiteNeck(c, width=cfg.neck_width, trace_channels=c[0], boundary_width=cfg.boundary_width,
                                act=cfg.act, deploy=deploy, boundary=bool(self.seg_names))
        self.head = FLAREDetHead(self.neck.out_channels, n_types=cfg.n_types, reg_max=cfg.reg_max,
                                 width=cfg.head_width, act=cfg.act, deploy=deploy,
                                 seg_channels=len(self.seg_names))
        self.deploy = deploy

    # ------------------------------------------------------------------
    def backbone_forward(self, x: Tensor):
        """(P2, P3, P4, P5), the P2 trace, and HP gate attentions (stage, block, a_hp)."""
        bb = self.backbone
        feat = bb.stem(x)
        outs: list[Tensor] = []
        trace: Tensor | None = None
        gates: list[tuple[int, int, Tensor]] = []
        for si, stage in enumerate(bb.stages):
            if si > 0:
                feat = bb.downsamplers[si - 1](feat)
            for bi, block in enumerate(stage):  # type: ignore[arg-type]
                feat, hp, a_hp = block_forward_ex(block, feat)
                if si == 0 and bi == len(stage) - 1:  # type: ignore[arg-type]
                    trace = hp
                if a_hp is not None and self.config.return_gate_attention:
                    gates.append((si, bi, a_hp))
            outs.append(feat)
        if not self.config.trace_shortcut or trace is None:
            trace = outs[0]
        return tuple(outs), trace, gates

    def _check_input(self, x: Tensor) -> None:
        h, w = int(x.shape[-2]), int(x.shape[-1])
        if h % 32 or w % 32:
            raise ValueError(f"FLARE-Det input must be divisible by 32 (strides up to 32), got {h}x{w}; "
                             "letterbox/pad the frame, e.g. to 416x416.")

    def forward(self, x: Tensor):
        """Training/eval form: dict with per-level (box, obj, cls), stride-4 seg logits
        (channels named by ``seg_names``), and gate maps when requested."""
        self._check_input(x)
        (p2, p3, p4, p5), trace, gates = self.backbone_forward(x)
        b4, n3, n4, n5 = self.neck(trace, p3, p4, p5)
        levels, boundary = self.head(b4, (n3, n4, n5))
        out = {"levels": levels, "seg": boundary if self.seg_names else None, "seg_names": self.seg_names,
               "strides": self.STRIDES}
        if self.config.return_gate_attention:
            out["gates"] = gates
        return out

    def forward_export(self, x: Tensor) -> tuple[Tensor, ...]:
        """Flat tuple for ONNX: (box3, obj3, [cls3], box4, obj4, [cls4], box5, obj5, [cls5], [seg])."""
        out = self.forward(x)
        flat: list[Tensor] = []
        for box, obj, cls in out["levels"]:
            flat += [box, obj] + ([cls] if cls is not None else [])
        if out["seg"] is not None:
            flat.append(out["seg"])
        return tuple(flat)

    def switch_to_deploy(self, input_size: tuple[int, int] | None = None) -> None:
        if self.deploy:
            return
        self.backbone.switch_to_deploy(input_size=input_size)
        self.neck.switch_to_deploy()
        self.head.switch_to_deploy()
        self.deploy = True

    def config_dict(self) -> dict:
        return asdict(self.config)


class ExportWrapper(nn.Module):
    """nn.Module whose forward is FLAREDet.forward_export (for torch.onnx.export)."""

    def __init__(self, det: FLAREDet) -> None:
        super().__init__()
        self.det = det

    def forward(self, x: Tensor) -> tuple[Tensor, ...]:
        return self.det.forward_export(x)


def config_from_dict(d: dict) -> FLAREDetConfig:
    """Rebuild FLAREDetConfig from asdict() output (e.g. a train_det checkpoint)."""
    bb = dict(d["backbone"])
    for k in ("widths", "depths", "input_size"):
        if bb.get(k) is not None:
            bb[k] = tuple(bb[k])
    return FLAREDetConfig(**{**d, "backbone": FLAREBackboneConfig(**bb)})


def load_det_checkpoint(path: str, map_location: str = "cpu") -> FLAREDet:
    """FLARE-Det from a flare.det.train_det checkpoint (train-form weights, eval mode)."""
    ck = torch.load(path, map_location=map_location)
    det = FLAREDet(config_from_dict(ck["config"]))
    det.load_state_dict(ck["model"])
    return det.eval()


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

