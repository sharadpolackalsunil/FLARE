"""Numerical equivalence tests between train-mode and folded deploy-mode modules."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig
from flare.models.flare_block import FLAREv2Block
from flare.models.ops import HPEnergyContrastGate, RepSoftmaxLPConv, RepZeroDCConv


def _run_synthetic_train_steps(module: nn.Module, x: torch.Tensor, steps: int = 3) -> None:
    """Update BN running stats with non-zero-mean inputs before testing eval/deploy folding."""
    module.train()
    with torch.no_grad():
        for i in range(steps):
            _ = module(x + float(i + 1) * 0.5)
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            if m.weight is not None:
                m.weight.data.uniform_(0.5, 1.5)
            if m.bias is not None:
                m.bias.data.uniform_(-0.3, 0.3)


@pytest.mark.parametrize("k", [3, 5])
@pytest.mark.parametrize("zero_dc", [True, False])
def test_rep_zero_dc_conv_fold_equivalence(k: int, zero_dc: bool) -> None:
    torch.manual_seed(42)
    x = torch.randn(2, 64, 56, 56)
    mod = RepZeroDCConv(64, k=k, zero_dc=zero_dc)
    _run_synthetic_train_steps(mod, x)

    mod.eval()
    with torch.no_grad():
        y_train = mod(x)
        mod.switch_to_deploy()
        y_deploy = mod(x)

    max_diff = float((y_train - y_deploy).abs().max().item())
    assert max_diff < 1e-5, f"RepZeroDCConv fold mismatch: {max_diff:.3e}"


@pytest.mark.parametrize("softmax_lp", [True, False])
def test_rep_softmax_lp_conv_fold_equivalence(softmax_lp: bool) -> None:
    torch.manual_seed(43)
    x = torch.randn(2, 64, 56, 56)
    mod = RepSoftmaxLPConv(64, k=7, softmax_lp=softmax_lp)
    with torch.no_grad():
        for p in mod.parameters():
            p.uniform_(-0.8, 0.8)
    _run_synthetic_train_steps(mod, x)

    mod.eval()
    with torch.no_grad():
        y_train = mod(x)
        mod.switch_to_deploy()
        y_deploy = mod(x)

    max_diff = float((y_train - y_deploy).abs().max().item())
    assert max_diff < 1e-5, f"RepSoftmaxLPConv fold mismatch: {max_diff:.3e}"


@pytest.mark.parametrize("energy_mode", ["l1", "l2"])
@pytest.mark.parametrize("spatial_size", [(56, 56), (14, 14), (7, 7)])
def test_hp_energy_gate_static_fold_equivalence(
    energy_mode: str,
    spatial_size: tuple[int, int],
) -> None:
    torch.manual_seed(44)
    x = torch.randn(2, 64, *spatial_size)
    gate = HPEnergyContrastGate(64, grid_size=4, reduction=4, energy_mode=energy_mode)  # type: ignore[arg-type]

    gate.eval()
    with torch.no_grad():
        hp_train, lp_train = gate(x)
        gate.switch_to_deploy(input_size=spatial_size)
        hp_deploy, lp_deploy = gate(x)

    diff_hp = float((hp_train - hp_deploy).abs().max().item())
    diff_lp = float((lp_train - lp_deploy).abs().max().item())
    assert max(diff_hp, diff_lp) < 1e-6


@pytest.mark.parametrize("energy_mode", ["l1", "l2"])
@pytest.mark.parametrize("act", ["hardswish", "relu"])
@pytest.mark.parametrize("use_zero_dc", [True, False])
@pytest.mark.parametrize("use_softmax_lp", [True, False])
def test_flare_v2_block_fold_equivalence(
    energy_mode: str,
    act: str,
    use_zero_dc: bool,
    use_softmax_lp: bool,
) -> None:
    torch.manual_seed(45)
    x = torch.randn(2, 64, 56, 56)
    block = FLAREv2Block(
        channels=64,
        energy_mode=energy_mode,  # type: ignore[arg-type]
        act=act,  # type: ignore[arg-type]
        use_zero_dc=use_zero_dc,
        use_softmax_lp=use_softmax_lp,
    )
    _run_synthetic_train_steps(block, x)

    block.eval()
    with torch.no_grad():
        y_train = block(x)
        block.switch_to_deploy(input_size=(56, 56))
        y_deploy = block(x)

    max_diff = float((y_train - y_deploy).abs().max().item())
    assert max_diff < 1e-5, f"FLAREv2Block fold mismatch: {max_diff:.3e}"


def test_flare_v2_block_fold_equivalence_without_input_size() -> None:
    torch.manual_seed(46)
    x = torch.randn(2, 64, 56, 56)
    block = FLAREv2Block(channels=64)
    _run_synthetic_train_steps(block, x)

    block.eval()
    with torch.no_grad():
        y_train = block(x)
        block.switch_to_deploy()
        y_deploy = block(x)

    max_diff = float((y_train - y_deploy).abs().max().item())
    assert max_diff < 1e-5, f"FLAREv2Block fold mismatch (no input_size): {max_diff:.3e}"


@pytest.mark.parametrize("gate_placement", ["all", "stage_end", "p2_p3"])
def test_flare_backbone_fold_equivalence(gate_placement: str) -> None:
    torch.manual_seed(47)
    x = torch.randn(2, 3, 224, 224)
    cfg = FLAREBackboneConfig(
        widths=(16, 32, 64, 128),
        depths=(2, 2, 2, 2),
        gate_placement=gate_placement,  # type: ignore[arg-type]
    )
    backbone = FLAREBackbone(cfg)
    _run_synthetic_train_steps(backbone, x)

    backbone.eval()
    with torch.no_grad():
        outs_train = backbone(x)
        backbone.switch_to_deploy(input_size=(224, 224))
        outs_deploy = backbone(x)

    for stage_idx, (yt, yd) in enumerate(zip(outs_train, outs_deploy)):
        max_diff = float((yt - yd).abs().max().item())
        assert max_diff < 1e-5, f"Stage {stage_idx} fold mismatch: {max_diff:.3e}"
