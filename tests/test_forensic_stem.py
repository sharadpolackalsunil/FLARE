"""ForensicStem: SRM/zero-DC invariants, fold equivalence, ONNX whitelist, backbone wiring."""

from __future__ import annotations

import pytest
import torch

from flare.export.to_onnx import export_backbone_to_onnx
from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig
from flare.models.stem import FixedSRM, ForensicStem, build_stem, srm_kernels


def _train_then_eval(module: torch.nn.Module, steps: int = 3, shape=(4, 3, 32, 32)) -> None:
    module.train()
    with torch.no_grad():
        for _ in range(steps):
            module(torch.randn(*shape))
    module.eval()


def test_srm_kernels_are_zero_sum_and_fixed():
    w = srm_kernels(3)
    assert w.shape == (9, 1, 5, 5)
    assert w.sum(dim=(-2, -1)).abs().max() < 1e-6            # AGENT.md zero-DC tolerance
    srm = FixedSRM(3)
    assert not any(p.requires_grad for p in srm.parameters())
    y = srm(torch.ones(1, 3, 16, 16) * 3.7)
    assert y[..., 2:-2, 2:-2].abs().max() < 1e-6            # constant image -> no residual (interior)


@pytest.mark.parametrize("stem_type", ["rgb_srm", "forensic"])
def test_stem_fold_equivalence(stem_type):
    torch.manual_seed(0)
    stem = build_stem(stem_type, 3, 32, act="hardswish", deploy=False)
    _train_then_eval(stem)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        y_train = stem(x)
        stem.switch_to_deploy()
        y_deploy = stem(x)
    assert y_train.shape == (2, 32, 16, 16)
    assert (y_train - y_deploy).abs().max() < 1e-5


def test_learned_branch_stays_zero_dc_after_fold():
    torch.manual_seed(1)
    stem = ForensicStem(3, 32, zdc_multiplier=4)
    _train_then_eval(stem)
    stem.switch_to_deploy()
    k = stem.zdc.reparam_conv.weight
    assert k.shape[0] == 12 and k.sum(dim=(-2, -1)).abs().max() < 1e-6
    br = stem.branches(torch.full((1, 3, 24, 24), 0.8))
    assert br["zdc"][..., 2:-2, 2:-2].abs().max() < 1e-5


def test_plain_stem_keeps_checkpoint_keys():
    keys = set(FLAREBackbone(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1)).state_dict())
    assert "stem.0.conv.weight" in keys and "stem.1.bn.running_var" in keys


@pytest.mark.parametrize("stem_type", ["rgb_srm", "forensic"])
def test_backbone_with_forensic_stem_exports_within_whitelist(stem_type):
    torch.manual_seed(3)
    bb = FLAREBackbone(FLAREBackboneConfig(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1), stem_type=stem_type))
    _train_then_eval(bb, shape=(2, 3, 64, 64))
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        ref = bb(x)
    model = export_backbone_to_onnx(bb, None, input_size=(224, 224))   # strict whitelist + ORT check inside
    assert model is not None
    with torch.no_grad():
        out = bb(x)
    for a, b in zip(ref, out):
        assert (a - b).abs().max() < 1e-4


def test_invalid_stem_type():
    with pytest.raises(ValueError):
        build_stem("srm_only", 3, 16, act="relu", deploy=False)  # type: ignore[arg-type]
