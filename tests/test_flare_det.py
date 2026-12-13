"""FLARE-Det assembly: exact block re-use, trace shortcut, shapes, fold, ONNX whitelist."""

from __future__ import annotations

import pytest
import torch

from flare.export.to_onnx import export_det_to_onnx
from flare.models.backbone import FLAREBackboneConfig
from flare.models.flare_det import FLAREDet, FLAREDetConfig, block_forward_ex
from flare.models.head import dfl_expectation

SMALL = FLAREBackboneConfig(widths=(16, 32, 64, 128), depths=(2, 1, 1, 1), stem_type="forensic")


def _det(**kw) -> FLAREDet:
    torch.manual_seed(0)
    return FLAREDet(FLAREDetConfig(backbone=SMALL, neck_width=32, head_width=32, boundary_width=16, **kw))


def _warm(model: torch.nn.Module, size=64) -> None:
    model.train()
    with torch.no_grad():
        for _ in range(3):
            model(torch.randn(2, 3, size, size))
    model.eval()


def test_block_forward_ex_matches_block_and_returns_hp():
    det = _det()
    _warm(det)
    block = det.backbone.stages[0][0]
    x = torch.randn(2, 16, 16, 16)
    with torch.no_grad():
        y, hp, a_hp = block_forward_ex(block, x)
        assert torch.allclose(y, block(x), atol=1e-6)
        assert torch.allclose(hp, block.op.hp_conv(x))
    assert a_hp is not None and a_hp.shape == x.shape


def test_backbone_forward_equals_backbone_and_trace_is_hp():
    det = _det()
    _warm(det)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        outs, trace, _ = det.backbone_forward(x)
        ref = det.backbone(x)
    for a, b in zip(outs, ref):
        assert torch.allclose(a, b, atol=1e-5)
    assert trace.shape == outs[0].shape and not torch.allclose(trace, outs[0])


def test_output_shapes_types_and_gates():
    det = _det(n_types=5, return_gate_attention=True)
    out = det(torch.randn(2, 3, 128, 128))
    for (box, obj, cls), s in zip(out["levels"], det.STRIDES):
        assert box.shape == (2, 64, 128 // s, 128 // s) and obj.shape[1] == 1 and cls.shape[1] == 5
    assert out["seg"].shape == (2, 2, 32, 32) and out["seg_names"] == ("mask", "boundary")
    assert len(out["gates"]) == 5 and out["gates"][0][2].shape[1] == 16


def test_ablation_switches():
    off = _det(trace_shortcut=False, boundary_head=False, mask_head=False)
    out = off(torch.randn(1, 3, 64, 64))
    assert out["seg"] is None and out["seg_names"] == ()
    only_b = _det(mask_head=False)(torch.randn(1, 3, 64, 64))
    assert only_b["seg"].shape[1] == 1 and only_b["seg_names"] == ("boundary",)
    with pytest.raises(ValueError, match="trace_shortcut"):
        FLAREDet(FLAREDetConfig(backbone=FLAREBackboneConfig(op_mode="repdw", use_zero_dc=False,
                                                             use_softmax_lp=False, gate_type="none")))


def test_dfl_expectation():
    logits = torch.full((1, 4 * 16, 2, 2), -1e4)
    logits[:, 3] = 1e4                                # bin 3 for the first side
    d = dfl_expectation(logits, 16)
    assert d.shape == (1, 4, 2, 2) and float(d[0, 0, 0, 0]) == pytest.approx(3.0)
    assert float(d[0, 1, 0, 0]) == pytest.approx(7.5)                 # uniform bins -> mean of 0..15


def test_fold_equivalence_and_onnx_whitelist():
    det = _det(n_types=2)
    _warm(det, size=128)
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        ref = det.forward_export(x)
    model = export_det_to_onnx(det, None, input_size=(128, 128))     # folds, strict whitelist, ORT check
    with torch.no_grad():
        out = det.forward_export(x)
    assert len(out) == 10 and det.deploy
    for a, b in zip(ref, out):
        assert (a - b).abs().max() < 1e-4
    assert [o.name for o in model.graph.output][-1] == "seg_s4"


def test_default_detector_gates_once_per_stage():
    """Default FLARE-Det gates only the last block of each stage (issue #14 latency)."""
    from flare.models.ops import HPEnergyContrastGate

    det = FLAREDet()
    assert det.config.backbone.gate_placement == "stage_end"
    gates = [m for m in det.backbone.modules() if isinstance(m, HPEnergyContrastGate)]
    assert len(gates) == 4  # one per stage


def test_input_not_divisible_by_32_raises_clear_error():
    det = _det()
    with pytest.raises(ValueError, match="divisible by 32"):
        det(torch.randn(1, 3, 100, 100))


def test_det_onnx_jetson_nano_opset13_static():
    """Detector export for the Jetson Nano: opset 13, no run-time Shape ops, no HardSwish (issue #13)."""
    det = _det(n_types=2)
    _warm(det, size=128)
    model = export_det_to_onnx(det, None, input_size=(416, 416), fp16_zero_dc=True)
    assert model.opset_import[0].version == 13
    ops = {n.op_type for n in model.graph.node}
    assert "Shape" not in ops and "HardSwish" not in ops
    for vi in list(model.graph.input) + list(model.graph.output):
        assert all(d.dim_value > 0 for d in vi.type.tensor_type.shape.dim)
