"""ONNX opset-13 (Jetson Nano) and opset-17 export and deploy-time op whitelist tests for FLAREBackbone."""

from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

import pytest
import torch

from flare.export.to_onnx import (
    ALLOWED_ONNX_OPS,
    FORBIDDEN_ONNX_OPS,
    check_onnx_ops,
    export_backbone_to_onnx,
    verify_all_deployed,
)
from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig
from flare.models.ops import HPEnergyContrastGate


@pytest.mark.parametrize("input_size", [(224, 224), (512, 512)])
@pytest.mark.parametrize("energy_mode", ["l1", "l2"])
def test_backbone_onnx_ops_opset17(
    input_size: tuple[int, int],
    energy_mode: str,
) -> None:
    torch.manual_seed(77)
    cfg = FLAREBackboneConfig(
        widths=(16, 32, 64, 128),
        depths=(1, 1, 2, 1),
        energy_mode=energy_mode,  # type: ignore[arg-type]
    )
    backbone = FLAREBackbone(cfg)

    onnx_model = export_backbone_to_onnx(
        backbone,
        output_path=None,
        input_size=input_size,
        batch_size=1,
        opset_version=17,
        strict_whitelist=True,
        verify_ort=True,
    )

    extra_allowed = ("Shape", "Identity") if importlib.util.find_spec("onnxscript") is None else ()
    ops = check_onnx_ops(onnx_model, strict_whitelist=True, extra_allowed_ops=extra_allowed)
    assert set(ops).isdisjoint(FORBIDDEN_ONNX_OPS)
    assert set(ops).issubset(ALLOWED_ONNX_OPS | set(extra_allowed))

    # Verify static input and output shapes (no dynamic dims).
    for value_info in list(onnx_model.graph.input) + list(onnx_model.graph.output):
        for dim in value_info.type.tensor_type.shape.dim:
            assert dim.dim_value > 0, f"Dynamic dimension found on {value_info.name}: {dim}"
            assert not dim.dim_param


@pytest.mark.parametrize("gate_placement", ["all", "stage_end", "p2_p3"])
def test_backbone_onnx_gate_placements(gate_placement: str) -> None:
    torch.manual_seed(78)
    cfg = FLAREBackboneConfig(
        widths=(16, 32, 64, 128),
        depths=(2, 2, 2, 2),
        gate_placement=gate_placement,  # type: ignore[arg-type]
    )
    backbone = FLAREBackbone(cfg)
    onnx_model = export_backbone_to_onnx(
        backbone,
        output_path=None,
        input_size=(224, 224),
        batch_size=1,
        opset_version=17,
        strict_whitelist=True,
        verify_ort=True,
    )
    extra_allowed = ("Shape", "Identity") if importlib.util.find_spec("onnxscript") is None else ()
    ops = check_onnx_ops(onnx_model, strict_whitelist=True, extra_allowed_ops=extra_allowed)
    assert set(ops).issubset(ALLOWED_ONNX_OPS | set(extra_allowed))


def test_no_silent_fallback_guards() -> None:
    backbone = FLAREBackbone(FLAREBackboneConfig(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1)))
    with pytest.raises(AssertionError, match="not folded"):
        verify_all_deployed(backbone)

    gate = HPEnergyContrastGate(channels=16)
    gate.eval()
    gate.switch_to_deploy()  # No static input_size supplied.
    with pytest.raises(AssertionError, match="lacks static input_size"):
        verify_all_deployed(gate)

    use_dynamo = importlib.util.find_spec("onnxscript") is not None
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(RuntimeError, match="static input_size"):
            torch.onnx.export(
                gate,
                (torch.randn(1, 16, 56, 56),),
                str(Path(tmpdir) / "gate.onnx"),
                opset_version=17,
                dynamo=use_dynamo,
            )


@pytest.mark.parametrize("input_size", [(320, 320), (416, 416), (512, 512)])
@pytest.mark.parametrize("gate_placement", ["all", "stage_end", "p2_p3"])
def test_backbone_onnx_opset13_jetson_nano(input_size: tuple[int, int], gate_placement: str) -> None:
    """Original Jetson Nano: TensorRT 8.2 parses ONNX up to opset 13 (issue #13).

    The graph must be opset 13, fully static (no run-time Shape arithmetic), and must not
    contain the opset-14 HardSwish op (PyTorch writes x * HardSigmoid(x) instead).
    """
    from flare.export.to_onnx import NANO_OPSET

    torch.manual_seed(13)
    cfg = FLAREBackboneConfig(widths=(16, 32, 64, 128), depths=(1, 1, 2, 1),
                              gate_placement=gate_placement)  # type: ignore[arg-type]
    onnx_model = export_backbone_to_onnx(FLAREBackbone(cfg), input_size=input_size,
                                         opset_version=NANO_OPSET, strict_whitelist=True, verify_ort=True)
    assert NANO_OPSET == 13
    assert onnx_model.opset_import[0].version == 13
    ops = {n.op_type for n in onnx_model.graph.node}
    assert "Shape" not in ops
    assert "HardSwish" not in ops
    assert "HardSigmoid" in ops
