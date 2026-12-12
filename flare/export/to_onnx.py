"""Static-shape ONNX export and deploy-time op whitelist verification."""

from __future__ import annotations

import argparse
import importlib.util
import tempfile
from pathlib import Path
from typing import Sequence, Iterable

import onnx
import torch
import torch.nn as nn

from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig
from flare.models.ops import HPEnergyContrastGate

FORBIDDEN_ONNX_OPS: frozenset[str] = frozenset(
    {
        "Softmax",
        "LayerNormalization",
        "GroupNorm",
        "InstanceNormalization",
        "Reshape",
        "Transpose",
        "Einsum",
        "AdaptiveAvgPool2d",
    }
)

ALLOWED_ONNX_OPS: frozenset[str] = frozenset(
    {
        "Conv",
        "AveragePool",
        "Sigmoid",
        "Relu",
        "HardSwish",
        "Resize",
        "Abs",
        "Mul",
        "Add",
        "Sub",
        "Concat",
        "Slice",
        "Constant",
    }
)


def _iter_graph_nodes(graph: onnx.GraphProto) -> Iterable[onnx.NodeProto]:
    for node in graph.node:
        yield node
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                yield from _iter_graph_nodes(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    yield from _iter_graph_nodes(subgraph)


def verify_all_deployed(model: nn.Module) -> None:
    """Ensure every foldable submodule is folded and no unfolded BatchNorm2d remains."""
    for name, module in model.named_modules():
        if hasattr(module, "deploy") and not bool(getattr(module, "deploy")):
            raise AssertionError(f"Module {name!r} ({type(module).__name__}) is not folded (deploy=False).")
        if isinstance(module, nn.BatchNorm2d):
            raise AssertionError(f"Unfolded BatchNorm2d found at {name!r} ({type(module).__name__}).")
        if isinstance(module, HPEnergyContrastGate) and module.static_pool is None:
            raise AssertionError(
                f"HPEnergyContrastGate at {name!r} lacks static input_size configuration for deployment."
            )


def check_onnx_ops(
    onnx_model: onnx.ModelProto,
    *,
    strict_whitelist: bool = True,
    extra_allowed_ops: Iterable[str] = (),
) -> list[str]:
    """Validate ONNX model integrity and fail on any forbidden or non-whitelisted ops."""
    onnx.checker.check_model(onnx_model)
    ops = sorted({node.op_type for node in _iter_graph_nodes(onnx_model.graph)})

    forbidden = sorted(set(ops) & FORBIDDEN_ONNX_OPS)
    if forbidden:
        raise AssertionError(f"Forbidden ONNX ops detected: {forbidden}. All ops: {ops}")

    if strict_whitelist:
        allowed = ALLOWED_ONNX_OPS | set(extra_allowed_ops)
        unexpected = sorted(set(ops) - allowed)
        if unexpected:
            raise AssertionError(f"Non-whitelisted ONNX ops detected: {unexpected}. All ops: {ops}")

    return ops


def export_backbone_to_onnx(
    model: nn.Module,
    output_path: str | Path | None = None,
    *,
    input_size: tuple[int, int] = (224, 224),
    in_channels: int = 3,
    batch_size: int = 1,
    opset_version: int = 17,
    strict_whitelist: bool = True,
    verify_ort: bool = True,
    output_names: Sequence[str] = ("p2", "p3", "p4", "p5"),
) -> onnx.ModelProto:
    """Fold model for static resolution, export to ONNX, and verify op whitelist & numerics."""
    h, w = input_size
    if h < 1 or w < 1 or batch_size < 1:
        raise ValueError(f"Invalid static shape ({batch_size}, {in_channels}, {h}, {w}).")

    model.eval()
    if hasattr(model, "switch_to_deploy"):
        model.switch_to_deploy(input_size=input_size)
    verify_all_deployed(model)

    first_param = next(model.parameters(), None)
    device = first_param.device if first_param is not None else torch.device("cpu")
    dtype = first_param.dtype if first_param is not None else torch.float32
    dummy = torch.randn(batch_size, in_channels, h, w, device=device, dtype=dtype)

    use_dynamo = importlib.util.find_spec("onnxscript") is not None

    def _export_to_file(file_path: Path) -> bytes:
        export_kwargs: dict[str, object] = {
            "opset_version": opset_version,
            "dynamo": use_dynamo,
            "input_names": ["images"],
            "output_names": list(output_names),
        }
        if use_dynamo:
            export_kwargs["external_data"] = False
        torch.onnx.export(model, (dummy,), str(file_path), **export_kwargs)  # type: ignore[arg-type]
        return file_path.read_bytes()

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = _export_to_file(out_file)
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_bytes = _export_to_file(Path(tmpdir) / "backbone.onnx")

    onnx_model = onnx.load_from_string(raw_bytes)
    actual_opset = onnx_model.opset_import[0].version
    if actual_opset != opset_version:
        raise AssertionError(f"Expected ONNX opset {opset_version}, got {actual_opset}.")

    extra_ops = ("Shape", "Identity") if not use_dynamo else ()
    check_onnx_ops(onnx_model, strict_whitelist=strict_whitelist, extra_allowed_ops=extra_ops)

    if verify_ort:
        import numpy as np
        import onnxruntime as ort

        with torch.no_grad():
            pt_outs = model(dummy)
        pt_list = [pt_outs] if isinstance(pt_outs, torch.Tensor) else list(pt_outs)

        sess = ort.InferenceSession(raw_bytes, providers=["CPUExecutionProvider"])
        ort_outs = sess.run(None, {sess.get_inputs()[0].name: dummy.detach().cpu().numpy()})
        if len(ort_outs) != len(pt_list):
            raise AssertionError(f"Output count mismatch: PyTorch={len(pt_list)} vs ORT={len(ort_outs)}.")
        for idx, (pt_t, ort_arr) in enumerate(zip(pt_list, ort_outs)):
            max_diff = float(np.max(np.abs(pt_t.detach().cpu().numpy() - ort_arr)))
            if max_diff >= 1e-4:
                raise AssertionError(f"ORT numerical mismatch on output {idx}: max_diff={max_diff:.3e}")

    return onnx_model


def export_det_to_onnx(
    det: nn.Module,
    output_path: str | Path | None = None,
    *,
    input_size: tuple[int, int] = (512, 512),
    opset_version: int = 17,
    strict_whitelist: bool = True,
    verify_ort: bool = True,
) -> onnx.ModelProto:
    """Fold FLARE-Det and export its raw head maps (no DFL softmax/NMS in the graph)."""
    from flare.models.flare_det import ExportWrapper

    det.eval()
    det.switch_to_deploy(input_size=input_size)  # type: ignore[operator]
    names = []
    for s in det.STRIDES:  # type: ignore[attr-defined]
        names += [f"box_s{s}", f"obj_s{s}"] + ([f"cls_s{s}"] if det.config.n_types > 0 else [])  # type: ignore[attr-defined]
    if det.seg_names:  # type: ignore[attr-defined]
        names.append("seg_s4")
    return export_backbone_to_onnx(ExportWrapper(det), output_path, input_size=input_size,
                                   opset_version=opset_version, strict_whitelist=strict_whitelist,
                                   verify_ort=verify_ort, output_names=names)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fold and export FLAREBackbone (or FLARE-Det) to static ONNX.")
    parser.add_argument("--det-ckpt", type=Path, default=None,
                        help="export a FLARE-Det checkpoint from flare.det.train_det instead of a fresh backbone")
    parser.add_argument("--output", type=Path, required=True, help="Destination .onnx file path.")
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-verify-ort", action="store_true")
    args = parser.parse_args()

    if args.det_ckpt is not None:
        from flare.models.flare_det import load_det_checkpoint

        onnx_model = export_det_to_onnx(load_det_checkpoint(str(args.det_ckpt)), args.output,
                                        input_size=(args.height, args.width), opset_version=args.opset,
                                        verify_ort=not args.no_verify_ort)
        ops = sorted({n.op_type for n in _iter_graph_nodes(onnx_model.graph)})
        print(f"Exported FLARE-Det {args.output} (opset {args.opset}). Outputs: "
              f"{[o.name for o in onnx_model.graph.output]}. Ops: {ops}")
        return

    model = FLAREBackbone(FLAREBackboneConfig())
    onnx_model = export_backbone_to_onnx(
        model,
        output_path=args.output,
        input_size=(args.height, args.width),
        batch_size=args.batch_size,
        opset_version=args.opset,
        verify_ort=not args.no_verify_ort,
    )
    ops = sorted({n.op_type for n in _iter_graph_nodes(onnx_model.graph)})
    print(f"Exported {args.output} (opset {args.opset}) successfully. Ops: {ops}")


if __name__ == "__main__":
    main()
