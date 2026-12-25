"""TensorRT FP16/INT8 (and ONNXRuntime/PyTorch) latency & per-layer gate profiler."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnx
import torch
import torch.nn as nn

from flare.export.to_onnx import NANO_OPSET, export_backbone_to_onnx, verify_all_deployed
from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig
from flare.models.ops import GatePlacement, HPEnergyContrastGate
from flare.utils import seed_everything

BackendType = Literal["trt", "ort", "torch"]
PrecisionType = Literal["fp32", "fp16", "int8"]


@dataclass(frozen=True)
class LayerTiming:
    """Per-layer or per-op latency entry."""

    name: str
    op_type: str
    is_gate: bool
    mean_ms: float
    share_pct: float


@dataclass(frozen=True)
class ModelBenchResult:
    """Latency and gate-share profiling summary for one folded model."""

    label: str
    backend: BackendType
    precision: str
    input_shape: tuple[int, int, int, int]
    mean_ms: float
    median_ms: float
    p95_ms: float
    fps: float
    gate_ms: float
    gate_share_pct: float
    params: int
    top_layers: list[LayerTiming]


@dataclass(frozen=True)
class ComparisonBenchReport:
    """Side-by-side latency and gate-overhead comparison vs plain RepDW baseline."""

    seed: int
    backend: BackendType
    precision: str
    input_shape: tuple[int, int, int, int]
    flare: ModelBenchResult
    flare_no_gate: ModelBenchResult
    plain_repdw: ModelBenchResult
    flare_vs_repdw_ratio: float
    gate_delta_ms: float
    gate_delta_pct: float


def identify_gate_onnx_nodes(onnx_model: onnx.ModelProto) -> tuple[set[str], set[str]]:
    """Trace HPEnergyContrastGate subgraphs inside an exported ONNX graph.

    Returns (gate_node_names, gate_tensor_names) by walking backward from `.op.gate.` Conv
    nodes up to HP output and forward through Sigmoid -> Resize -> Slice -> (1 + a) * branch.
    """
    nodes = list(onnx_model.graph.node)
    producer_by_tensor: dict[str, onnx.NodeProto] = {}
    consumers_by_tensor: dict[str, list[onnx.NodeProto]] = defaultdict(list)

    for node in nodes:
        for out in node.output:
            if out:
                producer_by_tensor[out] = node
        for inp in node.input:
            if inp:
                consumers_by_tensor[inp].append(node)

    hp_outputs: set[str] = set()
    lp_outputs: set[str] = set()
    gate_mlp0_nodes: list[onnx.NodeProto] = []

    for node in nodes:
        if any(".op.hp_conv." in inp for inp in node.input):
            hp_outputs.update(o for o in node.output if o)
        elif any(".op.lp_conv." in inp for inp in node.input):
            lp_outputs.update(o for o in node.output if o)
        elif any(".op.gate.mlp.0." in inp for inp in node.input):
            gate_mlp0_nodes.append(node)

    gate_nodes: set[str] = set()
    gate_outputs: set[str] = set()

    def _add_node(node: onnx.NodeProto) -> None:
        if node.name:
            gate_nodes.add(node.name)
        gate_outputs.update(o for o in node.output if o)

    for mlp0 in gate_mlp0_nodes:
        _add_node(mlp0)

        # Walk backward from mlp.0 through Concat -> Sub -> AvgPool -> Abs/Mul until hp_outputs.
        b_queue = [inp for inp in mlp0.input if inp in producer_by_tensor]
        visited_back: set[str] = set()
        while b_queue:
            tensor_name = b_queue.pop()
            if tensor_name in visited_back or tensor_name in hp_outputs:
                continue
            visited_back.add(tensor_name)
            prod = producer_by_tensor.get(tensor_name)
            if prod is None:
                continue
            _add_node(prod)
            for inp in prod.input:
                if inp and inp not in hp_outputs and inp in producer_by_tensor:
                    b_queue.append(inp)

        # Walk forward from mlp.0 through Relu -> mlp.2 -> Sigmoid -> Resize -> Slice -> Add -> Mul.
        f_queue = list(mlp0.output)
        visited_fwd: set[str] = set()
        while f_queue:
            tensor_name = f_queue.pop(0)
            if tensor_name in visited_fwd:
                continue
            visited_fwd.add(tensor_name)
            for cons in consumers_by_tensor.get(tensor_name, []):
                if cons.op_type == "Add" and all(
                    inp not in hp_outputs and inp not in lp_outputs for inp in cons.input
                ):
                    # Check if this Add merges modulated hp and modulated lp (stop before merge Add).
                    if all(
                        producer_by_tensor.get(inp) is not None
                        and producer_by_tensor[inp].op_type == "Mul"
                        for inp in cons.input
                        if inp in producer_by_tensor
                    ) and len([inp for inp in cons.input if inp in producer_by_tensor]) >= 2:
                        continue
                _add_node(cons)
                if cons.op_type != "Mul":
                    f_queue.extend(o for o in cons.output if o)

    return gate_nodes, gate_outputs


def _summarize_timings(
    times_ms: list[float],
    layer_totals_ms: list[tuple[str, str, bool, float]],
    *,
    label: str,
    backend: BackendType,
    precision: str,
    input_shape: tuple[int, int, int, int],
    params: int,
    top_k: int = 10,
) -> ModelBenchResult:
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    median_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / max(mean_ms, 1e-9)

    layer_sum = sum(t for _, _, _, t in layer_totals_ms)
    denom = layer_sum if layer_sum > 0 else mean_ms
    gate_raw_ms = sum(t for _, _, is_gate, t in layer_totals_ms if is_gate)
    gate_share_pct = (gate_raw_ms / max(denom, 1e-9)) * 100.0
    # Scale attributed gate_ms proportionally to measured wall-clock mean_ms when layer profiler
    # overhead differs slightly from end-to-end runtime.
    gate_ms = mean_ms * (gate_share_pct / 100.0)

    sorted_layers = sorted(layer_totals_ms, key=lambda item: item[3], reverse=True)[:top_k]
    top_layers = [
        LayerTiming(
            name=name,
            op_type=op_type,
            is_gate=is_gate,
            mean_ms=t_ms,
            share_pct=(t_ms / max(denom, 1e-9)) * 100.0,
        )
        for name, op_type, is_gate, t_ms in sorted_layers
    ]
    return ModelBenchResult(
        label=label,
        backend=backend,
        precision=precision,
        input_shape=input_shape,
        mean_ms=mean_ms,
        median_ms=median_ms,
        p95_ms=p95_ms,
        fps=fps,
        gate_ms=gate_ms,
        gate_share_pct=gate_share_pct,
        params=params,
        top_layers=top_layers,
    )


def benchmark_trt(
    model: nn.Module,
    input_size: tuple[int, int] = (224, 224),
    *,
    label: str = "model",
    precision: PrecisionType = "fp16",
    batch_size: int = 1,
    warmup: int = 20,
    iters: int = 100,
) -> ModelBenchResult:
    """Build a static TensorRT engine from folded ONNX and profile FP16/INT8 layer latencies."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "TensorRT backend requested (--backend trt), but CUDA is not available on this machine."
        )
    try:
        import tensorrt as trt  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "TensorRT backend requested (--backend trt), but the 'tensorrt' Python package is not installed."
        ) from exc
    if precision != "fp32" and not hasattr(trt.BuilderFlag, "FP16"):
        raise RuntimeError(
            f"TensorRT {trt.__version__} removed the FP16/INT8 builder flags this benchmark uses (gone since 11.0). "
            "Install 10.x (RTX 50-series needs >= 10.8): pip install 'tensorrt>=10.8,<11'"
        )

    h, w = input_size
    params = sum(p.numel() for p in model.parameters())
    model_cuda = model.cuda().eval()

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = Path(tmpdir) / "model.onnx"
        onnx_model = export_backbone_to_onnx(
            model_cuda,
            output_path=onnx_path,
            input_size=input_size,
            batch_size=batch_size,
            opset_version=NANO_OPSET,
            strict_whitelist=True,
            verify_ort=False,
            fp16_zero_dc=(precision == "fp16"),
        )
        gate_nodes, gate_outputs = identify_gate_onnx_nodes(onnx_model)

        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        # EXPLICIT_BATCH is the only mode (and the flag may be absent) from TensorRT 10 on.
        explicit_batch = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
        network = builder.create_network(0 if explicit_batch is None else 1 << int(explicit_batch))
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(onnx_path)):
            errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"TensorRT OnnxParser failed:\n{errors}")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        if precision == "fp16":
            if not builder.platform_has_fast_fp16:
                raise RuntimeError("TensorRT FP16 requested, but platform lacks fast FP16 support.")
            config.set_flag(trt.BuilderFlag.FP16)
        elif precision == "int8":
            if not builder.platform_has_fast_int8:
                raise RuntimeError(
                    "TensorRT INT8 requested, but platform lacks fast INT8 support "
                    "(the original Jetson Nano, sm_53, is FP32/FP16 only; INT8 needs Xavier/Orin or newer)."
                )
            config.set_flag(trt.BuilderFlag.INT8)
            config.set_flag(trt.BuilderFlag.FP16)

            class _RandomCalibrator(trt.IInt8EntropyCalibrator2):  # type: ignore[misc]
                def __init__(self, n_batches: int = 8) -> None:
                    super().__init__()
                    self.n_batches = n_batches
                    self.idx = 0
                    self.buf = torch.randn(batch_size, 3, h, w, device="cuda", dtype=torch.float32)

                def get_batch_size(self) -> int:
                    return batch_size

                def get_batch(self, names: list[str]) -> list[int] | None:
                    if self.idx >= self.n_batches:
                        return None
                    self.buf.normal_()
                    self.idx += 1
                    return [int(self.buf.data_ptr())]

                def read_calibration_cache(self) -> None:
                    return None

                def write_calibration_cache(self, cache: bytes) -> None:
                    return None

            config.int8_calibrator = _RandomCalibrator()

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError("TensorRT failed to build serialized engine.")

        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(serialized)
        context = engine.create_execution_context()

        class _TRTProfiler(trt.IProfiler):  # type: ignore[misc]
            def __init__(self) -> None:
                super().__init__()
                self.layer_ms: dict[str, float] = defaultdict(float)

            def report_layer_time(self, layer_name: str, ms: float) -> None:
                self.layer_ms[layer_name] += float(ms)

        profiler = _TRTProfiler()
        context.profiler = profiler

        tensors: dict[str, torch.Tensor] = {}
        for idx in range(engine.num_io_tensors):
            name = engine.get_tensor_name(idx)
            shape = tuple(context.get_tensor_shape(name))
            dtype = torch.float32
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                tensors[name] = torch.randn(*shape, device="cuda", dtype=dtype)
            else:
                tensors[name] = torch.empty(*shape, device="cuda", dtype=dtype)
            context.set_tensor_address(name, int(tensors[name].data_ptr()))

        stream = torch.cuda.current_stream()
        for _ in range(warmup):
            context.execute_async_v3(int(stream.cuda_stream))
        torch.cuda.synchronize()
        profiler.layer_ms.clear()

        times_ms: list[float] = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            context.execute_async_v3(int(stream.cuda_stream))
            end.record(stream)
            torch.cuda.synchronize()
            times_ms.append(float(start.elapsed_time(end)))

        layer_entries = []
        for layer_name, total_ms in profiler.layer_ms.items():
            is_gate = any(tok in layer_name for tok in gate_nodes | gate_outputs) or "gate" in layer_name.lower()
            layer_entries.append((layer_name, "TRTLayer", is_gate, total_ms / max(iters, 1)))

    return _summarize_timings(
        times_ms,
        layer_entries,
        label=label,
        backend="trt",
        precision=precision,
        input_shape=(batch_size, 3, h, w),
        params=params,
    )


def _match_ort_gate_event(
    event_name: str,
    gate_nodes: set[str],
    gate_outputs: set[str],
) -> bool:
    for token in gate_outputs | gate_nodes:
        if token and (
            event_name.startswith(f"{token}_")
            or event_name == token
            or f"_{token}_" in event_name
        ):
            return True
    return False


def benchmark_ort(
    model: nn.Module,
    input_size: tuple[int, int] = (224, 224),
    *,
    label: str = "model",
    batch_size: int = 1,
    warmup: int = 10,
    iters: int = 30,
) -> ModelBenchResult:
    """Benchmark folded static ONNX model on ONNXRuntime with per-node profiler attribution."""
    import onnxruntime as ort

    h, w = input_size
    params = sum(p.numel() for p in model.parameters())

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = Path(tmpdir) / "model.onnx"
        onnx_model = export_backbone_to_onnx(
            model,
            output_path=onnx_path,
            input_size=input_size,
            batch_size=batch_size,
            opset_version=NANO_OPSET,
            strict_whitelist=True,
            verify_ort=False,
        )
        gate_nodes, gate_outputs = identify_gate_onnx_nodes(onnx_model)

        so = ort.SessionOptions()
        so.enable_profiling = True
        so.profile_file_prefix = str(Path(tmpdir) / "ort_prof")
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
        input_name = sess.get_inputs()[0].name
        x_np = np.random.randn(batch_size, 3, h, w).astype(np.float32)

        for _ in range(warmup):
            sess.run(None, {input_name: x_np})

        times_ms: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            sess.run(None, {input_name: x_np})
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        prof_path = Path(sess.end_profiling())
        events = json.loads(prof_path.read_text())

    total_runs = warmup + iters
    per_node_us: dict[tuple[str, str], float] = defaultdict(float)
    for ev in events:
        if ev.get("cat") != "Node":
            continue
        args = ev.get("args", {})
        op_name = str(args.get("op_name", ""))
        if op_name in ("ReorderInput", "ReorderOutput"):
            continue
        name = str(ev.get("name", ""))
        dur = float(ev.get("dur", 0.0))
        per_node_us[(name, op_name)] += dur

    layer_entries = [
        (
            name,
            op_type,
            _match_ort_gate_event(name, gate_nodes, gate_outputs),
            (total_us / max(total_runs, 1)) / 1000.0,
        )
        for (name, op_type), total_us in per_node_us.items()
    ]
    return _summarize_timings(
        times_ms,
        layer_entries,
        label=label,
        backend="ort",
        precision="fp32",
        input_shape=(batch_size, 3, h, w),
        params=params,
    )


def benchmark_torch(
    model: nn.Module,
    input_size: tuple[int, int] = (224, 224),
    *,
    label: str = "model",
    batch_size: int = 1,
    warmup: int = 10,
    iters: int = 30,
) -> ModelBenchResult:
    """Benchmark folded PyTorch model with forward hooks measuring HPEnergyContrastGate share."""
    h, w = input_size
    params = sum(p.numel() for p in model.parameters())
    model.eval()
    if hasattr(model, "switch_to_deploy"):
        model.switch_to_deploy(input_size=input_size)
    verify_all_deployed(model)

    device = next(model.parameters()).device
    x = torch.randn(batch_size, 3, h, w, device=device)

    gate_times_ns: dict[str, int] = defaultdict(int)
    starts_ns: dict[int, int] = {}
    handles: list[Any] = []

    for mod_name, mod in model.named_modules():
        if isinstance(mod, HPEnergyContrastGate):
            def _pre(_m: nn.Module, _inp: tuple[Any, ...], key: int = id(mod)) -> None:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                starts_ns[key] = time.perf_counter_ns()

            def _post(
                _m: nn.Module,
                _inp: tuple[Any, ...],
                _out: Any,
                key: int = id(mod),
                mname: str = mod_name,
            ) -> None:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                gate_times_ns[mname] += time.perf_counter_ns() - starts_ns[key]

            handles.append(mod.register_forward_pre_hook(_pre))
            handles.append(mod.register_forward_hook(_post))

    try:
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(x)
            gate_times_ns.clear()

            times_ms: list[float] = []
            for _ in range(iters):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                _ = model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times_ms.append((time.perf_counter_ns() - t0) / 1e6)
    finally:
        for handle in handles:
            handle.remove()

    layer_entries = [
        (name, "HPEnergyContrastGate", True, (ns / max(iters, 1)) / 1e6)
        for name, ns in gate_times_ns.items()
    ]
    total_mean_ms = float(np.mean(times_ms))
    gate_sum_ms = sum(t for _, _, _, t in layer_entries)
    non_gate_ms = max(0.0, total_mean_ms - gate_sum_ms)
    layer_entries.append(("backbone_non_gate", "Conv+Act", False, non_gate_ms))

    return _summarize_timings(
        times_ms,
        layer_entries,
        label=label,
        backend="torch",
        precision="fp32",
        input_shape=(batch_size, 3, h, w),
        params=params,
    )


def run_comparison_benchmark(
    *,
    seed: int = 42,
    backend: BackendType = "trt",
    precision: PrecisionType = "fp16",
    input_size: tuple[int, int] = (224, 224),
    batch_size: int = 1,
    widths: tuple[int, int, int, int] = (32, 64, 128, 256),
    depths: tuple[int, int, int, int] = (2, 2, 4, 2),
    gate_placement: GatePlacement = "all",
    warmup: int = 10,
    iters: int = 30,
) -> ComparisonBenchReport:
    """Benchmark FLAREBackbone vs FLAREBackbone(gate_type='none') vs plain RepDW backbone."""
    seed_everything(seed)

    flare_model = FLAREBackbone(
        FLAREBackboneConfig(
            widths=widths,
            depths=depths,
            gate_type="hp_energy",
            gate_placement=gate_placement,
            input_size=input_size,
        )
    )
    nogate_model = FLAREBackbone(
        FLAREBackboneConfig(widths=widths, depths=depths, gate_type="none", input_size=input_size)
    )
    repdw_model = FLAREBackbone(
        FLAREBackboneConfig(
            widths=widths,
            depths=depths,
            op_mode="repdw",
            use_zero_dc=False,
            use_softmax_lp=False,
            gate_type="none",
            input_size=input_size,
        )
    )

    if backend == "trt":
        fn = lambda m, lbl: benchmark_trt(
            m, input_size, label=lbl, precision=precision, batch_size=batch_size, warmup=warmup, iters=iters
        )
        prec_label = precision
    elif backend == "ort":
        fn = lambda m, lbl: benchmark_ort(
            m, input_size, label=lbl, batch_size=batch_size, warmup=warmup, iters=iters
        )
        prec_label = "fp32"
    elif backend == "torch":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fn = lambda m, lbl: benchmark_torch(
            m.to(device), input_size, label=lbl, batch_size=batch_size, warmup=warmup, iters=iters
        )
        prec_label = "fp32"
    else:
        raise ValueError(f"Unsupported backend {backend!r}; expected 'trt', 'ort', or 'torch'.")

    flare_res = fn(flare_model, "FLAREBackbone")
    nogate_res = fn(nogate_model, "FLARE-NoGate")
    repdw_res = fn(repdw_model, "Plain-RepDW")

    ratio = flare_res.mean_ms / max(repdw_res.mean_ms, 1e-9)
    delta_ms = flare_res.mean_ms - nogate_res.mean_ms
    delta_pct = (delta_ms / max(flare_res.mean_ms, 1e-9)) * 100.0

    return ComparisonBenchReport(
        seed=seed,
        backend=backend,
        precision=prec_label,
        input_shape=(batch_size, 3, input_size[0], input_size[1]),
        flare=flare_res,
        flare_no_gate=nogate_res,
        plain_repdw=repdw_res,
        flare_vs_repdw_ratio=ratio,
        gate_delta_ms=delta_ms,
        gate_delta_pct=delta_pct,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FLAREBackbone vs plain RepDW & log gate share.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", type=str, default="trt", choices=["trt", "ort", "torch"])
    parser.add_argument("--precision", type=str, default="fp16", choices=["fp32", "fp16", "int8"])
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gate-placement", type=str, default="all", choices=["all", "stage_end", "p2_p3"])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    report = run_comparison_benchmark(
        seed=args.seed,
        backend=args.backend,  # type: ignore[arg-type]
        precision=args.precision,  # type: ignore[arg-type]
        input_size=(args.size, args.size),
        batch_size=args.batch_size,
        gate_placement=args.gate_placement,  # type: ignore[arg-type]
        warmup=args.warmup,
        iters=args.iters,
    )

    print(f"=== Benchmark ({report.backend.upper()} / {report.precision.upper()}, shape={report.input_shape}) ===")
    for res in (report.flare, report.flare_no_gate, report.plain_repdw):
        print(
            f"{res.label:<15} | mean={res.mean_ms:7.3f} ms | p95={res.p95_ms:7.3f} ms | "
            f"FPS={res.fps:7.1f} | gate_layer={res.gate_ms:6.3f} ms ({res.gate_share_pct:5.2f}%) | "
            f"params={res.params:,}"
        )
    print(
        f"FLARE / RepDW ratio: {report.flare_vs_repdw_ratio:.3f}x | "
        f"Differential gate delta: {report.gate_delta_ms:+.3f} ms ({report.gate_delta_pct:+.2f}%)"
    )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
