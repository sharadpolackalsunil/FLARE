"""Unit tests for Step 3 profiling and spectral analysis scripts."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from flare.analysis.spectral_probe import compute_stage_spectra, radial_power_spectrum_2d
from flare.export.to_onnx import ALLOWED_ONNX_OPS, FORBIDDEN_ONNX_OPS, check_onnx_ops, export_backbone_to_onnx
from flare.export.trt_bench import (
    benchmark_trt,
    identify_gate_onnx_nodes,
    run_comparison_benchmark,
)
from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig


def test_radial_power_spectrum_pure_signals() -> None:
    h, w = 32, 32
    yy = torch.arange(h, dtype=torch.float32).view(h, 1)
    xx = torch.arange(w, dtype=torch.float32).view(1, w)

    # Constant signal concentrates 100% power at DC bin (freq == 0).
    const = torch.ones(1, 3, h, w)
    freqs_c, power_c = radial_power_spectrum_2d(const, normalize=True)
    assert math.isclose(float(power_c.sum()), 1.0, rel_tol=1e-5, abs_tol=1e-5)
    assert freqs_c[0] == 0.0 and freqs_c[-1] == 1.0
    assert power_c[0] > 0.99

    # Checkerboard alternates at Nyquist frequency (freq == 1.0 when r_max == 16? Wait: diagonal is sqrt(2)*16,
    # Wait: Nyquist along x & y simultaneously is radius sqrt(16^2+16^2) > r_max, so test 1D Nyquist along x!).
    nyq_x = ((xx % 2) * 2.0 - 1.0).expand(h, w)
    freqs_n, power_n = radial_power_spectrum_2d(nyq_x, normalize=True)
    assert math.isclose(float(power_n.sum()), 1.0, rel_tol=1e-5, abs_tol=1e-5)
    peak_freq = float(freqs_n[int(np.argmax(power_n))])
    assert peak_freq == 1.0


def test_compute_stage_spectra_p2_to_p5() -> None:
    torch.manual_seed(10)
    cfg = FLAREBackboneConfig(widths=(16, 32, 64, 128), depths=(1, 1, 2, 1))
    backbone = FLAREBackbone(cfg)
    backbone.eval()
    backbone.switch_to_deploy(input_size=(128, 128))

    x = torch.randn(2, 3, 128, 128)
    spectra = compute_stage_spectra(backbone, x)
    assert list(spectra.keys()) == ["P2", "P3", "P4", "P5"]
    expected_shapes = [(2, 16, 32, 32), (2, 32, 16, 16), (2, 64, 8, 8), (2, 128, 4, 4)]
    for name, exp_shape in zip(("P2", "P3", "P4", "P5"), expected_shapes):
        s = spectra[name]
        assert s.shape == exp_shape
        assert len(s.freqs) == len(s.power)
        assert all(p >= 0.0 for p in s.power)
        assert math.isclose(s.low_freq_energy + s.mid_freq_energy + s.high_freq_energy, 1.0, abs_tol=1e-5)


def test_plain_repdw_fold_and_onnx() -> None:
    torch.manual_seed(11)
    cfg = FLAREBackboneConfig(
        widths=(16, 32, 64, 128),
        depths=(1, 1, 1, 1),
        op_mode="repdw",
        use_zero_dc=False,
        use_softmax_lp=False,
        gate_type="none",
    )
    model = FLAREBackbone(cfg)
    x = torch.randn(2, 3, 128, 128)
    model.eval()
    with torch.no_grad():
        y_train = model(x)
        model.switch_to_deploy(input_size=(128, 128))
        y_deploy = model(x)
    for yt, yd in zip(y_train, y_deploy):
        assert float((yt - yd).abs().max().item()) < 1e-5

    onnx_model = export_backbone_to_onnx(
        FLAREBackbone(cfg),
        output_path=None,
        input_size=(128, 128),
        opset_version=17,
        verify_ort=True,
    )
    ops = check_onnx_ops(onnx_model, strict_whitelist=False)
    assert set(ops).isdisjoint(FORBIDDEN_ONNX_OPS)


def test_trt_bench_gate_attribution_ort_torch_and_trt_guard() -> None:
    cfg_gated = FLAREBackboneConfig(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1), gate_type="hp_energy")
    cfg_nogate = FLAREBackboneConfig(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1), gate_type="none")

    onnx_gated = export_backbone_to_onnx(FLAREBackbone(cfg_gated), None, input_size=(128, 128), verify_ort=False)
    onnx_nogate = export_backbone_to_onnx(FLAREBackbone(cfg_nogate), None, input_size=(128, 128), verify_ort=False)

    g_nodes, g_outs = identify_gate_onnx_nodes(onnx_gated)
    assert len(g_nodes) > 0 and len(g_outs) > 0
    ng_nodes, ng_outs = identify_gate_onnx_nodes(onnx_nogate)
    assert len(ng_nodes) == 0 and len(ng_outs) == 0

    ort_report = run_comparison_benchmark(
        seed=42,
        backend="ort",
        input_size=(128, 128),
        widths=(16, 32, 64, 128),
        depths=(1, 1, 1, 1),
        warmup=1,
        iters=2,
    )
    assert ort_report.flare.mean_ms > 0.0
    assert 0.0 < ort_report.flare.gate_share_pct < 100.0
    assert ort_report.flare_no_gate.gate_share_pct == 0.0
    assert ort_report.plain_repdw.gate_share_pct == 0.0

    torch_report = run_comparison_benchmark(
        seed=42,
        backend="torch",
        input_size=(128, 128),
        widths=(16, 32, 64, 128),
        depths=(1, 1, 1, 1),
        warmup=1,
        iters=2,
    )
    assert torch_report.flare.mean_ms > 0.0
    assert 0.0 <= torch_report.flare.gate_share_pct <= 100.0

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA is not available|tensorrt"):
            benchmark_trt(FLAREBackbone(cfg_gated), input_size=(128, 128))
