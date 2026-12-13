"""Zero-DC invariant tests for RepZeroDCConv and complementary LP sum-to-one tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from flare.analysis.int8_dc_check import (
    apply_zero_sum_rounding_fix,
    dequantize_per_channel,
    quantize_symmetric_per_channel,
    run_int8_dc_check,
)
from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig
from flare.models.ops import BiasFreeBatchNorm2d, RepSoftmaxLPConv, RepZeroDCConv


@pytest.mark.parametrize("k", [3, 5])
def test_rep_zero_dc_kernel_and_constant_response(k: int) -> None:
    torch.manual_seed(123)
    channels = 64
    hp = RepZeroDCConv(channels=channels, k=k, zero_dc=True)

    # Simulate training passes with biased inputs to verify BiasFreeBatchNorm2d leaks no DC bias.
    hp.train()
    with torch.no_grad():
        for step in range(4):
            _ = hp(torch.randn(2, channels, 32, 32) + float(step + 2))
        for m in hp.modules():
            if isinstance(m, BiasFreeBatchNorm2d):
                m.weight.data.uniform_(0.4, 1.8)
                assert m.bias is None
                assert torch.all(m.running_mean == 0)

    hp.eval()

    # Check branch kernels and effective fused kernel before switch_to_deploy().
    with torch.no_grad():
        w_main = hp._project_kernel(hp.dw_main.weight)
        assert float(w_main.sum(dim=(-2, -1)).abs().max().item()) < 1e-6
        if hp.dw_sub is not None:
            w_sub = hp._project_kernel(hp.dw_sub.weight)
            assert float(w_sub.sum(dim=(-2, -1)).abs().max().item()) < 1e-6
        k_pre = hp.effective_kernel()
        assert float(k_pre.sum(dim=(-2, -1)).abs().max().item()) < 1e-6

        ones = torch.ones(2, channels, 32, 32)
        y_pre = hp(ones)
        pad = k // 2
        interior_pre = y_pre[:, :, pad:-pad, pad:-pad]
        assert float(interior_pre.abs().max().item()) < 1e-5

        # Switch to deploy and re-verify kernel sum, bias absence, and constant input output.
        hp.switch_to_deploy()
        assert hp.reparam_conv.bias is None
        k_post = hp.reparam_conv.weight
        max_sum = float(k_post.sum(dim=(-2, -1)).abs().max().item())
        assert max_sum < 1e-6, f"Post-deploy HP kernel sum exceeded 1e-6: {max_sum:.3e}"

        y_post = hp(ones)
        interior_post = y_post[:, :, pad:-pad, pad:-pad]
        assert float(interior_post.abs().max().item()) < 1e-5

        y_scaled = hp(torch.full((2, channels, 32, 32), 7.5))
        assert float(y_scaled[:, :, pad:-pad, pad:-pad].abs().max().item()) < 1e-5


def test_rep_softmax_lp_sum_to_one_and_non_negative() -> None:
    torch.manual_seed(124)
    channels = 64
    k = 7
    lp = RepSoftmaxLPConv(channels=channels, k=k, softmax_lp=True)
    with torch.no_grad():
        for p in lp.parameters():
            p.uniform_(-1.5, 1.5)

    lp.eval()
    with torch.no_grad():
        k_pre = lp.effective_kernel()
        assert bool((k_pre >= 0).all())
        assert float((k_pre.sum(dim=(-2, -1)) - 1.0).abs().max().item()) < 1e-6

        ones = torch.ones(2, channels, 32, 32)
        pad = k // 2
        y_pre = lp(ones)[:, :, pad:-pad, pad:-pad]
        assert float((y_pre - 1.0).abs().max().item()) < 1e-5

        lp.switch_to_deploy()
        assert lp.reparam_conv.bias is None
        k_post = lp.reparam_conv.weight
        assert bool((k_post >= -1e-7).all())
        assert float((k_post.sum(dim=(-2, -1)) - 1.0).abs().max().item()) < 1e-6

        y_post = lp(ones)[:, :, pad:-pad, pad:-pad]
        assert float((y_post - 1.0).abs().max().item()) < 1e-5


def test_backbone_zero_dc_across_all_stages() -> None:
    torch.manual_seed(125)
    backbone = FLAREBackbone(FLAREBackboneConfig(widths=(16, 32, 64, 128), depths=(1, 1, 2, 1)))
    backbone.train()
    with torch.no_grad():
        _ = backbone(torch.randn(2, 3, 128, 128) + 2.0)

    backbone.eval()
    backbone.switch_to_deploy(input_size=(128, 128))

    hp_modules = [m for m in backbone.modules() if isinstance(m, RepZeroDCConv)]
    assert len(hp_modules) > 0
    for m in hp_modules:
        assert m.deploy is True
        assert m.reparam_conv.bias is None
        max_sum = float(m.reparam_conv.weight.sum(dim=(-2, -1)).abs().max().item())
        assert max_sum < 1e-6


@pytest.mark.parametrize("k", [3, 5])
def test_int8_zero_sum_rounding_fix_exact(k: int) -> None:
    torch.manual_seed(202)
    channels = 32
    hp = RepZeroDCConv(channels=channels, k=k, zero_dc=True)
    hp.eval()
    hp.switch_to_deploy()

    q_raw, scales = quantize_symmetric_per_channel(hp.reparam_conv.weight, qmax=127)
    q_fixed = apply_zero_sum_rounding_fix(q_raw, qmin=-127, qmax=127)

    assert int(q_fixed.sum(dim=(-2, -1)).abs().max().item()) == 0
    assert bool(((q_fixed >= -127) & (q_fixed <= 127)).all())

    dq_fixed = dequantize_per_channel(q_fixed, scales)
    assert float(dq_fixed.sum(dim=(-2, -1)).abs().max().item()) < 1e-6

    pad = k // 2
    ones = torch.ones(2, channels, 32, 32)
    y = torch.nn.functional.conv2d(ones, dq_fixed, bias=None, padding=pad, groups=channels)
    assert float(y[:, :, pad:-pad, pad:-pad].abs().max().item()) < 1e-5


def test_int8_zero_sum_fix_handles_center_saturation() -> None:
    # Construct an adversarial quantized zero-DC kernel where center tap is already +127
    # and integer rounding leaves negative residual (-2), testing overflow redistribution.
    q_adv = torch.zeros(2, 1, 5, 5, dtype=torch.int32)
    q_adv[0, 0, 2, 2] = 127
    q_adv[0, 0, 0, 0] = -127
    q_adv[0, 0, 0, 1] = -2  # residual = -2; center - (-2) = +129 -> overflows 127
    q_adv[1, 0, 2, 2] = -127
    q_adv[1, 0, 0, 0] = 127
    q_adv[1, 0, 0, 1] = 3  # residual = +3; center - 3 = -130 -> underflows -127

    q_fixed = apply_zero_sum_rounding_fix(q_adv, qmin=-127, qmax=127)
    assert int(q_fixed.sum(dim=(-2, -1)).abs().max().item()) == 0
    assert bool(((q_fixed >= -127) & (q_fixed <= 127)).all())


def test_int8_dc_check_end_to_end() -> None:
    report = run_int8_dc_check(seed=42, input_size=(64, 64), train_steps=15, dc_shift=10.0)
    assert report.zero_sum_kernel_dc.nonzero_sum_channels == 0
    assert report.zero_sum_kernel_dc.max_abs_int_sum == 0
    assert report.zero_sum_const_leakage_max < 1e-5
    assert report.zero_sum_hp_shift_error_max < 1e-4
    assert report.zero_sum_hp_shift_error_max < report.no_fix_hp_shift_error_max


def test_fold_survives_large_trained_kernels():
    """Real training grows HP kernels and BN scales; float32 rounding then left |sum(K)| ~1e-5,
    which tripped the absolute 1e-6 check (seen on the RTX 5090 Phase 0 run). The fold must
    keep the deployed kernel zero-DC relative to its own scale and still match train mode."""
    import torch

    from flare.models.ops import RepZeroDCConv, zero_dc_violation

    torch.manual_seed(0)
    for _ in range(50):
        m = RepZeroDCConv(64, 5)
        with torch.no_grad():
            m.dw_main.weight.mul_(float(torch.rand(1)) * 200)
            m.dw_sub.weight.mul_(float(torch.rand(1)) * 200)
            m.bn_main.running_var.uniform_(1e-4, 1.0)
            m.bn_main.weight.uniform_(0.5, 3.0)
        m.eval()
        x = torch.randn(2, 64, 16, 16)
        with torch.no_grad():
            y_train = m(x)
            m.switch_to_deploy()
            y_deploy = m(x)
        w = m.reparam_conv.weight
        assert zero_dc_violation(w) < 1e-6
        rel = (y_train - y_deploy).abs().max() / y_train.abs().max().clamp_min(1.0)
        assert rel < 1e-5
        # constant input -> (relatively) zero interior response
        c = torch.full((1, 64, 12, 12), 3.0)
        with torch.no_grad():
            r = m(c)[:, :, 2:-2, 2:-2].abs().amax(dim=(0, 2, 3))
        assert bool((r <= 3.0 * w.abs().sum(dim=(-3, -2, -1)) * 1e-5 + 1e-6).all())


def test_fp16_zero_dc_cast_is_exact_on_trained_kernels():
    """Jetson Nano runs FP16 only (issue #12). A plain fp16 cast re-introduces a DC gain on
    trained kernels; zero_dc_cast must give fp16 values whose sum is exactly zero while
    moving no tap by more than about one fp16 rounding step."""
    import torch

    from flare.models.ops import RepZeroDCConv, zero_dc_cast, zero_dc_violation

    torch.manual_seed(1)
    worst_naive = 0.0
    for _ in range(30):
        m = RepZeroDCConv(64, 5)
        with torch.no_grad():
            m.dw_main.weight.mul_(float(torch.rand(1)) * 200)
            m.dw_sub.weight.mul_(float(torch.rand(1)) * 200)
            m.bn_main.running_var.uniform_(1e-4, 1.0)
        m.eval()
        m.switch_to_deploy()
        w = m.reparam_conv.weight.detach()
        q = zero_dc_cast(w, torch.float16)
        assert q.dtype == torch.float16
        assert bool((q.to(torch.float64).sum(dim=(-2, -1)) == 0).all())
        assert zero_dc_violation(q) == 0.0
        assert float((q.float() - w).abs().max() / w.abs().max()) < 2e-3
        worst_naive = max(worst_naive, zero_dc_violation(w.half()))
    assert worst_naive > 1e-5  # the problem the cast fixes is real


def test_export_snaps_hp_kernels_to_exact_fp16():
    import torch

    from flare.export.to_onnx import export_backbone_to_onnx
    from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig
    from flare.models.ops import RepZeroDCConv

    torch.manual_seed(3)
    bb = FLAREBackbone(FLAREBackboneConfig(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1)))
    export_backbone_to_onnx(bb, input_size=(64, 64), verify_ort=True, fp16_zero_dc=True)
    hp = [m.reparam_conv.weight for m in bb.modules() if isinstance(m, RepZeroDCConv)]
    assert hp
    for w in hp:
        assert torch.equal(w, w.half().float())  # every tap is an exact fp16 value
        assert bool((w.half().to(torch.float64).sum(dim=(-2, -1)) == 0).all())
