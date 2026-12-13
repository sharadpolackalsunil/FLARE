"""PTQ INT8 DC-leakage measurement and zero-sum integer rounding correction.

Implements the zero-sum integer rounding fix for folded zero-DC high-pass kernels:
    K_hat_center <- K_hat_center - sum_{u,v} K_hat[u, v]

NOTE: TensorRT INT8 is not available on the original Jetson Nano (Maxwell, sm_53: FP32/FP16
only). For the Nano, the deployed check is the FP16 zero-sum cast in
``flare.models.ops.zero_dc_cast`` / ``snap_zero_dc_kernels`` (used by the ONNX export). This
module remains for INT8 targets such as Jetson Orin.

It also evaluates both DC leakage on constant/DC-shifted inputs and PTQ classification accuracy
with and without the rounding correction.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig
from flare.models.ops import RepZeroDCConv
from flare.utils import seed_everything


@dataclass(frozen=True)
class KernelDCReport:
    """DC-leakage statistics for quantized HP kernels."""

    num_kernels: int
    num_channels: int
    max_abs_int_sum: int
    mean_abs_int_sum: float
    nonzero_sum_channels: int
    max_abs_dequant_sum: float
    mean_abs_dequant_sum: float


@dataclass(frozen=True)
class PTQComparisonReport:
    """Comparison of FP32 vs INT8 PTQ (without vs with zero-sum fix)."""

    seed: int
    dc_shift: float
    fp32_acc: float
    int8_no_fix_acc: float
    int8_zero_sum_acc: float
    no_fix_const_leakage_max: float
    zero_sum_const_leakage_max: float
    no_fix_hp_shift_error_max: float
    zero_sum_hp_shift_error_max: float
    no_fix_feature_mse: float
    zero_sum_feature_mse: float
    no_fix_kernel_dc: KernelDCReport
    zero_sum_kernel_dc: KernelDCReport


def quantize_symmetric_per_channel(
    weight: Tensor,
    *,
    qmax: int = 127,
) -> tuple[Tensor, Tensor]:
    """Quantize a Conv2d weight tensor symmetrically per output channel to int32 storage.

    Returns (q_weight_int32, scales) where dequantized = q_weight.float() * scales.
    """
    if weight.dim() != 4:
        raise ValueError(f"Expected 4D Conv2d weight, got shape {tuple(weight.shape)}.")
    if qmax < 1 or qmax > 127:
        raise ValueError(f"qmax must be in [1, 127], got {qmax}.")

    w = weight.detach().to(torch.float64)
    max_abs = w.abs().amax(dim=(1, 2, 3), keepdim=True)
    scales = torch.where(max_abs > 0, max_abs / float(qmax), torch.ones_like(max_abs))
    q_weight = torch.round(w / scales).clamp(-qmax, qmax).to(torch.int32)
    return q_weight, scales.to(weight.dtype)


def apply_zero_sum_rounding_fix(
    q_weight: Tensor,
    *,
    qmin: int = -127,
    qmax: int = 127,
) -> Tensor:
    """Apply K_hat_center <- K_hat_center - sum_{u,v} K_hat[u,v] per channel.

    If adjusting the center tap would exceed [qmin, qmax], clamps the center tap and
    absorbs any remaining integer residual across non-center taps within [qmin, qmax]
    so every channel maintains exact integer zero-sum without INT8 overflow.
    """
    if q_weight.dim() != 4 or q_weight.shape[1] != 1:
        raise ValueError(f"Expected depthwise weight (C, 1, kH, kW), got shape {tuple(q_weight.shape)}.")
    kh, kw = int(q_weight.shape[-2]), int(q_weight.shape[-1])
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError(f"Kernel dimensions must be odd to have a unique center tap, got {(kh, kw)}.")

    fixed = q_weight.clone().to(torch.int32)
    cy, cx = kh // 2, kw // 2
    residual = fixed.sum(dim=(-2, -1))  # shape (C, 1)
    fixed[:, 0, cy, cx] = fixed[:, 0, cy, cx] - residual[:, 0]

    # Guard against rare INT8 saturation if center tap overflows [qmin, qmax].
    overflow_mask = (fixed[:, 0, cy, cx] < qmin) | (fixed[:, 0, cy, cx] > qmax)
    if bool(overflow_mask.any()):
        center_idx = cy * kw + cx
        for c in torch.nonzero(overflow_mask, as_tuple=False).flatten().tolist():
            flat = fixed[c, 0].reshape(-1).clone()
            clamped = int(max(qmin, min(qmax, int(flat[center_idx].item()))))
            flat[center_idx] = clamped
            rem = int(flat.sum().item())
            if rem != 0:
                # Adjust non-center taps with most headroom in the direction opposite rem.
                order = torch.argsort(
                    flat if rem > 0 else -flat,
                    descending=True,
                ).tolist()
                for idx in order:
                    if idx == center_idx:
                        continue
                    val = int(flat[idx].item())
                    if rem > 0 and val > qmin:
                        step = min(rem, val - qmin)
                        flat[idx] = val - step
                        rem -= step
                    elif rem < 0 and val < qmax:
                        step = min(-rem, qmax - val)
                        flat[idx] = val + step
                        rem += step
                    if rem == 0:
                        break
            if rem != 0:
                raise AssertionError(
                    f"Unable to satisfy INT8 zero-sum constraint within [{qmin}, {qmax}] for channel {c}."
                )
            fixed[c, 0] = flat.view(kh, kw)

    final_sum = fixed.sum(dim=(-2, -1))
    if bool((final_sum != 0).any()):
        raise AssertionError("Zero-sum integer rounding correction failed to produce exact zero sum.")
    if bool(((fixed < qmin) | (fixed > qmax)).any()):
        raise AssertionError("Zero-sum integer rounding correction produced out-of-range INT8 values.")
    return fixed


def dequantize_per_channel(q_weight: Tensor, scales: Tensor) -> Tensor:
    """Dequantize integer kernel weights back to floating point using per-channel scales."""
    return q_weight.to(scales.dtype) * scales


def measure_kernel_dc_leakage(
    hp_convs: list[nn.Conv2d],
    *,
    apply_fix: bool,
    qmax: int = 127,
) -> tuple[KernelDCReport, list[Tensor]]:
    """Quantize HP depthwise kernels and measure integer and dequantized DC sums."""
    int_sums: list[Tensor] = []
    dequant_sums: list[Tensor] = []
    dequant_kernels: list[Tensor] = []

    for conv in hp_convs:
        q_w, scales = quantize_symmetric_per_channel(conv.weight, qmax=qmax)
        if apply_fix:
            q_w = apply_zero_sum_rounding_fix(q_w, qmin=-qmax, qmax=qmax)
        dq_w = dequantize_per_channel(q_w, scales)
        int_sums.append(q_w.sum(dim=(-2, -1)).reshape(-1).abs())
        dequant_sums.append(dq_w.sum(dim=(-2, -1)).reshape(-1).abs())
        dequant_kernels.append(dq_w)

    all_int = torch.cat(int_sums)
    all_dq = torch.cat(dequant_sums)
    report = KernelDCReport(
        num_kernels=len(hp_convs),
        num_channels=int(all_int.numel()),
        max_abs_int_sum=int(all_int.max().item()),
        mean_abs_int_sum=float(all_int.to(torch.float64).mean().item()),
        nonzero_sum_channels=int((all_int != 0).sum().item()),
        max_abs_dequant_sum=float(all_dq.max().item()),
        mean_abs_dequant_sum=float(all_dq.to(torch.float64).mean().item()),
    )
    return report, dequant_kernels


class _FakeQuantAct(nn.Module):
    """Static symmetric/asymmetric 8-bit activation fake-quantizer for PTQ simulation."""

    def __init__(self, num_bits: int = 8) -> None:
        super().__init__()
        self.qmin = -(1 << (num_bits - 1))
        self.qmax = (1 << (num_bits - 1)) - 1
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("max_obs", torch.tensor(0.0))
        self.calibrating = True

    def observe(self, x: Tensor) -> None:
        cur_max = float(x.detach().abs().max().item())
        if cur_max > float(self.max_obs.item()):
            self.max_obs.fill_(cur_max)

    def freeze(self) -> None:
        max_val = max(float(self.max_obs.item()), 1e-6)
        self.scale.fill_(max_val / float(self.qmax))
        self.calibrating = False

    def forward(self, x: Tensor) -> Tensor:
        if self.calibrating:
            self.observe(x)
            return x
        s = self.scale.to(x.dtype)
        return torch.round(x / s).clamp(self.qmin, self.qmax) * s


class _QuantConv2dWrapper(nn.Module):
    """Simulated INT8 Conv2d wrapper with quantized weights and calibrated output quantization."""

    def __init__(self, conv: nn.Conv2d, *, zero_sum_fix: bool, is_hp_depthwise: bool) -> None:
        super().__init__()
        q_w, scales = quantize_symmetric_per_channel(conv.weight, qmax=127)
        if is_hp_depthwise and zero_sum_fix:
            q_w = apply_zero_sum_rounding_fix(q_w, qmin=-127, qmax=127)
        dq_w = dequantize_per_channel(q_w, scales)

        self.conv = nn.Conv2d(
            conv.in_channels,
            conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=conv.bias is not None,
            padding_mode=conv.padding_mode,
            device=conv.weight.device,
            dtype=conv.weight.dtype,
        )
        self.conv.weight.data.copy_(dq_w)
        if conv.bias is not None and self.conv.bias is not None:
            self.conv.bias.data.copy_(conv.bias.data)
        self.act_quant = _FakeQuantAct(num_bits=8)

    def forward(self, x: Tensor) -> Tensor:
        return self.act_quant(self.conv(x))


def build_ptq_model(
    fp32_model: nn.Module,
    calib_inputs: Tensor,
    *,
    zero_sum_fix: bool,
) -> nn.Module:
    """Clone a folded model, apply INT8 weight PTQ (with/without zero-sum fix), and calibrate activations."""
    ptq_model = copy.deepcopy(fp32_model).eval()
    hp_conv_ids = {
        id(m.reparam_conv)
        for m in ptq_model.modules()
        if isinstance(m, RepZeroDCConv) and m.deploy and m.zero_dc
    }

    def _replace_convs(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Conv2d):
                is_hp = id(child) in hp_conv_ids
                setattr(
                    parent,
                    name,
                    _QuantConv2dWrapper(child, zero_sum_fix=zero_sum_fix, is_hp_depthwise=is_hp),
                )
            else:
                _replace_convs(child)

    _replace_convs(ptq_model)

    with torch.no_grad():
        for i in range(calib_inputs.shape[0]):
            _ = ptq_model(calib_inputs[i : i + 1])

    for mod in ptq_model.modules():
        if isinstance(mod, _FakeQuantAct):
            mod.freeze()
    return ptq_model


def _make_forensic_probe_dataset(
    *,
    num_train: int,
    num_eval: int,
    input_size: tuple[int, int],
    seed: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Create a deterministic high-frequency forensic dataset with subtle checkerboard/edge cues.

    Positive samples carry subtle high-frequency checkerboard/ringing artifacts (simulating
    upsampling/diffusion traces); negative samples carry smooth natural-like low-frequency fields.
    """
    gen = torch.Generator().manual_seed(seed)
    h, w = input_size
    total = num_train + num_eval

    # Smooth low-frequency base textures with random DC brightness offsets.
    low = F.interpolate(
        torch.randn(total, 3, h // 8, w // 8, generator=gen),
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )
    dc_offsets = torch.empty(total, 3, 1, 1).uniform_(-1.0, 1.0, generator=gen)
    base = low + dc_offsets

    # High-frequency checkerboard/artifact pattern (zero-mean high-frequency signature).
    yy = torch.arange(h, dtype=torch.float32).view(1, 1, h, 1)
    xx = torch.arange(w, dtype=torch.float32).view(1, 1, 1, w)
    checker = (((yy + xx) % 2) * 2.0 - 1.0) * 0.25
    noise = torch.randn(total, 3, h, w, generator=gen) * 0.03

    labels = torch.zeros(total, dtype=torch.long)
    labels[total // 2 :] = 1
    perm = torch.randperm(total, generator=gen)
    base = base[perm]
    noise = noise[perm]
    labels = labels[perm]

    x = base + noise
    mask = (labels == 1).view(-1, 1, 1, 1)
    x = torch.where(mask, x + checker, x)
    return x[:num_train], labels[:num_train], x[num_train:], labels[num_train:]


class _BackboneClassifier(nn.Module):
    """Lightweight P2+P5 pooled classifier head on top of FLAREBackbone."""

    def __init__(self, backbone: FLAREBackbone, num_classes: int = 2) -> None:
        super().__init__()
        self.backbone = backbone
        c_total = backbone.out_channels[0] + backbone.out_channels[-1]
        self.head = nn.Linear(c_total, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        p2, _, _, p5 = self.backbone(x)
        f2 = p2.abs().mean(dim=(-2, -1))
        f5 = p5.mean(dim=(-2, -1))
        return self.head(torch.cat([f2, f5], dim=1))


def _measure_hp_const_leakage(model: nn.Module, *, size: int = 32) -> float:
    """Measure max interior constant-input response specifically across RepZeroDCConv modules."""
    max_leak = 0.0
    for mod in model.modules():
        if not isinstance(mod, RepZeroDCConv):
            continue
        conv = mod.reparam_conv.conv if isinstance(mod.reparam_conv, _QuantConv2dWrapper) else mod.reparam_conv
        k = int(conv.kernel_size[0])
        pad = k // 2
        x = torch.ones(1, conv.in_channels, size, size, device=conv.weight.device, dtype=conv.weight.dtype)
        with torch.no_grad():
            y = conv(x)
        interior = y[:, :, pad:-pad, pad:-pad]
        max_leak = max(max_leak, float(interior.abs().max().item()))
    return max_leak


def _measure_hp_shift_error(model: nn.Module, *, dc_shift: float, size: int = 32) -> float:
    """Measure max interior |HP(z + dc_shift) - HP(z)| across quantized RepZeroDCConv modules."""
    max_err = 0.0
    for mod in model.modules():
        if not isinstance(mod, RepZeroDCConv):
            continue
        conv = mod.reparam_conv.conv if isinstance(mod.reparam_conv, _QuantConv2dWrapper) else mod.reparam_conv
        k = int(conv.kernel_size[0])
        pad = k // 2
        z = torch.randn(1, conv.in_channels, size, size, device=conv.weight.device, dtype=conv.weight.dtype)
        with torch.no_grad():
            y0 = conv(z)[:, :, pad:-pad, pad:-pad]
            y1 = conv(z + dc_shift)[:, :, pad:-pad, pad:-pad]
        max_err = max(max_err, float((y1 - y0).abs().max().item()))
    return max_err


def run_int8_dc_check(
    *,
    seed: int = 42,
    input_size: tuple[int, int] = (64, 64),
    widths: tuple[int, int, int, int] = (16, 32, 64, 128),
    depths: tuple[int, int, int, int] = (1, 1, 1, 1),
    train_steps: int = 40,
    dc_shift: float = 10.0,
) -> PTQComparisonReport:
    """Train a compact FLAREBackbone probe, fold it, and compare INT8 PTQ with/without zero-sum fix."""
    seed_everything(seed)

    cfg = FLAREBackboneConfig(
        widths=widths,
        depths=depths,
        input_size=input_size,
    )
    backbone = FLAREBackbone(cfg)
    clf = _BackboneClassifier(backbone)

    x_train, y_train, x_eval, y_eval = _make_forensic_probe_dataset(
        num_train=64,
        num_eval=32,
        input_size=input_size,
        seed=seed,
    )

    opt = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-4)
    clf.train()
    batch_size = 16
    for step in range(train_steps):
        idx = (step * batch_size) % x_train.shape[0]
        xb = x_train[idx : idx + batch_size]
        yb = y_train[idx : idx + batch_size]
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(clf(xb), yb)
        loss.backward()
        opt.step()

    clf.eval()
    clf.backbone.switch_to_deploy(input_size=input_size)

    hp_convs = [
        m.reparam_conv
        for m in clf.backbone.modules()
        if isinstance(m, RepZeroDCConv) and m.deploy and m.zero_dc
    ]
    no_fix_kernel_dc, _ = measure_kernel_dc_leakage(hp_convs, apply_fix=False)
    zero_sum_kernel_dc, _ = measure_kernel_dc_leakage(hp_convs, apply_fix=True)

    calib = x_train[:16]
    ptq_no_fix = build_ptq_model(clf, calib, zero_sum_fix=False)
    ptq_zero_sum = build_ptq_model(clf, calib, zero_sum_fix=True)

    no_fix_const_leak = _measure_hp_const_leakage(ptq_no_fix)
    zero_sum_const_leak = _measure_hp_const_leakage(ptq_zero_sum)
    no_fix_shift_err = _measure_hp_shift_error(ptq_no_fix, dc_shift=dc_shift)
    zero_sum_shift_err = _measure_hp_shift_error(ptq_zero_sum, dc_shift=dc_shift)

    def _eval_acc(model: nn.Module, inputs: Tensor, targets: Tensor) -> float:
        with torch.no_grad():
            preds = model(inputs).argmax(dim=1)
            return float((preds == targets).float().mean().item())

    fp32_acc = _eval_acc(clf, x_eval, y_eval)
    int8_no_fix_acc = _eval_acc(ptq_no_fix, x_eval, y_eval)
    int8_zero_sum_acc = _eval_acc(ptq_zero_sum, x_eval, y_eval)

    with torch.no_grad():
        fp_feats = clf.backbone(x_eval)
        nf_feats = ptq_no_fix.backbone(x_eval)  # type: ignore[attr-defined]
        zs_feats = ptq_zero_sum.backbone(x_eval)  # type: ignore[attr-defined]
        no_fix_mse = float(
            sum(F.mse_loss(a, b).item() for a, b in zip(nf_feats, fp_feats)) / len(fp_feats)
        )
        zero_sum_mse = float(
            sum(F.mse_loss(a, b).item() for a, b in zip(zs_feats, fp_feats)) / len(fp_feats)
        )

    return PTQComparisonReport(
        seed=seed,
        dc_shift=dc_shift,
        fp32_acc=fp32_acc,
        int8_no_fix_acc=int8_no_fix_acc,
        int8_zero_sum_acc=int8_zero_sum_acc,
        no_fix_const_leakage_max=no_fix_const_leak,
        zero_sum_const_leakage_max=zero_sum_const_leak,
        no_fix_hp_shift_error_max=no_fix_shift_err,
        zero_sum_hp_shift_error_max=zero_sum_shift_err,
        no_fix_feature_mse=no_fix_mse,
        zero_sum_feature_mse=zero_sum_mse,
        no_fix_kernel_dc=no_fix_kernel_dc,
        zero_sum_kernel_dc=zero_sum_kernel_dc,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="INT8 PTQ DC-leakage and zero-sum rounding check.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--train-steps", type=int, default=40)
    parser.add_argument("--dc-shift", type=float, default=10.0)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    report = run_int8_dc_check(
        seed=args.seed,
        input_size=(args.size, args.size),
        train_steps=args.train_steps,
        dc_shift=args.dc_shift,
    )

    print("=== INT8 PTQ DC-Leakage & Zero-Sum Rounding Check ===")
    print(
        f"No-Fix HP Kernels : nonzero_ch={report.no_fix_kernel_dc.nonzero_sum_channels}/"
        f"{report.no_fix_kernel_dc.num_channels}, max|int_sum|={report.no_fix_kernel_dc.max_abs_int_sum}, "
        f"max|dq_sum|={report.no_fix_kernel_dc.max_abs_dequant_sum:.3e}, "
        f"const_leak={report.no_fix_const_leakage_max:.3e}, "
        f"shift_err(+{report.dc_shift:g})={report.no_fix_hp_shift_error_max:.3e}"
    )
    print(
        f"Zero-Sum Fix      : nonzero_ch={report.zero_sum_kernel_dc.nonzero_sum_channels}/"
        f"{report.zero_sum_kernel_dc.num_channels}, max|int_sum|={report.zero_sum_kernel_dc.max_abs_int_sum}, "
        f"max|dq_sum|={report.zero_sum_kernel_dc.max_abs_dequant_sum:.3e}, "
        f"const_leak={report.zero_sum_const_leakage_max:.3e}, "
        f"shift_err(+{report.dc_shift:g})={report.zero_sum_hp_shift_error_max:.3e}"
    )
    print(
        f"Eval Accuracy     : FP32={report.fp32_acc:.3f} | "
        f"INT8(no-fix)={report.int8_no_fix_acc:.3f} (feat_MSE={report.no_fix_feature_mse:.4e}) | "
        f"INT8(zero-sum)={report.int8_zero_sum_acc:.3f} (feat_MSE={report.zero_sum_feature_mse:.4e})"
    )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
