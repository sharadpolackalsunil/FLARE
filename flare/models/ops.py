"""Core FLAREv2 operators: RepZeroDCConv, RepSoftmaxLPConv, HPEnergyContrastGate, and FLAREv2Op."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

GateType = Literal[
    "none",
    "se",
    "eca",
    "cbam",
    "conam",
    "mean_contrast",
    "hp_energy",
]
EnergyMode = Literal["l1", "l2"]
GatePlacement = Literal["all", "stage_end", "p2_p3"]


def compute_grid_pool_params(
    height: int,
    width: int,
    grid_size: int,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Compute exact static AvgPool2d kernel and stride parameters mapping (H, W) -> (s_h, s_w).

    For each spatial dimension L and effective grid s_eff = min(grid_size, L):
        stride = L // s_eff
        kernel = L - (s_eff - 1) * stride
    This ensures floor((L - kernel) / stride) + 1 == s_eff and full boundary coverage
    even when L is not divisible by grid_size.
    """
    if height < 1 or width < 1:
        raise ValueError(f"Expected positive spatial dimensions, got ({height}, {width}).")
    if grid_size < 1:
        raise ValueError(f"grid_size must be >= 1, got {grid_size}.")

    def _axis_params(length: int) -> tuple[int, int, int]:
        s_eff = min(grid_size, length)
        if s_eff <= 1:
            return length, length, 1
        stride = length // s_eff
        kernel = length - (s_eff - 1) * stride
        return kernel, stride, s_eff

    kh, sh, s_h = _axis_params(height)
    kw, sw, s_w = _axis_params(width)
    return (kh, kw), (sh, sw), (s_h, s_w)


ZERO_DC_REL_TOL = 1e-6


def project_zero_dc(weight: Tensor) -> Tensor:
    """Re-centre depthwise kernels so each channel sums to zero in their own dtype.

    The mean is removed in float64, the kernel is cast back, and the rounding residual of
    that cast is moved into the centre tap, so the stored (e.g. float32) taps sum to zero
    up to the rounding of a single tap, however large the trained weights are.
    """
    w64 = weight.detach().to(torch.float64)
    w64 = w64 - w64.mean(dim=(-2, -1), keepdim=True)
    w = w64.to(weight.dtype)
    cy, cx = w.shape[-2] // 2, w.shape[-1] // 2
    residual = w.to(torch.float64).sum(dim=(-2, -1))
    w64 = w.to(torch.float64)
    w64[..., cy, cx] -= residual
    return w64.to(weight.dtype)


def zero_dc_violation(weight: Tensor) -> float:
    """Largest per-channel |sum(K)| relative to max(1, sum|K|), computed in float64.

    A float32 kernel whose taps are large cannot sum to exactly zero, so the invariant is
    checked against the kernel's own scale: the DC gain must be at most 1e-6 of its L1 gain
    (and below 1e-6 absolute for kernels with L1 norm <= 1, as before).
    """
    w64 = weight.detach().to(torch.float64)
    sums = w64.sum(dim=(-2, -1)).abs()
    scale = w64.abs().sum(dim=(-2, -1)).clamp_min(1.0)
    return float((sums / scale).max().item())


def zero_dc_cast(weight: Tensor, dtype: torch.dtype = torch.float16, iters: int = 8) -> Tensor:
    """Round zero-DC depthwise kernels to ``dtype`` while keeping each channel's sum at zero.

    A plain cast rounds every tap independently and re-introduces a DC gain (about 2e-4 of
    the kernel's L1 gain for float16 on trained kernels). Here the float64 residual of the
    cast is pushed, per channel, into the tap that can absorb it with the least rounding
    (the one closest to the residual); repeating this shrinks the residual by roughly the
    format's precision each pass. Returns values representable in ``dtype``, in ``dtype``.
    """
    if weight.dim() != 4:
        raise ValueError(f"Expected (C, 1, kH, kW) weight, got {tuple(weight.shape)}.")
    w64 = weight.detach().to(torch.float64)
    w64 = w64 - w64.mean(dim=(-2, -1), keepdim=True)
    q = w64.to(dtype)
    c = q.shape[0]
    flat_shape = (c, -1)
    for _ in range(iters):
        q64 = q.to(torch.float64).reshape(flat_shape)
        residual = q64.sum(dim=1, keepdim=True)
        if bool((residual == 0).all()):
            break
        idx = (q64 - residual).abs().argmin(dim=1, keepdim=True)
        target = q64.gather(1, idx) - residual
        q64 = q64.scatter(1, idx, target.to(dtype).to(torch.float64))
        q = q64.reshape(q.shape).to(dtype)
    return q


def snap_zero_dc_kernels(model: nn.Module, dtype: torch.dtype = torch.float16) -> int:
    """Make every deployed zero-DC HP kernel exactly representable in ``dtype`` with zero sum.

    The weights stay in their original dtype (so PyTorch/ONNX/ORT still run in float32), but
    each value is already a ``dtype`` number, so TensorRT's FP16 weight cast is exact and the
    zero-DC invariant survives the engine build. Returns the number of kernels snapped.
    """
    n = 0
    for m in model.modules():
        if isinstance(m, RepZeroDCConv) and m.deploy and m.zero_dc:
            w = m.reparam_conv.weight
            with torch.no_grad():
                w.copy_(zero_dc_cast(w, dtype).to(w.dtype))
            n += 1
    return n


def fold_conv_bn_tensors(
    weight: Tensor,
    conv_bias: Tensor | None,
    bn: nn.BatchNorm2d,
    *,
    allow_bias: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Fold Conv2d weights/bias with BatchNorm2d running statistics in double precision.

    When allow_bias=False, enforces zero-DC invariants: conv_bias and bn.bias must be None
    (or zero) and bn.running_mean must be strictly zero, returning fused_bias=None.
    """
    if bn.running_var is None or bn.running_mean is None:
        raise RuntimeError("BatchNorm2d must have track_running_stats=True for deployment folding.")

    orig_dtype = weight.dtype
    w64 = weight.detach().to(torch.float64)
    var64 = bn.running_var.detach().to(torch.float64)
    mean64 = bn.running_mean.detach().to(torch.float64)
    inv_std = torch.rsqrt(var64 + bn.eps)

    gamma = bn.weight.detach().to(torch.float64) if (bn.affine and bn.weight is not None) else torch.ones_like(var64)
    scale = gamma * inv_std
    fused_weight = (w64 * scale.view(-1, 1, 1, 1)).to(orig_dtype)

    if not allow_bias:
        if conv_bias is not None and torch.any(conv_bias != 0):
            raise AssertionError("Zero-DC folding forbids non-zero convolution bias.")
        if bn.bias is not None and torch.any(bn.bias != 0):
            raise AssertionError("Zero-DC folding forbids non-zero BatchNorm bias.")
        if torch.any(bn.running_mean != 0):
            raise AssertionError("Zero-DC folding requires BatchNorm running_mean to be zero.")
        return fused_weight, None

    beta = bn.bias.detach().to(torch.float64) if (bn.affine and bn.bias is not None) else torch.zeros_like(var64)
    c_bias = conv_bias.detach().to(torch.float64) if conv_bias is not None else torch.zeros_like(var64)
    fused_bias = (beta + (c_bias - mean64) * scale).to(orig_dtype)
    return fused_weight, fused_bias


def fuse_conv2d_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Fold a Conv2d + BatchNorm2d pair into a single nn.Conv2d with bias=True."""
    fused_w, fused_b = fold_conv_bn_tensors(conv.weight, conv.bias, bn, allow_bias=True)
    if fused_b is None:
        raise RuntimeError("Expected fused bias when folding standard Conv2d + BatchNorm2d.")
    fused = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
        padding_mode=conv.padding_mode,
        device=conv.weight.device,
        dtype=conv.weight.dtype,
    )
    fused.weight.data.copy_(fused_w)
    fused.bias.data.copy_(fused_b)
    return fused


class BiasFreeBatchNorm2d(nn.BatchNorm2d):
    """Scale-only BatchNorm2d without mean subtraction or bias for strict zero-DC paths.

    Tracks the uncentered second moment E[x^2] in running_var while keeping running_mean at 0
    and bias=None so evaluation and folding remain strictly linear with zero DC offset.
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float | None = 0.1,
        affine: bool = True,
    ) -> None:
        super().__init__(
            num_features=num_features,
            eps=eps,
            momentum=momentum,
            affine=affine,
            track_running_stats=True,
        )
        self.register_parameter("bias", None)

    def reset_parameters(self) -> None:
        if hasattr(self, "running_mean") and self.running_mean is not None:
            self.running_mean.zero_()
        if hasattr(self, "running_var") and self.running_var is not None:
            self.running_var.fill_(1.0)
        if hasattr(self, "num_batches_tracked") and self.num_batches_tracked is not None:
            self.num_batches_tracked.zero_()
        if self.affine:
            if hasattr(self, "weight") and self.weight is not None:
                nn.init.ones_(self.weight)
            if hasattr(self, "bias") and self.bias is not None:
                nn.init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        if x.dim() != 4:
            raise ValueError(f"Expected 4D input (N, C, H, W), got shape {tuple(x.shape)}.")

        if self.training:
            ms = x.pow(2).mean(dim=(0, 2, 3))
            with torch.no_grad():
                n = x.shape[0] * x.shape[2] * x.shape[3]
                if self.num_batches_tracked is not None:
                    self.num_batches_tracked.add_(1)
                    mom = 1.0 / float(self.num_batches_tracked.item()) if self.momentum is None else self.momentum
                else:
                    mom = 0.1 if self.momentum is None else self.momentum
                unbiased_ms = ms * (n / max(n - 1, 1)) if n > 1 else ms
                if self.running_var is not None:
                    self.running_var.mul_(1.0 - mom).add_(unbiased_ms, alpha=mom)
            var = ms
        else:
            if self.running_var is None:
                raise RuntimeError("BiasFreeBatchNorm2d requires running_var in eval mode.")
            var = self.running_var

        inv_std = torch.rsqrt(var + self.eps)
        scale = self.weight * inv_std if (self.affine and self.weight is not None) else inv_std
        return x * scale.view(1, -1, 1, 1)


class RepZeroDCConv(nn.Module):
    """Multi-branch reparameterizable depthwise high-pass conv with strict zero-DC projection.

    During training (zero_dc=True), projects each depthwise kernel K <- K - mean(K) per channel
    in forward() and applies BiasFreeBatchNorm2d on each branch (5x5 + 3x3 for k >= 5).
    switch_to_deploy() fuses branches and BN scales into a single nn.Conv2d(..., bias=False).
    """

    def __init__(
        self,
        channels: int,
        k: int = 5,
        stride: int = 1,
        eps: float = 1e-5,
        zero_dc: bool = True,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}.")
        if k < 3 or k % 2 == 0:
            raise ValueError(f"k must be an odd integer >= 3, got {k}.")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}.")

        self.channels = channels
        self.k = k
        self.stride = stride
        self.eps = eps
        self.zero_dc = zero_dc
        self.deploy = deploy

        if deploy:
            self.reparam_conv = nn.Conv2d(
                channels,
                channels,
                kernel_size=k,
                stride=stride,
                padding=k // 2,
                groups=channels,
                bias=not zero_dc,
            )
            if zero_dc:
                with torch.no_grad():
                    self.reparam_conv.weight.sub_(
                        self.reparam_conv.weight.mean(dim=(-2, -1), keepdim=True)
                    )
        else:
            bn_cls = BiasFreeBatchNorm2d if zero_dc else nn.BatchNorm2d
            self.dw_main = nn.Conv2d(
                channels,
                channels,
                kernel_size=k,
                stride=stride,
                padding=k // 2,
                groups=channels,
                bias=False,
            )
            self.bn_main = bn_cls(channels, eps=eps)

            if k >= 5:
                self.dw_sub: nn.Conv2d | None = nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=channels,
                    bias=False,
                )
                self.bn_sub: nn.BatchNorm2d | None = bn_cls(channels, eps=eps)
            else:
                self.dw_sub = None
                self.bn_sub = None

    def _project_kernel(self, weight: Tensor) -> Tensor:
        if not self.zero_dc:
            return weight
        return weight - weight.mean(dim=(-2, -1), keepdim=True)

    def _compute_fused_params(self) -> tuple[Tensor, Tensor | None]:
        w_main, b_main = fold_conv_bn_tensors(
            self._project_kernel(self.dw_main.weight),
            None,
            self.bn_main,
            allow_bias=not self.zero_dc,
        )
        if self.dw_sub is not None and self.bn_sub is not None:
            w_sub, b_sub = fold_conv_bn_tensors(
                self._project_kernel(self.dw_sub.weight),
                None,
                self.bn_sub,
                allow_bias=not self.zero_dc,
            )
            pad = (self.k - 3) // 2
            w_fused = w_main + F.pad(w_sub, [pad, pad, pad, pad])
            b_fused = None if (b_main is None and b_sub is None) else (
                (b_main if b_main is not None else 0) + (b_sub if b_sub is not None else 0)
            )
        else:
            w_fused = w_main
            b_fused = b_main

        if self.zero_dc:
            if b_fused is not None:
                raise AssertionError("Zero-DC RepZeroDCConv cannot produce a fused bias.")
            # Re-centre in float64 and push the cast's rounding residual into the centre tap.
            w_fused = project_zero_dc(w_fused)
            violation = zero_dc_violation(w_fused)
            if violation >= ZERO_DC_REL_TOL:
                raise AssertionError(
                    f"Zero-DC kernel sum check failed after fold: max|sum|/max(1,|K|_1)={violation:.3e}"
                )

        return w_fused, b_fused

    def effective_kernel(self) -> Tensor:
        """Return the effective (C, 1, k, k) depthwise kernel for inspection and testing."""
        if self.deploy:
            return self.reparam_conv.weight
        w_fused, _ = self._compute_fused_params()
        return w_fused

    def forward(self, x: Tensor) -> Tensor:
        if self.deploy:
            return self.reparam_conv(x)

        w_main = self._project_kernel(self.dw_main.weight)
        out = self.bn_main(
            F.conv2d(
                x,
                w_main,
                bias=None,
                stride=self.stride,
                padding=self.k // 2,
                groups=self.channels,
            )
        )
        if self.dw_sub is not None and self.bn_sub is not None:
            w_sub = self._project_kernel(self.dw_sub.weight)
            out = out + self.bn_sub(
                F.conv2d(
                    x,
                    w_sub,
                    bias=None,
                    stride=self.stride,
                    padding=1,
                    groups=self.channels,
                )
            )
        return out

    def switch_to_deploy(self) -> None:
        """Fuse multi-branch zero-DC kernels and BN scales into a single static Conv2d."""
        if self.deploy:
            return

        w_fused, b_fused = self._compute_fused_params()
        reparam = nn.Conv2d(
            self.channels,
            self.channels,
            kernel_size=self.k,
            stride=self.stride,
            padding=self.k // 2,
            groups=self.channels,
            bias=not self.zero_dc,
            device=self.dw_main.weight.device,
            dtype=self.dw_main.weight.dtype,
        )
        reparam.weight.data.copy_(w_fused)
        if b_fused is not None and reparam.bias is not None:
            reparam.bias.data.copy_(b_fused)

        self.reparam_conv = reparam
        for attr in ("dw_main", "bn_main", "dw_sub", "bn_sub"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.deploy = True

        if self.zero_dc:
            violation = zero_dc_violation(self.reparam_conv.weight)
            if violation >= ZERO_DC_REL_TOL:
                raise AssertionError(
                    f"Deployed HP kernel violates zero-DC invariant: max|sum|/max(1,|K|_1)={violation:.3e}"
                )


class RepSoftmaxLPConv(nn.Module):
    """Complementary low-pass depthwise conv with spatial softmax branches during training.

    During training (softmax_lp=True), constrains kxk and optional 3x3 kernels via spatial softmax
    (K >= 0, sum(K) == 1) and combines them with an optional identity branch using per-channel
    softmax branch weights. switch_to_deploy() folds all branches into one static Conv2d.
    """

    def __init__(
        self,
        channels: int,
        k: int = 7,
        stride: int = 1,
        use_3x3: bool = True,
        use_identity: bool = True,
        softmax_lp: bool = True,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}.")
        if k < 3 or k % 2 == 0:
            raise ValueError(f"k must be an odd integer >= 3, got {k}.")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}.")

        self.channels = channels
        self.k = k
        self.stride = stride
        self.use_3x3 = use_3x3 and k > 3
        self.has_identity = use_identity and stride == 1
        self.softmax_lp = softmax_lp
        self.deploy = deploy

        if deploy:
            self.reparam_conv = nn.Conv2d(
                channels,
                channels,
                kernel_size=k,
                stride=stride,
                padding=k // 2,
                groups=channels,
                bias=not softmax_lp,
            )
            if softmax_lp:
                with torch.no_grad():
                    self.reparam_conv.weight.fill_(1.0 / float(k * k))
            return

        if softmax_lp:
            self.weight_main = nn.Parameter(torch.randn(channels, 1, k, k) * 0.02)
            n_branches = 1
            if self.use_3x3:
                self.weight_3x3: nn.Parameter | None = nn.Parameter(torch.randn(channels, 1, 3, 3) * 0.02)
                n_branches += 1
            else:
                self.weight_3x3 = None
            if self.has_identity:
                n_branches += 1
            self.branch_logits: nn.Parameter | None = (
                nn.Parameter(torch.zeros(channels, n_branches)) if n_branches > 1 else None
            )
        else:
            self.dw_main = nn.Conv2d(
                channels,
                channels,
                kernel_size=k,
                stride=stride,
                padding=k // 2,
                groups=channels,
                bias=False,
            )
            self.bn_main = nn.BatchNorm2d(channels)
            if self.use_3x3:
                self.dw_3x3: nn.Conv2d | None = nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=channels,
                    bias=False,
                )
                self.bn_3x3: nn.BatchNorm2d | None = nn.BatchNorm2d(channels)
            else:
                self.dw_3x3 = None
                self.bn_3x3 = None
            self.bn_id: nn.BatchNorm2d | None = nn.BatchNorm2d(channels) if self.has_identity else None

    def _spatial_softmax(self, logits: Tensor, size: int) -> Tensor:
        return F.softmax(logits.flatten(-2), dim=-1).view(self.channels, 1, size, size)

    def _compute_fused_params(self) -> tuple[Tensor, Tensor | None]:
        if self.softmax_lp:
            k_main = self._spatial_softmax(self.weight_main, self.k)
            if self.branch_logits is None:
                k_fused = k_main
            else:
                bw = F.softmax(self.branch_logits, dim=1)
                k_fused = bw[:, 0].view(self.channels, 1, 1, 1) * k_main
                idx = 1
                if self.weight_3x3 is not None:
                    k_3x3 = self._spatial_softmax(self.weight_3x3, 3)
                    pad = (self.k - 3) // 2
                    k_fused = k_fused + bw[:, idx].view(self.channels, 1, 1, 1) * F.pad(k_3x3, [pad, pad, pad, pad])
                    idx += 1
                if self.has_identity:
                    k_id = torch.zeros_like(k_main)
                    k_id[:, 0, self.k // 2, self.k // 2] = 1.0
                    k_fused = k_fused + bw[:, idx].view(self.channels, 1, 1, 1) * k_id

            if bool((k_fused < -1e-7).any()):
                raise AssertionError("Softmax LP kernel must be non-negative.")
            max_sum_err = float((k_fused.sum(dim=(-2, -1)) - 1.0).abs().max().item())
            if max_sum_err >= 1e-6:
                raise AssertionError(f"Softmax LP kernel sum must be 1.0, max error={max_sum_err:.3e}")
            return k_fused, None

        w_fused, b_fused = fold_conv_bn_tensors(self.dw_main.weight, None, self.bn_main, allow_bias=True)
        assert b_fused is not None
        if self.dw_3x3 is not None and self.bn_3x3 is not None:
            w_3x3, b_3x3 = fold_conv_bn_tensors(self.dw_3x3.weight, None, self.bn_3x3, allow_bias=True)
            assert b_3x3 is not None
            pad = (self.k - 3) // 2
            w_fused = w_fused + F.pad(w_3x3, [pad, pad, pad, pad])
            b_fused = b_fused + b_3x3
        if self.bn_id is not None:
            k_id = torch.zeros_like(w_fused)
            k_id[:, 0, self.k // 2, self.k // 2] = 1.0
            w_id, b_id = fold_conv_bn_tensors(k_id, None, self.bn_id, allow_bias=True)
            assert b_id is not None
            w_fused = w_fused + w_id
            b_fused = b_fused + b_id
        return w_fused, b_fused

    def effective_kernel(self) -> Tensor:
        """Return the effective (C, 1, k, k) depthwise kernel for inspection and testing."""
        if self.deploy:
            return self.reparam_conv.weight
        w_fused, _ = self._compute_fused_params()
        return w_fused

    def forward(self, x: Tensor) -> Tensor:
        if self.deploy:
            return self.reparam_conv(x)

        if self.softmax_lp:
            k_main = self._spatial_softmax(self.weight_main, self.k)
            branches = [
                F.conv2d(
                    x,
                    k_main,
                    bias=None,
                    stride=self.stride,
                    padding=self.k // 2,
                    groups=self.channels,
                )
            ]
            if self.weight_3x3 is not None:
                k_3x3 = self._spatial_softmax(self.weight_3x3, 3)
                branches.append(
                    F.conv2d(
                        x,
                        k_3x3,
                        bias=None,
                        stride=self.stride,
                        padding=1,
                        groups=self.channels,
                    )
                )
            if self.has_identity:
                branches.append(x)

            if self.branch_logits is None:
                return branches[0]

            bw = F.softmax(self.branch_logits, dim=1)
            out = bw[:, 0].view(1, self.channels, 1, 1) * branches[0]
            for idx in range(1, len(branches)):
                out = out + bw[:, idx].view(1, self.channels, 1, 1) * branches[idx]
            return out

        out = self.bn_main(self.dw_main(x))
        if self.dw_3x3 is not None and self.bn_3x3 is not None:
            out = out + self.bn_3x3(self.dw_3x3(x))
        if self.bn_id is not None:
            out = out + self.bn_id(x)
        return out

    def switch_to_deploy(self) -> None:
        """Fold spatial softmax (or unconstrained RepDW) branches into a single static Conv2d."""
        if self.deploy:
            return

        w_fused, b_fused = self._compute_fused_params()
        device = self.weight_main.device if self.softmax_lp else self.dw_main.weight.device
        dtype = self.weight_main.dtype if self.softmax_lp else self.dw_main.weight.dtype

        reparam = nn.Conv2d(
            self.channels,
            self.channels,
            kernel_size=self.k,
            stride=self.stride,
            padding=self.k // 2,
            groups=self.channels,
            bias=not self.softmax_lp,
            device=device,
            dtype=dtype,
        )
        reparam.weight.data.copy_(w_fused)
        if b_fused is not None and reparam.bias is not None:
            reparam.bias.data.copy_(b_fused)

        self.reparam_conv = reparam
        for attr in ("weight_main", "weight_3x3", "branch_logits", "dw_main", "bn_main", "dw_3x3", "bn_3x3", "bn_id"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.deploy = True


class HPEnergyContrastGate(nn.Module):
    """High-Pass Energy Contrast Gate operating on E = |HP(x)| or HP(x)^2.

    Computes regional energy statistics r on an s x s grid, global noise floor g = Mean(r),
    passes Concat([r, r - g]) through a 1x1 MLP + Sigmoid, and upsamples with nearest-neighbor
    interpolation to produce per-channel spatial modulation maps (a_hp, a_lp).
    """

    def __init__(
        self,
        channels: int,
        grid_size: int = 4,
        reduction: int = 4,
        energy_mode: EnergyMode = "l1",
        act_layer: type[nn.Module] = nn.ReLU,
        input_size: tuple[int, int] | None = None,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}.")
        if grid_size < 1:
            raise ValueError(f"grid_size must be >= 1, got {grid_size}.")
        if reduction < 1:
            raise ValueError(f"reduction must be >= 1, got {reduction}.")
        if energy_mode not in ("l1", "l2"):
            raise ValueError(f"energy_mode must be 'l1' or 'l2', got {energy_mode!r}.")

        self.channels = channels
        self.grid_size = grid_size
        self.reduction = reduction
        self.energy_mode = energy_mode
        self.deploy = deploy

        mid_channels = max(channels // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(2 * channels, mid_channels, kernel_size=1, bias=True),
            act_layer(),
            nn.Conv2d(mid_channels, 2 * channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.static_input_size: tuple[int, int] | None = None
        self.static_grid_size: tuple[int, int] | None = None
        self.static_pool: nn.AvgPool2d | None = None
        self.static_global_pool: nn.AvgPool2d | None = None
        if input_size is not None:
            self._configure_static_pools(input_size)

    def _configure_static_pools(self, input_size: tuple[int, int]) -> None:
        height, width = input_size
        (kh, kw), (sh, sw), (s_h, s_w) = compute_grid_pool_params(height, width, self.grid_size)
        self.static_input_size = (height, width)
        self.static_grid_size = (s_h, s_w)
        self.static_pool = nn.AvgPool2d(kernel_size=(kh, kw), stride=(sh, sw))
        self.static_global_pool = nn.AvgPool2d(kernel_size=(s_h, s_w), stride=(s_h, s_w))

    def switch_to_deploy(self, input_size: tuple[int, int] | None = None) -> None:
        """Freeze static AvgPool2d kernels for TensorRT/ONNX export when input_size is provided."""
        if input_size is not None:
            self._configure_static_pools(input_size)
        self.deploy = True

    def forward(self, hp: Tensor) -> tuple[Tensor, Tensor]:
        e = torch.abs(hp) if self.energy_mode == "l1" else hp * hp
        in_export = torch.onnx.is_in_onnx_export() or torch.compiler.is_exporting()

        use_static = (
            self.static_pool is not None
            and self.static_global_pool is not None
            and (self.deploy or (hp.shape[-2], hp.shape[-1]) == self.static_input_size)
        )
        if use_static:
            assert self.static_pool is not None and self.static_global_pool is not None
            assert self.static_input_size is not None and self.static_grid_size is not None
            if self.deploy and not in_export and (hp.shape[-2], hp.shape[-1]) != self.static_input_size:
                raise ValueError(
                    f"Static deploy gate expects spatial size {self.static_input_size}, "
                    f"got {(hp.shape[-2], hp.shape[-1])}."
                )
            r = self.static_pool(e)
            g = self.static_global_pool(r)
            grid_hw = self.static_grid_size
            target_hw = self.static_input_size
        else:
            if self.deploy and in_export:
                raise RuntimeError(
                    "HPEnergyContrastGate cannot be exported to ONNX without static input_size; "
                    "pass input_size to switch_to_deploy() or __init__()."
                )
            height, width = int(hp.shape[-2]), int(hp.shape[-1])
            (kh, kw), (sh, sw), grid_hw = compute_grid_pool_params(height, width, self.grid_size)
            r = F.avg_pool2d(e, kernel_size=(kh, kw), stride=(sh, sw))
            g = F.avg_pool2d(r, kernel_size=grid_hw, stride=grid_hw)
            target_hw = (height, width)

        attn = self.mlp(torch.cat([r, r - g], dim=1))
        if grid_hw != target_hw:
            attn = F.interpolate(attn, size=target_hw, mode="nearest")

        a_hp = attn[:, : self.channels]
        a_lp = attn[:, self.channels :]
        return a_hp, a_lp


class FLAREv2Op(nn.Module):
    """Dual-path FLAREv2 operator: y = (1 + a_hp) * HP(x) + (1 + a_lp) * LP(x)."""

    def __init__(
        self,
        channels: int,
        hp_kernel: int = 5,
        lp_kernel: int = 7,
        stride: int = 1,
        grid_size: int = 4,
        gate_reduction: int = 4,
        energy_mode: EnergyMode = "l1",
        gate_act_layer: type[nn.Module] = nn.ReLU,
        use_zero_dc: bool = True,
        use_softmax_lp: bool = True,
        gate_type: GateType = "hp_energy",
        input_size: tuple[int, int] | None = None,
        deploy: bool = False,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.stride = stride
        self.gate_type = gate_type
        self.deploy = deploy

        self.hp_conv = RepZeroDCConv(
            channels=channels,
            k=hp_kernel,
            stride=stride,
            zero_dc=use_zero_dc,
            deploy=deploy,
        )
        self.lp_conv = RepSoftmaxLPConv(
            channels=channels,
            k=lp_kernel,
            stride=stride,
            softmax_lp=use_softmax_lp,
            deploy=deploy,
        )

        gate_input_size = (input_size[0] // stride, input_size[1] // stride) if input_size is not None else None
        if gate_type == "hp_energy":
            self.gate: nn.Module | None = HPEnergyContrastGate(
                channels=channels,
                grid_size=grid_size,
                reduction=gate_reduction,
                energy_mode=energy_mode,
                act_layer=gate_act_layer,
                input_size=gate_input_size,
                deploy=deploy,
            )
        elif gate_type == "none":
            self.gate = None
        else:
            try:
                from flare.baselines.gates import build_gate  # type: ignore[import-not-found]
            except ImportError as exc:
                raise NotImplementedError(
                    f"Gate type {gate_type!r} requires flare.baselines.gates, which is not yet implemented."
                ) from exc
            self.gate = build_gate(
                gate_type=gate_type,
                channels=channels,
                grid_size=grid_size,
                reduction=gate_reduction,
                input_size=gate_input_size,
                deploy=deploy,
            )

    def switch_to_deploy(self, input_size: tuple[int, int] | None = None) -> None:
        """Fold HP/LP branches and configure static gate pooling for deployment."""
        self.hp_conv.switch_to_deploy()
        self.lp_conv.switch_to_deploy()
        if self.gate is not None and hasattr(self.gate, "switch_to_deploy"):
            gate_size = (
                (input_size[0] // self.stride, input_size[1] // self.stride)
                if input_size is not None
                else None
            )
            self.gate.switch_to_deploy(input_size=gate_size)
        self.deploy = True

    def forward(self, x: Tensor) -> Tensor:
        hp = self.hp_conv(x)
        lp = self.lp_conv(x)
        if self.gate is None:
            return hp + lp
        if isinstance(self.gate, HPEnergyContrastGate):
            a_hp, a_lp = self.gate(hp)
            return (1.0 + a_hp) * hp + (1.0 + a_lp) * lp
        return self.gate(x, hp, lp)
