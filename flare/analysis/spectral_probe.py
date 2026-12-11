"""Radially averaged 2D FFT power spectrum probe across P2-P5 feature maps."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig
from flare.models.ops import GatePlacement, GateType
from flare.utils import seed_everything


@dataclass(frozen=True)
class StageSpectrum:
    """Radially averaged 2D FFT spectrum and band summary for one stage."""

    stage: str
    shape: tuple[int, int, int, int]
    freqs: list[float]
    power: list[float]
    dc_fraction: float
    low_freq_energy: float
    mid_freq_energy: float
    high_freq_energy: float
    high_to_low_ratio: float


def radial_power_spectrum_2d(
    feat: Tensor,
    *,
    normalize: bool = True,
    hann_window: bool = False,
    remove_dc: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute radially averaged 2D FFT power spectrum of a tensor.

    Args:
        feat: Tensor of shape (B, C, H, W), (C, H, W), or (H, W).
        normalize: If True, normalize radial power bins to sum to 1.0.
        hann_window: If True, apply a 2D Hann window before FFT to reduce boundary leakage.
        remove_dc: If True, subtract spatial mean per channel before FFT.

    Returns:
        Tuple (freqs, radial_power) where freqs in [0, 1] maps DC (0) to Nyquist (1).
    """
    if feat.dim() == 2:
        x = feat.unsqueeze(0).unsqueeze(0)
    elif feat.dim() == 3:
        x = feat.unsqueeze(0)
    elif feat.dim() == 4:
        x = feat
    else:
        raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(feat.shape)}.")

    x = x.detach().to(dtype=torch.float32)
    h, w = int(x.shape[-2]), int(x.shape[-1])
    if h < 2 or w < 2:
        raise ValueError(f"Spatial dims must be >= 2 for 2D FFT, got {(h, w)}.")

    if remove_dc:
        x = x - x.mean(dim=(-2, -1), keepdim=True)
    if hann_window:
        win_h = torch.hann_window(h, periodic=False, device=x.device, dtype=x.dtype)
        win_w = torch.hann_window(w, periodic=False, device=x.device, dtype=x.dtype)
        x = x * (win_h[:, None] * win_w[None, :]).view(1, 1, h, w)

    fft2 = torch.fft.fft2(x, norm="ortho")
    fft2_shift = torch.fft.fftshift(fft2, dim=(-2, -1))
    power_2d = (fft2_shift.real.pow(2) + fft2_shift.imag.pow(2)).mean(dim=(0, 1)).cpu().numpy()

    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_bin = np.rint(radius).astype(np.int64)
    r_max = min(h, w) // 2

    mask = r_bin <= r_max
    flat_bins = r_bin[mask]
    flat_power = power_2d[mask]

    bin_sum = np.bincount(flat_bins, weights=flat_power, minlength=r_max + 1)
    bin_count = np.bincount(flat_bins, minlength=r_max + 1)
    radial_power = bin_sum / np.maximum(bin_count, 1)

    if normalize:
        total = float(radial_power.sum())
        if total > 0.0:
            radial_power = radial_power / total

    freqs = np.arange(r_max + 1, dtype=np.float64) / float(max(r_max, 1))
    return freqs, radial_power


def compute_stage_spectra(
    backbone: nn.Module,
    x: Tensor,
    *,
    normalize: bool = True,
    hann_window: bool = False,
    remove_dc: bool = False,
) -> dict[str, StageSpectrum]:
    """Compute radially averaged 2D FFT power spectra across P2-P5 feature maps."""
    was_training = backbone.training
    backbone.eval()
    try:
        with torch.no_grad():
            outputs = backbone(x)
    finally:
        if was_training:
            backbone.train()

    if len(outputs) != 4:
        raise ValueError(f"Expected 4 backbone stage outputs (P2-P5), got {len(outputs)}.")

    results: dict[str, StageSpectrum] = {}
    for name, feat in zip(("P2", "P3", "P4", "P5"), outputs):
        freqs, power = radial_power_spectrum_2d(
            feat,
            normalize=normalize,
            hann_window=hann_window,
            remove_dc=remove_dc,
        )
        total = float(power.sum()) + 1e-12
        norm_p = power / total
        dc_frac = float(norm_p[0])
        ac_mask = freqs > 0
        ac_power = power[ac_mask]
        ac_freqs = freqs[ac_mask]
        ac_total = float(ac_power.sum()) + 1e-12
        ac_norm = ac_power / ac_total
        low_e = float(ac_norm[ac_freqs <= (1.0 / 3.0 + 1e-9)].sum())
        mid_e = float(ac_norm[(ac_freqs > (1.0 / 3.0 + 1e-9)) & (ac_freqs <= (2.0 / 3.0 + 1e-9))].sum())
        high_e = float(ac_norm[ac_freqs > (2.0 / 3.0 + 1e-9)].sum())
        ratio = high_e / max(low_e, 1e-12)

        results[name] = StageSpectrum(
            stage=name,
            shape=(int(feat.shape[0]), int(feat.shape[1]), int(feat.shape[2]), int(feat.shape[3])),
            freqs=freqs.tolist(),
            power=power.tolist(),
            dc_fraction=dc_frac,
            low_freq_energy=low_e,
            mid_freq_energy=mid_e,
            high_freq_energy=high_e,
            high_to_low_ratio=ratio,
        )
    return results


def _make_probe_batch(batch_size: int, input_size: tuple[int, int]) -> Tensor:
    """Generate broadband forensic test images containing both smooth and high-frequency content."""
    h, w = input_size
    base = torch.randn(batch_size, 3, h, w) * 0.25
    yy = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w)
    envelope = torch.sin(3.0 * yy) + torch.cos(3.0 * xx)
    hf_pattern = torch.sin(24.0 * torch.pi * xx) * torch.cos(24.0 * torch.pi * yy) * 0.15
    return base + envelope + hf_pattern


def _print_spectra_table(title: str, spectra: dict[str, StageSpectrum]) -> None:
    print(f"=== {title} ===")
    print(f"{'Stage':<6} {'Shape':<20} {'DC%':>8} {'Low%':>8} {'Mid%':>8} {'High%':>8} {'H/L':>8}")
    for name in ("P2", "P3", "P4", "P5"):
        s = spectra[name]
        print(
            f"{name:<6} {str(s.shape):<20} "
            f"{s.dc_fraction * 100:>7.2f}% "
            f"{s.low_freq_energy * 100:>7.2f}% "
            f"{s.mid_freq_energy * 100:>7.2f}% "
            f"{s.high_freq_energy * 100:>7.2f}% "
            f"{s.high_to_low_ratio:>8.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute radially averaged 2D FFT power spectra of P2-P5.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--gate-type",
        type=str,
        default="hp_energy",
        choices=["none", "se", "eca", "cbam", "conam", "mean_contrast", "hp_energy"],
    )
    parser.add_argument(
        "--gate-placement",
        type=str,
        default="all",
        choices=["all", "stage_end", "p2_p3"],
    )
    parser.add_argument("--no-zero-dc", action="store_true")
    parser.add_argument("--no-softmax-lp", action="store_true")
    parser.add_argument("--hann-window", action="store_true")
    parser.add_argument("--remove-dc", action="store_true")
    parser.add_argument("--compare-repdw", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    input_size = (args.size, args.size)
    x = _make_probe_batch(args.batch_size, input_size)

    gate_type: GateType = args.gate_type  # type: ignore[assignment]
    gate_placement: GatePlacement = args.gate_placement  # type: ignore[assignment]

    flare_cfg = FLAREBackboneConfig(
        use_zero_dc=not args.no_zero_dc,
        use_softmax_lp=not args.no_softmax_lp,
        gate_type=gate_type,
        gate_placement=gate_placement,
        input_size=input_size,
    )
    flare_model = FLAREBackbone(flare_cfg)
    flare_model.switch_to_deploy(input_size=input_size)
    flare_spectra = compute_stage_spectra(
        flare_model,
        x,
        hann_window=args.hann_window,
        remove_dc=args.remove_dc,
    )
    _print_spectra_table("FLAREBackbone Radial 2D FFT Spectra", flare_spectra)

    payload: dict[str, object] = {
        "seed": args.seed,
        "input_size": input_size,
        "flare": {k: asdict(v) for k, v in flare_spectra.items()},
    }

    if args.compare_repdw:
        repdw_cfg = FLAREBackboneConfig(
            op_mode="repdw",
            use_zero_dc=False,
            use_softmax_lp=False,
            gate_type="none",
            input_size=input_size,
        )
        repdw_model = FLAREBackbone(repdw_cfg)
        repdw_model.switch_to_deploy(input_size=input_size)
        repdw_spectra = compute_stage_spectra(
            repdw_model,
            x,
            hann_window=args.hann_window,
            remove_dc=args.remove_dc,
        )
        _print_spectra_table("Plain RepDW Radial 2D FFT Spectra", repdw_spectra)
        payload["repdw"] = {k: asdict(v) for k, v in repdw_spectra.items()}

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
