"""Pre-flight check for a training machine (written for the RTX 5090).

Runs every GPU code path once on synthetic data: no dataset needed, about a minute.

    python -m flare.gpu_check                 # CUDA required
    python -m flare.gpu_check --device cpu    # logic only

Exits with status 1 if anything fails.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback

import torch

from flare.utils import seed_everything


def check_environment(device: torch.device, size: int, batch: int) -> str:
    info = f"python {sys.version.split()[0]}, torch {torch.__version__}"
    if device.type != "cuda":
        return info
    if not torch.cuda.is_available():
        raise RuntimeError(f"{info}: CUDA is not available. A '+cpu' build must be replaced: pip install --force-reinstall "
                           "torch torchvision --index-url https://download.pytorch.org/whl/cu128")
    major, minor = torch.cuda.get_device_capability(device)
    arch, built = f"sm_{major}{minor}", torch.cuda.get_arch_list()
    info += f", CUDA {torch.version.cuda}, {torch.cuda.get_device_name(device)} ({arch})"
    if arch not in built:
        raise RuntimeError(f"{info}: this PyTorch build has no {arch} kernels (it has {built}). "
                           "RTX 50-series needs torch >= 2.7 with CUDA 12.8 or newer.")
    return info


def check_detector(device: torch.device, size: int, batch: int) -> str:
    """AMP training steps with every loss term, then fp32 validation decode and mask output."""
    from flare.det.losses import DetLoss, LossWeights
    from flare.det.postprocess import decode, seg_probs
    from flare.models.backbone import FLAREBackboneConfig
    from flare.models.flare_det import FLAREDet, FLAREDetConfig

    cfg = FLAREDetConfig(backbone=FLAREBackboneConfig(stem_type="forensic", gate_placement="stage_end",
                                                      input_size=(size, size)), n_types=2, return_gate_attention=True)
    model = FLAREDet(cfg).to(device).train()
    crit = DetLoss(reg_max=cfg.reg_max, n_types=2, weights=LossWeights(gate=0.1))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    x = torch.randn(batch, 3, size, size, device=device)
    lo, hi = size // 4, 3 * size // 4
    mask = torch.zeros(size, size)
    mask[lo:hi, lo:hi] = 1.0
    face = {"boxes": torch.tensor([[lo, lo, hi, hi]], dtype=torch.float32), "labels": torch.tensor([1]),
            "mask": mask, "boundary": mask}
    empty = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long),
             "mask": torch.zeros(size, size), "boundary": torch.zeros(size, size)}
    targets = [face if i % 2 == 0 else empty for i in range(batch)]
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    steps, warmup, t0 = 8, 3, 0.0
    for step in range(steps):
        if step == warmup:
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
        with torch.autocast(device.type, enabled=cuda):
            out = model(x)
        loss, parts = crit(out, targets, (size, size))
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}: {parts}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        scaler.step(opt)
        scaler.update()
    if cuda:
        torch.cuda.synchronize()
    rate = (steps - warmup) * batch / (time.perf_counter() - t0)
    model.eval()
    with torch.no_grad():
        out = model(x)
    decode(out, cfg.reg_max, (size, size), conf_thr=0.0)
    seg_probs(out, (size, size))
    mem = f", peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB" if cuda else ""
    return f"{size}px batch {batch}: {rate:.0f} img/s without data loading, loss {loss.item():.3f}{mem}"


def check_phase0(device: torch.device, size: int, batch: int) -> str:
    """One training step per ablation variant, then fold and PTQ, all on the device."""
    from flare.analysis.int8_dc_check import build_ptq_model
    from flare.analysis.micro_ablation import ForensicClassifier, build_five_way_variants
    from flare.models.backbone import FLAREBackbone

    x, y = torch.randn(4, 3, 224, 224, device=device), torch.tensor([0, 1, 0, 1], device=device)
    worst = 0.0
    specs = build_five_way_variants()
    for spec in specs:
        clf = ForensicClassifier(FLAREBackbone(spec.config)).to(device).train()
        opt = torch.optim.AdamW(clf.parameters(), lr=1e-3)
        torch.nn.functional.cross_entropy(clf(x), y).backward()
        opt.step()
        clf.eval()
        with torch.no_grad():
            before = clf(x)
            clf.backbone.switch_to_deploy(input_size=(224, 224))
            worst = max(worst, float((clf(x) - before).abs().max()))
            build_ptq_model(clf, x, zero_sum_fix=True)(x)
    if worst > 1e-3:
        raise RuntimeError(f"folding changed the logits by {worst:.2e}")
    return f"{len(specs)} variants trained, folded (max logit change {worst:.1e}) and quantised"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--size", type=int, default=416)
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args(argv)
    device = torch.device(a.device)
    seed_everything(42)
    failed = 0
    for name, fn in (("environment", check_environment), ("FLARE-Det", check_detector), ("Phase 0", check_phase0)):
        try:
            print(f"[ok]   {name}: {fn(device, a.size, a.batch_size)}", flush=True)
        except Exception as e:  # noqa: BLE001 - report every failure, then exit non-zero
            failed += 1
            print(f"[FAIL] {name}: {type(e).__name__}: {e}", flush=True)
            if fn is check_environment:
                break
            traceback.print_exc()
    print("ALL CHECKS PASSED" if not failed else "CHECKS FAILED", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
