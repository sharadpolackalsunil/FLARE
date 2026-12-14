"""Phase 0 (Days 4-6) 5-way operator micro-ablation & Day 7 PTQ AUC drop evaluation.

Compares matched-capacity 4-stage classifiers:
  1. repdw                       : Plain RepDW
  2. repdw_conam                 : RepDW + ConAM
  3. flare_mean_contrast         : FLARE (mean-contrast gate)
  4. flare_hp_energy             : FLARE (HP-energy gate, unconstrained LP)
  5. flare_hp_energy_softmax_lp  : FLARE (HP-energy gate + complementary softmax-LP)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from flare.analysis.ablation_protocol import (
    PhaseZeroVerdict,
    match_widths,
    phase0_verdict,
    scan_labeled_folder,
    split_by_video,
    video_level,
    with_widths,
)
from flare.analysis.int8_dc_check import build_ptq_model
from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig
from flare.utils import seed_everything


@dataclass(frozen=True)
class VariantSpec:
    """Configuration for one of the 5 Phase 0 ablation variants."""

    name: str
    config: FLAREBackboneConfig


@dataclass(frozen=True)
class VariantResult:
    """Evaluation summary for a single ablation variant."""

    name: str
    params: int
    fp32_auc: float
    fp32_eer: float
    fp32_acc: float
    int8_no_fix_auc: float | None = None
    int8_zero_sum_auc: float | None = None
    seed: int | None = None
    widths: tuple[int, int, int, int] | None = None
    best_epoch: int | None = None
    source_val_auc: float | None = None
    level: str = "image"


def compute_roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute binary ROC-AUC via Mann-Whitney U rank statistic (exact, no sklearn required)."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("Both positive (1) and negative (0) samples are required to compute ROC-AUC.")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    n = len(sorted_scores)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j

    pos_ranks = ranks[labels == 1].sum()
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    auc = (pos_ranks - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg)
    return float(auc)


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute Equal Error Rate (EER) from binary scores and labels."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both positive (1) and negative (0) samples are required to compute EER.")

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    # Thresholds only between distinct scores: tied samples are accepted or rejected together,
    # so the result cannot depend on the order of tied items. Index -1 = threshold above all.
    last_of_group = np.r_[np.diff(sorted_scores) != 0, True]
    tp = np.r_[0, np.cumsum(sorted_labels == 1)[last_of_group]]
    fp = np.r_[0, np.cumsum(sorted_labels == 0)[last_of_group]]
    fnr = 1.0 - tp / float(n_pos)
    fpr = fp / float(n_neg)
    idx = int(np.argmin(np.abs(fpr - fnr)))
    return float(0.5 * (fpr[idx] + fnr[idx]))


def build_five_way_variants(
    *,
    widths: tuple[int, int, int, int] = (32, 64, 128, 256),
    depths: tuple[int, int, int, int] = (2, 2, 2, 2),
    input_size: tuple[int, int] = (224, 224),
) -> list[VariantSpec]:
    """Return the 5 canonical Phase 0 Days 4-6 ablation configurations."""
    return [
        VariantSpec(
            name="repdw",
            config=FLAREBackboneConfig(
                widths=widths,
                depths=depths,
                op_mode="repdw",
                use_zero_dc=False,
                use_softmax_lp=False,
                gate_type="none",
                input_size=input_size,
            ),
        ),
        VariantSpec(
            name="repdw_conam",
            config=FLAREBackboneConfig(
                widths=widths,
                depths=depths,
                op_mode="repdw",
                use_zero_dc=False,
                use_softmax_lp=False,
                gate_type="conam",
                input_size=input_size,
            ),
        ),
        VariantSpec(
            name="flare_mean_contrast",
            config=FLAREBackboneConfig(
                widths=widths,
                depths=depths,
                op_mode="flare",
                use_zero_dc=True,
                use_softmax_lp=True,
                gate_type="mean_contrast",
                input_size=input_size,
            ),
        ),
        VariantSpec(
            name="flare_hp_energy",
            config=FLAREBackboneConfig(
                widths=widths,
                depths=depths,
                op_mode="flare",
                use_zero_dc=True,
                use_softmax_lp=False,
                gate_type="hp_energy",
                input_size=input_size,
            ),
        ),
        VariantSpec(
            name="flare_hp_energy_softmax_lp",
            config=FLAREBackboneConfig(
                widths=widths,
                depths=depths,
                op_mode="flare",
                use_zero_dc=True,
                use_softmax_lp=True,
                gate_type="hp_energy",
                input_size=input_size,
            ),
        ),
    ]


class ForensicClassifier(nn.Module):
    """Lightweight P2 + P5 forensic classifier head on top of FLAREBackbone."""

    def __init__(self, backbone: FLAREBackbone, num_classes: int = 2) -> None:
        super().__init__()
        self.backbone = backbone
        c_total = backbone.out_channels[0] + backbone.out_channels[-1]
        self.head = nn.Linear(c_total, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        p2, _, _, p5 = self.backbone(x)
        f2 = torch.abs(p2).mean(dim=(-2, -1))
        f5 = p5.mean(dim=(-2, -1))
        return self.head(torch.cat([f2, f5], dim=1))


def _make_synthetic_cross_domain_data(
    *,
    num_train: int,
    num_eval: int,
    input_size: tuple[int, int],
    seed: int,
) -> tuple[TensorDataset, TensorDataset]:
    """Synthetic train (domain A) and zero-shot eval (domain B) forensic crop datasets."""
    gen = torch.Generator().manual_seed(seed)
    h, w = input_size

    def _sample(n: int, *, dc_bias: float, freq_scale: float) -> tuple[Tensor, Tensor]:
        low = F.interpolate(
            torch.randn(n, 3, max(4, h // 8), max(4, w // 8), generator=gen),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        offsets = torch.empty(n, 3, 1, 1).uniform_(-0.8, 0.8, generator=gen) + dc_bias
        noise = torch.randn(n, 3, h, w, generator=gen) * 0.04
        yy = torch.arange(h, dtype=torch.float32).view(1, 1, h, 1)
        xx = torch.arange(w, dtype=torch.float32).view(1, 1, 1, w)
        artifact = torch.sin(freq_scale * torch.pi * xx) * torch.cos(freq_scale * torch.pi * yy) * 0.22

        labels = torch.zeros(n, dtype=torch.long)
        labels[n // 2 :] = 1
        perm = torch.randperm(n, generator=gen)
        x = low[perm] + offsets[perm] + noise[perm]
        labels = labels[perm]
        x = torch.where((labels == 1).view(-1, 1, 1, 1), x + artifact, x)
        return x, labels

    x_tr, y_tr = _sample(num_train, dc_bias=0.0, freq_scale=1.0)
    x_ev, y_ev = _sample(num_eval, dc_bias=1.5, freq_scale=0.75)
    return TensorDataset(x_tr, y_tr), TensorDataset(x_ev, y_ev)


class _LabeledImageDataset(torch.utils.data.Dataset):  # type: ignore[type-arg]
    """Images with explicit real=0 / fake=1 labels (see ablation_protocol.label_for_folder)."""

    def __init__(self, samples: list, transform: object) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> tuple[Tensor, int]:
        from PIL import Image

        s = self.samples[i]
        with Image.open(s.path) as im:
            img = im.convert("RGB")
        return self.transform(img), s.label  # type: ignore[operator]


def _image_transforms(input_size: tuple[int, int], train: bool) -> object:
    from torchvision import transforms

    ops: list[object] = [transforms.Resize(input_size)]
    if train:
        ops.append(transforms.RandomHorizontalFlip())
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
    return transforms.Compose(ops)


def _load_imagefolder_datasets(
    train_dir: Path,
    eval_dir: Path,
    input_size: tuple[int, int],
    *,
    val_fraction: float = 0.1,
    seed: int = 42,
    real_dirs: Sequence[str] = (),
    fake_dirs: Sequence[str] = (),
) -> tuple[object, object, object, list[str], list[str]]:
    """(train, source_val, eval, source_val_video_ids, eval_video_ids) with explicit labels.

    The source validation split holds out whole videos of the TRAINING set and is used
    only to pick the epoch; the eval (target) set is never used for any choice.
    """
    train_samples = scan_labeled_folder(train_dir, real_dirs, fake_dirs)
    eval_samples = scan_labeled_folder(eval_dir, real_dirs, fake_dirs)
    tr_idx, va_idx = split_by_video([s.video_id for s in train_samples], val_fraction, seed)
    tr = [train_samples[i] for i in tr_idx]
    va = [train_samples[i] for i in va_idx]
    return (
        _LabeledImageDataset(tr, _image_transforms(input_size, train=True)),
        _LabeledImageDataset(va, _image_transforms(input_size, train=False)),
        _LabeledImageDataset(eval_samples, _image_transforms(input_size, train=False)),
        [s.video_id for s in va],
        [s.video_id for s in eval_samples],
    )


def _predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:  # type: ignore[type-arg]
    """P(fake) per sample in loader order, and labels."""
    model.eval()
    probs: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            xb, yb = batch[0], batch[1]
            logits = model(xb.to(device))
            probs.append(F.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
            labels.append(np.asarray(yb))
    return np.concatenate(probs), np.concatenate(labels).astype(np.int64)


def _score(scores: np.ndarray, labels: np.ndarray, video_ids: Sequence[str] | None) -> tuple[float, float, float, str]:
    """(AUC, EER, acc, level). Video level when video ids group several frames."""
    level = "image"
    if video_ids is not None and len(set(video_ids)) < len(video_ids):
        scores, labels, _ = video_level(scores, labels, video_ids)
        level = "video"
    acc = float(((scores >= 0.5).astype(np.int64) == labels).mean())
    return compute_roc_auc(scores, labels), compute_eer(scores, labels), acc, level


def _count_params(config: FLAREBackboneConfig) -> int:
    return sum(p.numel() for p in ForensicClassifier(FLAREBackbone(config)).parameters())


def match_variant_params(specs: Sequence[VariantSpec], reference: str = "flare_hp_energy_softmax_lp",
                         tol: float = 0.05) -> list[VariantSpec]:
    """Rescale each variant's widths so its parameter count matches ``reference`` (AGENT.md:
    'matched params & latency'). Widths stay multiples of 8."""
    ref = next(s for s in specs if s.name == reference)
    target = _count_params(ref.config)
    out = []
    for spec in specs:
        if spec.name == reference:
            out.append(spec)
            continue
        widths, _ = match_widths(lambda w, c=spec.config: _count_params(with_widths(c, w)),
                                 spec.config.widths, target, tol=tol)
        out.append(VariantSpec(spec.name, with_widths(spec.config, widths)))
    return out


def _train_variant(
    spec: VariantSpec,
    train_loader: DataLoader,  # type: ignore[type-arg]
    val_loader: DataLoader | None,  # type: ignore[type-arg]
    val_video_ids: Sequence[str] | None,
    *,
    epochs: int,
    lr: float,
    device: torch.device,
    tag: str = "",
    verbose: bool = True,
) -> tuple[ForensicClassifier, int | None, float | None]:
    """Train with cosine LR; keep the epoch with the best SOURCE-validation AUC.

    With ``verbose`` one line per epoch is printed: loss, source-val AUC, time, and the share
    of the epoch spent waiting for data (high = data loading is the bottleneck, not the GPU).
    """
    clf = ForensicClassifier(FLAREBackbone(spec.config)).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(train_loader)))
    best_state, best_auc, best_epoch = None, None, None
    for epoch in range(epochs):
        clf.train()
        t0 = time.perf_counter()
        wait = 0.0
        loss_sum, n_batches = 0.0, 0
        t_fetch = time.perf_counter()
        for batch in train_loader:
            wait += time.perf_counter() - t_fetch
            xb = batch[0].to(device, non_blocking=True)
            yb = batch[1].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(clf(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss.detach())
            n_batches += 1
            t_fetch = time.perf_counter()
        train_s = time.perf_counter() - t0
        auc = None
        if val_loader is not None:
            sc, lab = _predict(clf, val_loader, device)
            if len(set(lab.tolist())) == 2:
                auc = _score(sc, lab, val_video_ids)[0]
                if best_auc is None or auc > best_auc:
                    best_auc, best_epoch = auc, epoch
                    best_state = {k: v.detach().clone() for k, v in clf.state_dict().items()}
        if verbose:
            val_txt = f"{auc:.4f}" if auc is not None else "  n/a "
            print(f"[{tag}] epoch {epoch + 1}/{epochs}  loss {loss_sum / max(1, n_batches):.4f}  "
                  f"src-val AUC {val_txt}  train {train_s:.0f}s  data-wait {100 * wait / max(train_s, 1e-9):.0f}%  "
                  f"total {time.perf_counter() - t0:.0f}s", flush=True)
    if best_state is not None:
        clf.load_state_dict(best_state)
    return clf, best_epoch, best_auc


def run_phase0(
    *,
    seeds: Sequence[int] = (42,),
    input_size: tuple[int, int] = (128, 128),
    widths: tuple[int, int, int, int] = (16, 32, 64, 128),
    depths: tuple[int, int, int, int] = (1, 1, 2, 1),
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 3e-3,
    train_dir: Path | None = None,
    eval_dir: Path | None = None,
    datasets: tuple[object, object, object, list[str] | None, list[str] | None] | None = None,
    variants: Sequence[VariantSpec] | None = None,
    eval_ptq: bool = False,
    match_params: bool = False,
    val_fraction: float = 0.1,
    real_dirs: Sequence[str] = (),
    fake_dirs: Sequence[str] = (),
    num_workers: int = 0,
    margin: float = 0.015,
    save_dir: Path | None = None,
    verbose: bool = False,
) -> tuple[list[VariantResult], PhaseZeroVerdict | None]:
    """Train and evaluate the Phase 0 variants over several seeds and return the verdict.

    ``datasets`` may supply (train, source_val, eval, source_val_video_ids, eval_video_ids)
    directly (e.g. from flare.datasets); otherwise image folders or synthetic data are used.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed0 = int(seeds[0])
    val_ds = None
    val_vids: list[str] | None = None
    eval_vids: list[str] | None = None
    if datasets is not None:
        train_ds, val_ds, eval_ds, val_vids, eval_vids = datasets
    elif train_dir is not None and eval_dir is not None:
        train_ds, val_ds, eval_ds, val_vids, eval_vids = _load_imagefolder_datasets(
            train_dir, eval_dir, input_size, val_fraction=val_fraction, seed=seed0,
            real_dirs=real_dirs, fake_dirs=fake_dirs)
    else:
        train_ds, eval_ds = _make_synthetic_cross_domain_data(
            num_train=64, num_eval=32, input_size=input_size, seed=seed0)

    specs = list(variants) if variants is not None else build_five_way_variants(
        widths=widths, depths=depths, input_size=input_size)
    if match_params:
        specs = match_variant_params(specs)

    # pin_memory speeds host->GPU copies; persistent workers stop Windows from re-spawning the
    # worker processes (and re-importing torch) at the start of every epoch.
    loader_kw = dict(num_workers=num_workers, pin_memory=device.type == "cuda",
                     persistent_workers=num_workers > 0)
    eval_loader: DataLoader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False,  # type: ignore[arg-type]
                                         **loader_kw)
    val_loader: DataLoader | None = (DataLoader(val_ds, batch_size=batch_size, shuffle=False,  # type: ignore[arg-type]
                                                **loader_kw) if val_ds is not None else None)
    if verbose:
        n_val = len(val_ds) if val_ds is not None else 0  # type: ignore[arg-type]
        print(f"Phase 0: {len(specs)} variants x {len(seeds)} seeds on {device} | train {len(train_ds)} "  # type: ignore[arg-type]
              f"| source-val {n_val} | eval {len(eval_ds)} | {epochs} epochs", flush=True)

    results: list[VariantResult] = []
    per_seed_auc: dict[str, list[float]] = {s.name: [] for s in specs}
    seed_avg_scores: dict[str, np.ndarray] = {}
    eval_labels_final: np.ndarray | None = None

    for seed in seeds:
        for spec in specs:
            seed_everything(int(seed))
            gen = torch.Generator().manual_seed(int(seed))
            train_loader: DataLoader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  # type: ignore[arg-type]
                                                  generator=gen, **loader_kw)
            clf, best_epoch, val_auc = _train_variant(spec, train_loader, val_loader, val_vids,
                                                      epochs=epochs, lr=lr, device=device,
                                                      tag=f"{spec.name} seed {seed}", verbose=verbose)
            params = sum(p.numel() for p in clf.parameters())
            if save_dir is not None:  # train-form weights, loadable by linear/spectral probes
                save_dir.mkdir(parents=True, exist_ok=True)
                torch.save({"model": clf.state_dict(), "config": asdict(spec.config), "variant": spec.name,
                            "seed": int(seed)}, save_dir / f"{spec.name}_seed{seed}.pt")
            clf.eval()
            clf.backbone.switch_to_deploy(input_size=input_size)
            scores, labels = _predict(clf, eval_loader, device)
            fp32_auc, fp32_eer, fp32_acc, level = _score(scores, labels, eval_vids)

            sc_level, lab_level = scores, labels
            if level == "video":
                sc_level, lab_level, _ = video_level(scores, labels, eval_vids)  # type: ignore[arg-type]
            seed_avg_scores[spec.name] = seed_avg_scores.get(spec.name, 0) + sc_level / len(seeds)
            eval_labels_final = lab_level
            per_seed_auc[spec.name].append(fp32_auc)

            int8_nf_auc: float | None = None
            int8_zs_auc: float | None = None
            if eval_ptq:
                calib_batch = next(iter(train_loader))[0]
                ptq_nf = build_ptq_model(clf.cpu(), calib_batch.cpu(), zero_sum_fix=False)
                ptq_zs = build_ptq_model(clf.cpu(), calib_batch.cpu(), zero_sum_fix=True)
                s_nf, l_nf = _predict(ptq_nf, eval_loader, torch.device("cpu"))
                s_zs, l_zs = _predict(ptq_zs, eval_loader, torch.device("cpu"))
                int8_nf_auc = _score(s_nf, l_nf, eval_vids)[0]
                int8_zs_auc = _score(s_zs, l_zs, eval_vids)[0]

            results.append(VariantResult(
                name=spec.name, params=params, fp32_auc=fp32_auc, fp32_eer=fp32_eer, fp32_acc=fp32_acc,
                int8_no_fix_auc=int8_nf_auc, int8_zero_sum_auc=int8_zs_auc, seed=int(seed),
                widths=tuple(spec.config.widths), best_epoch=best_epoch, source_val_auc=val_auc, level=level))

    verdict = None
    names = {s.name for s in specs}
    if {"flare_hp_energy", "flare_hp_energy_softmax_lp", "repdw_conam", "flare_mean_contrast"} <= names:
        verdict = phase0_verdict(per_seed_auc, seed_avg_scores, eval_labels_final, margin=margin)  # type: ignore[arg-type]
    return results, verdict


def run_five_way_ablation(
    *,
    seed: int = 42,
    input_size: tuple[int, int] = (128, 128),
    widths: tuple[int, int, int, int] = (16, 32, 64, 128),
    depths: tuple[int, int, int, int] = (1, 1, 2, 1),
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 3e-3,
    train_dir: Path | None = None,
    eval_dir: Path | None = None,
    variants: Sequence[VariantSpec] | None = None,
    eval_ptq: bool = False,
) -> list[VariantResult]:
    """Single-seed entry point kept for backward compatibility; see run_phase0."""
    results, _ = run_phase0(seeds=(seed,), input_size=input_size, widths=widths, depths=depths,
                            epochs=epochs, batch_size=batch_size, lr=lr, train_dir=train_dir,
                            eval_dir=eval_dir, variants=variants, eval_ptq=eval_ptq)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 5-way operator micro-ablation runner.")
    parser.add_argument("--seed", type=int, default=None, help="run a single seed (ignored if --seeds is given)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="seeds for the verdict (default: 42 43 44; >= 2 required to pass)")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--train-dir", type=Path, default=None, help="FF++ c23 / SBI train folder (real/ and fake/).")
    parser.add_argument("--eval-dir", type=Path, default=None, help="Celeb-DF v2 zero-shot folder (real/ and fake/).")
    store = parser.add_argument_group("S-MSDT face store (instead of --train-dir/--eval-dir)")
    store.add_argument("--index", default=None, help="source index CSV, e.g. data/splits/index.csv")
    store.add_argument("--store", default=None, help="source store root, e.g. data/store")
    store.add_argument("--eval-index", default=None, help="target index CSV (Celeb-DF v2)")
    store.add_argument("--eval-store", default=None, help="target store root (default: --store)")
    store.add_argument("--train-methods", nargs="*", default=None, help="index 'method' values to train on")
    store.add_argument("--eval-methods", nargs="*", default=None, help="index 'method' values to evaluate on")
    store.add_argument("--eval-split", default="test")
    store.add_argument("--frames-per-video", type=int, default=8)
    store.add_argument("--sbi", type=float, default=0.0,
                       help="> 0: train on real videos only, self-blending each with this probability")
    parser.add_argument("--real-dirs", nargs="*", default=[], help="extra folder names meaning real")
    parser.add_argument("--fake-dirs", nargs="*", default=[], help="extra folder names meaning fake")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="source videos held out for epoch choice")
    parser.add_argument("--match-params", action=argparse.BooleanOptionalAction, default=True,
                        help="rescale widths so every variant matches the reference parameter count (default: on)")
    parser.add_argument("--margin", type=float, default=0.015, help="AGENT.md pass margin (AUC)")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--eval-ptq", action="store_true", help="Also measure INT8 PTQ AUC with/without fix.")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true", help="no per-epoch progress lines")
    parser.add_argument("--save-dir", type=Path, default=None, help="save each trained variant (train-form weights)")
    args = parser.parse_args()
    seeds = args.seeds or ([args.seed] if args.seed is not None else [42, 43, 44])

    datasets = None
    if args.index:
        from flare.datasets.store import phase0_datasets_from_store

        datasets = phase0_datasets_from_store(
            index=args.index, store=args.store, eval_index=args.eval_index or args.index,
            eval_store=args.eval_store or args.store, eval_split=args.eval_split,
            train_methods=args.train_methods, eval_methods=args.eval_methods,
            frames_per_video=args.frames_per_video, eval_frames_per_video=args.frames_per_video,
            size=args.size, sbi=args.sbi, seed=seeds[0])

    results, verdict = run_phase0(
        datasets=datasets,
        seeds=seeds,
        input_size=(args.size, args.size),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        train_dir=args.train_dir,
        eval_dir=args.eval_dir,
        eval_ptq=args.eval_ptq,
        match_params=args.match_params,
        val_fraction=args.val_fraction,
        real_dirs=args.real_dirs,
        fake_dirs=args.fake_dirs,
        num_workers=args.num_workers,
        margin=args.margin,
        save_dir=args.save_dir,
        verbose=not args.quiet,
    )

    print("=== Phase 0: 5-Way Operator Micro-Ablation ===")
    header = f"{'Variant':<30} {'Seed':>5} {'Params':>10} {'AUC':>8} {'EER':>8} {'Acc':>8} {'Level':>6}"
    if args.eval_ptq:
        header += f" {'INT8(nf)':>9} {'INT8(zs)':>9}"
    print(header)
    for r in results:
        row = (f"{r.name:<30} {r.seed!s:>5} {r.params:>10,} {r.fp32_auc:>8.4f} {r.fp32_eer:>8.4f} "
               f"{r.fp32_acc:>8.4f} {r.level:>6}")
        if args.eval_ptq:
            row += f" {r.int8_no_fix_auc or 0.0:>9.4f} {r.int8_zero_sum_auc or 0.0:>9.4f}"
        print(row)
    if verdict is not None:
        status = "PASS" if verdict.passed else "PIVOT"
        print(f"\nVerdict: {status}  best {verdict.best_candidate} vs {verdict.best_rival}: "
              f"dAUC = {verdict.diff_mean:+.4f} (95% CI {verdict.diff_ci[0]:+.4f}, {verdict.diff_ci[1]:+.4f}), "
              f"margin {verdict.margin}, seeds {verdict.seeds}. {verdict.note}")

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"results": [asdict(r) for r in results],
                   "verdict": asdict(verdict) if verdict is not None else None}
        args.output_json.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
