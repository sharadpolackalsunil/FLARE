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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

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
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels == 1)
    fp = np.cumsum(sorted_labels == 0)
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


def _load_imagefolder_datasets(
    train_dir: Path,
    eval_dir: Path,
    input_size: tuple[int, int],
) -> tuple[object, object]:
    from torchvision import datasets, transforms

    tfm = transforms.Compose(
        [
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return datasets.ImageFolder(str(train_dir), transform=tfm), datasets.ImageFolder(str(eval_dir), transform=tfm)


def _evaluate_classifier(
    model: nn.Module,
    loader: DataLoader[tuple[Tensor, Tensor]],
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_probs.append(probs)
            all_labels.append(yb.numpy())

    scores = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    auc = compute_roc_auc(scores, labels)
    eer = compute_eer(scores, labels)
    acc = float(((scores >= 0.5).astype(np.int64) == labels).mean())
    return auc, eer, acc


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
    """Train and evaluate the 5 Phase 0 operator variants on real or synthetic cross-domain crops."""
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if train_dir is not None and eval_dir is not None:
        train_ds, eval_ds = _load_imagefolder_datasets(train_dir, eval_dir, input_size)
    else:
        train_ds, eval_ds = _make_synthetic_cross_domain_data(
            num_train=64,
            num_eval=32,
            input_size=input_size,
            seed=seed,
        )

    train_loader: DataLoader[tuple[Tensor, Tensor]] = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True  # type: ignore[arg-type]
    )
    eval_loader: DataLoader[tuple[Tensor, Tensor]] = DataLoader(
        eval_ds, batch_size=batch_size, shuffle=False  # type: ignore[arg-type]
    )

    specs = list(variants) if variants is not None else build_five_way_variants(
        widths=widths,
        depths=depths,
        input_size=input_size,
    )
    results: list[VariantResult] = []

    for spec in specs:
        seed_everything(seed)
        backbone = FLAREBackbone(spec.config)
        clf = ForensicClassifier(backbone).to(device)
        params = sum(p.numel() for p in clf.parameters())
        opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)

        clf.train()
        for _ in range(epochs):
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(clf(xb), yb)
                loss.backward()
                opt.step()

        clf.eval()
        clf.backbone.switch_to_deploy(input_size=input_size)
        fp32_auc, fp32_eer, fp32_acc = _evaluate_classifier(clf, eval_loader, device)

        int8_nf_auc: float | None = None
        int8_zs_auc: float | None = None
        if eval_ptq:
            calib_batch, _ = next(iter(train_loader))
            ptq_nf = build_ptq_model(clf.cpu(), calib_batch.cpu(), zero_sum_fix=False)
            ptq_zs = build_ptq_model(clf.cpu(), calib_batch.cpu(), zero_sum_fix=True)
            int8_nf_auc, _, _ = _evaluate_classifier(ptq_nf, eval_loader, torch.device("cpu"))
            int8_zs_auc, _, _ = _evaluate_classifier(ptq_zs, eval_loader, torch.device("cpu"))

        results.append(
            VariantResult(
                name=spec.name,
                params=params,
                fp32_auc=fp32_auc,
                fp32_eer=fp32_eer,
                fp32_acc=fp32_acc,
                int8_no_fix_auc=int8_nf_auc,
                int8_zero_sum_auc=int8_zs_auc,
            )
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 5-way operator micro-ablation runner.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--train-dir", type=Path, default=None, help="FF++ c23 / SBI train ImageFolder.")
    parser.add_argument("--eval-dir", type=Path, default=None, help="Celeb-DF v2 zero-shot ImageFolder.")
    parser.add_argument("--eval-ptq", action="store_true", help="Also measure INT8 PTQ AUC with/without fix.")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    results = run_five_way_ablation(
        seed=args.seed,
        input_size=(args.size, args.size),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        train_dir=args.train_dir,
        eval_dir=args.eval_dir,
        eval_ptq=args.eval_ptq,
    )

    print("=== Phase 0: 5-Way Operator Micro-Ablation ===")
    header = f"{'Variant':<30} {'Params':>10} {'AUC':>8} {'EER':>8} {'Acc':>8}"
    if args.eval_ptq:
        header += f" {'INT8(nf)':>9} {'INT8(zs)':>9}"
    print(header)
    for r in results:
        row = f"{r.name:<30} {r.params:>10,} {r.fp32_auc:>8.4f} {r.fp32_eer:>8.4f} {r.fp32_acc:>8.4f}"
        if args.eval_ptq:
            row += f" {r.int8_no_fix_auc or 0.0:>9.4f} {r.int8_zero_sum_auc or 0.0:>9.4f}"
        print(row)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps([asdict(r) for r in results], indent=2))


if __name__ == "__main__":
    main()
