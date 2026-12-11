"""Frozen-feature linear probe: how much generator identity survives at each stage (AGENT.md Suite 1).

For each stage P2-P5 of a frozen backbone, every image is summarised by per-channel mean
and mean absolute value (the latter keeps zero-mean, high-frequency evidence that plain
average pooling cancels). A multinomial logistic regression is fitted on training videos
and scored on held-out videos. If FLARE keeps forensic traces through depth, its P4/P5
probe accuracy should stay above the baselines'.

    python -m flare.analysis.linear_probe --backbone flare --ckpt runs/flare.pt \
        --index data/splits/index.csv --store data/store --split test --seed 42

Videos (not frames) are split between probe-train and probe-test, so a probe cannot
score well by recognising the same video twice.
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
from torch.utils.data import DataLoader

from flare.analysis.ablation_protocol import split_by_video
from flare.utils import seed_everything

STAGES = ("P2", "P3", "P4", "P5")


@dataclass
class ProbeResult:
    stage: str
    dim: int
    train_acc: float
    test_acc: float
    test_balanced_acc: float
    chance: float
    n_train: int
    n_test: int
    n_classes: int


def stage_features(feat: Tensor) -> Tensor:
    """(B, C, H, W) -> (B, 2C): per-channel mean and mean |x|."""
    return torch.cat([feat.mean(dim=(-2, -1)), feat.abs().mean(dim=(-2, -1))], dim=1)


@torch.no_grad()
def extract_features(backbone: nn.Module, loader: DataLoader, device: torch.device) -> tuple[list[np.ndarray], np.ndarray]:  # type: ignore[type-arg]
    backbone.eval().to(device)
    feats: list[list[np.ndarray]] = [[] for _ in STAGES]
    ys: list[np.ndarray] = []
    for batch in loader:
        x, y = batch[0], batch[1]
        outs = backbone(x.to(device))
        if len(outs) != 4:
            raise ValueError(f"backbone must return (P2, P3, P4, P5), got {len(outs)} outputs")
        for i, f in enumerate(outs):
            feats[i].append(stage_features(f.float()).cpu().numpy())
        ys.append(np.asarray(y))
    return [np.concatenate(f) for f in feats], np.concatenate(ys).astype(np.int64)


def fit_softmax_probe(x: np.ndarray, y: np.ndarray, n_classes: int, *, l2: float = 1e-3,
                      steps: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """L2-regularised multinomial logistic regression (full-batch LBFGS on standardised x).

    Returns (W, b, mean, std) so predictions are argmax(((x - mean) / std) @ W + b).
    """
    torch.manual_seed(seed)
    mu = x.mean(0)
    sd = x.std(0) + 1e-6
    xt = torch.from_numpy(((x - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y)
    lin = nn.Linear(xt.shape[1], n_classes)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    opt = torch.optim.LBFGS(lin.parameters(), lr=1.0, max_iter=steps, line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        opt.zero_grad()
        loss = F.cross_entropy(lin(xt), yt) + l2 * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return lin.weight.detach().numpy().T, lin.bias.detach().numpy(), mu, sd


def predict_probe(x: np.ndarray, W: np.ndarray, b: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.argmax(((x - mu) / sd) @ W + b, axis=1)


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    classes = np.unique(y)
    return float(np.mean([np.mean(pred[y == c] == c) for c in classes]))


def run_probe(backbone: nn.Module, dataset: object, video_ids: Sequence[str], *, test_fraction: float = 0.3,
              batch_size: int = 32, seed: int = 42, l2: float = 1e-3, num_workers: int = 0,
              device: torch.device | None = None) -> list[ProbeResult]:
    """Fit and score one probe per stage; ``dataset`` yields (image, class index)."""
    seed_everything(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)  # type: ignore[arg-type]
    feats, y = extract_features(backbone, loader, device)
    tr, te = split_by_video(list(video_ids), test_fraction, seed)
    n_classes = int(y.max()) + 1
    if len(np.unique(y[tr])) < n_classes:
        raise ValueError("probe-train split misses a class; use more videos or a smaller test fraction")
    chance = float(np.max(np.bincount(y[te], minlength=n_classes)) / len(te))
    results = []
    for name, x in zip(STAGES, feats):
        W, b, mu, sd = fit_softmax_probe(x[tr], y[tr], n_classes, l2=l2, seed=seed)
        p_tr = predict_probe(x[tr], W, b, mu, sd)
        p_te = predict_probe(x[te], W, b, mu, sd)
        results.append(ProbeResult(name, int(x.shape[1]), float(np.mean(p_tr == y[tr])), float(np.mean(p_te == y[te])),
                                   balanced_accuracy(y[te], p_te), chance, int(len(tr)), int(len(te)), n_classes))
    return results


def build_backbone(name: str, size: int, ckpt: str | None = None) -> nn.Module:
    """Backbone by name; with ``ckpt`` from micro_ablation --save-dir, the saved config is used."""
    state = torch.load(ckpt, map_location="cpu") if ckpt else None
    if name == "flare":
        from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig
        if isinstance(state, dict) and "config" in state:
            cfg = dict(state["config"])
            for k in ("widths", "depths", "input_size"):
                if cfg.get(k) is not None:
                    cfg[k] = tuple(cfg[k])
            cfg["input_size"] = (size, size)
            model: nn.Module = FLAREBackbone(FLAREBackboneConfig(**cfg))
        else:
            model = FLAREBackbone(FLAREBackboneConfig(input_size=(size, size)))
    else:
        from flare.baselines.wrappers import build_baseline_backbone
        model = build_baseline_backbone(name)  # type: ignore[arg-type]
    if state is not None:
        state = state.get("backbone", state.get("model", state)) if isinstance(state, dict) else state
        # accept classifier checkpoints whose keys start with "backbone."
        if any(k.startswith("backbone.") for k in state):
            state = {k[len("backbone."):]: v for k, v in state.items() if k.startswith("backbone.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"checkpoint is missing {len(missing)} backbone tensors, e.g. {missing[:3]}")
    return model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--backbone", default="flare", choices=["flare", "yolov8n", "mobilevitv2", "edgenext", "mkfanet"])
    p.add_argument("--ckpt", default=None, help="trained weights (a frozen random backbone is also informative)")
    p.add_argument("--index", required=True)
    p.add_argument("--store", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--methods", nargs="*", default=None, help="generators to include (index 'method' values)")
    p.add_argument("--frames-per-video", type=int, default=4)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--test-fraction", type=float, default=0.3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", type=Path, default=None)
    a = p.parse_args()

    from flare.datasets.store import StoreFrameDataset

    ds = StoreFrameDataset(a.index, a.store, a.split, methods=a.methods, frames_per_video=a.frames_per_video,
                           size=a.size, train=False, target="method", seed=a.seed)
    model = build_backbone(a.backbone, a.size, a.ckpt)
    res = run_probe(model, ds, ds.video_ids, test_fraction=a.test_fraction, batch_size=a.batch_size,
                    seed=a.seed, num_workers=a.num_workers)
    print(f"Generators: {ds.classes}")
    print(f"{'Stage':<6}{'dim':>6}{'train':>8}{'test':>8}{'bal.acc':>9}{'chance':>8}")
    for r in res:
        print(f"{r.stage:<6}{r.dim:>6}{r.train_acc:>8.3f}{r.test_acc:>8.3f}{r.test_balanced_acc:>9.3f}{r.chance:>8.3f}")
    if a.output_json:
        a.output_json.parent.mkdir(parents=True, exist_ok=True)
        a.output_json.write_text(json.dumps({"backbone": a.backbone, "ckpt": a.ckpt, "classes": ds.classes,
                                             "stages": [asdict(r) for r in res]}, indent=2))


if __name__ == "__main__":
    main()
