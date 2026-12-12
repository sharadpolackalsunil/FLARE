"""Protocol pieces for the Phase 0 micro-ablation (AGENT.md, Days 4-6).

The kill-test compares five operator variants by zero-shot cross-dataset AUC. Its
verdict decides whether the rest of the project is built, so the protocol must not be
able to produce a wrong answer quietly. This module provides:

* explicit real/fake labelling of image folders (real = 0, fake = 1), refusing folder
  names it cannot classify. ``torchvision.datasets.ImageFolder`` assigns labels
  alphabetically, so a train set with folders ``fake/real`` and an eval set with
  ``Celeb-real/Celeb-synthesis`` would get opposite label conventions and an inverted AUC;
* video ids parsed from file names, for a source validation split that keeps every
  video on one side and for video-level AUC;
* parameter matching, so a variant cannot win by being larger;
* the pass/pivot verdict of AGENT.md with a paired bootstrap interval.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

# Folder-name aliases, compared case-insensitively after stripping "0_"/"1_" prefixes.
REAL_ALIASES = {
    "real", "reals", "original", "original_sequences", "pristine", "genuine", "live",
    "celeb-real", "youtube-real", "real_videos", "realvideo-realaudio",
}
FAKE_ALIASES = {
    "fake", "fakes", "manipulated", "manipulated_sequences", "synthesis", "deepfake",
    "deepfakes", "celeb-synthesis", "fake_videos", "sbi",
    "faceswap", "face2face", "neuraltextures", "faceshifter",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def label_for_folder(name: str, real_dirs: Sequence[str] = (), fake_dirs: Sequence[str] = ()) -> int:
    """0 for real, 1 for fake; raises ValueError for names it cannot classify."""
    key = name.strip().lower()
    if name in real_dirs or key in {d.lower() for d in real_dirs}:
        return 0
    if name in fake_dirs or key in {d.lower() for d in fake_dirs}:
        return 1
    key = re.sub(r"^[01][_-]", "", key)
    if key in REAL_ALIASES:
        return 0
    if key in FAKE_ALIASES:
        return 1
    raise ValueError(
        f"Cannot tell whether folder {name!r} holds real or fake images. "
        "Rename it (e.g. 'real'/'fake') or pass --real-dirs/--fake-dirs explicitly."
    )


_FRAME_SUFFIX = re.compile(r"[_-](?:f|frame)?\d+$", re.IGNORECASE)


def video_id_from_path(path: str | Path, root: str | Path) -> str:
    """Group frames by video.

    Supported layouts (relative to the class folder):
      ``<video>/<frame>.png``            -> video = the sub-folder
      ``<video>_<frameNo>.png``          -> video = the stem without the frame suffix
      ``<video>_frame<k>.png``           -> same
    Falls back to the file stem (one "video" per image) when no pattern applies.
    """
    rel = Path(os.path.relpath(path, root))
    parts = rel.parts
    if len(parts) >= 3:  # class/<video>/<frame>
        return f"{parts[0]}/{'/'.join(parts[1:-1])}"
    stem = rel.stem
    vid = _FRAME_SUFFIX.sub("", stem)
    return f"{parts[0]}/{vid}" if len(parts) >= 2 else vid


@dataclass
class LabeledSample:
    path: str
    label: int
    video_id: str


def scan_labeled_folder(root: str | Path, real_dirs: Sequence[str] = (),
                        fake_dirs: Sequence[str] = ()) -> list[LabeledSample]:
    """All images under ``root/<class folder>/...`` with explicit labels and video ids."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory")
    samples: list[LabeledSample] = []
    classes = sorted(p for p in root.iterdir() if p.is_dir())
    if not classes:
        raise ValueError(f"{root} has no class sub-folders")
    for cdir in classes:
        label = label_for_folder(cdir.name, real_dirs, fake_dirs)
        for dirpath, _, files in os.walk(cdir):
            for fn in sorted(files):
                if Path(fn).suffix.lower() in IMAGE_EXTENSIONS:
                    p = os.path.join(dirpath, fn)
                    samples.append(LabeledSample(p, label, video_id_from_path(p, root)))
    labels = {s.label for s in samples}
    if labels != {0, 1}:
        raise ValueError(f"{root} must contain both real and fake images, found labels {sorted(labels)}")
    return samples


def split_by_video(video_ids: Sequence[str], val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Index arrays (train, val) with every video entirely on one side."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1)")
    vids = np.asarray(video_ids)
    uniq = np.unique(vids)
    if len(uniq) < 2:
        raise ValueError("need at least two videos to make a validation split")
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(val_fraction * len(uniq))))
    val_vids = set(rng.choice(uniq, size=n_val, replace=False).tolist())
    is_val = np.array([v in val_vids for v in vids])
    return np.where(~is_val)[0], np.where(is_val)[0]


def video_level(scores: np.ndarray, labels: np.ndarray, video_ids: Sequence[str]):
    """Mean score per video; the label must be constant within a video."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, int)
    vids = np.asarray(video_ids)
    uniq, inv = np.unique(vids, return_inverse=True)
    sums = np.bincount(inv, weights=scores)
    counts = np.bincount(inv)
    lab_min = np.full(len(uniq), 2)
    lab_max = np.full(len(uniq), -1)
    np.minimum.at(lab_min, inv, labels)
    np.maximum.at(lab_max, inv, labels)
    if np.any(lab_min != lab_max):
        bad = uniq[lab_min != lab_max][:3]
        raise ValueError(f"videos with mixed labels (check video-id parsing): {bad.tolist()}")
    return sums / counts, lab_min, uniq


# ---------------------------------------------------------------------------
# Parameter matching
# ---------------------------------------------------------------------------

def scale_widths(widths: Sequence[int], factor: float, multiple: int = 8) -> tuple[int, int, int, int]:
    return tuple(max(multiple, int(round(w * factor / multiple)) * multiple) for w in widths)  # type: ignore[return-value]


def match_widths(count_params: Callable[[tuple[int, int, int, int]], int], widths: Sequence[int],
                 target: int, multiple: int = 8, tol: float = 0.05,
                 factors: Sequence[float] | None = None) -> tuple[tuple[int, int, int, int], int]:
    """Width set (multiples of ``multiple``) whose parameter count is closest to ``target``."""
    factors = factors or [round(0.5 + 0.0125 * i, 4) for i in range(121)]  # 0.5x .. 2.0x
    best: tuple[tuple[int, int, int, int], int] | None = None
    seen: set[tuple[int, ...]] = set()
    for f in factors:
        w = scale_widths(widths, f, multiple)
        if w in seen:
            continue
        seen.add(w)
        n = count_params(w)
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (w, n)
        if abs(n - target) / target <= tol / 4:
            break
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# Verdict
# ---------------------------------------------------------------------------

@dataclass
class PhaseZeroVerdict:
    candidates: tuple[str, ...]
    rivals: tuple[str, ...]
    margin: float
    best_candidate: str
    best_rival: str
    mean_auc: dict[str, float]
    sd_auc: dict[str, float]
    diff_mean: float
    diff_ci: tuple[float, float]
    seeds: int
    passed: bool
    note: str = ""
    per_seed: dict[str, list[float]] = field(default_factory=dict)


def fast_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Vectorised Mann-Whitney AUC with average ranks for ties (equals compute_roc_auc)."""
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    uniq, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    avg_rank = first + (counts + 1) / 2.0
    ranks = avg_rank[inv]
    n_pos = int((y == 1).sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both classes are required to compute ROC-AUC.")
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


_auc = fast_auc


def phase0_verdict(per_seed_auc: dict[str, list[float]], eval_scores: dict[str, np.ndarray],
                   eval_labels: np.ndarray, *, candidates=("flare_hp_energy", "flare_hp_energy_softmax_lp"),
                   rivals=("repdw_conam", "flare_mean_contrast"), margin: float = 0.015,
                   n_boot: int = 2000, seed: int = 0) -> PhaseZeroVerdict:
    """AGENT.md Days 4-6 criterion: variant (4) or (5) beats (2) and (3) by >= margin AUC.

    The best candidate and the best rival are chosen by mean AUC over seeds. The verdict
    passes when the mean difference is >= margin AND the 95% paired bootstrap interval of
    the difference (eval items resampled; seed-averaged scores) excludes 0. One seed or a
    gap below the margin is reported as not passed, never as passed.
    """
    mean = {k: float(np.mean(v)) for k, v in per_seed_auc.items()}
    sd = {k: float(np.std(v, ddof=1)) if len(v) > 1 else float("nan") for k, v in per_seed_auc.items()}
    best_c = max(candidates, key=lambda k: mean[k])
    best_r = max(rivals, key=lambda k: mean[k])
    diff = mean[best_c] - mean[best_r]

    rng = np.random.default_rng(seed)
    y = np.asarray(eval_labels, int)
    a, b = np.asarray(eval_scores[best_c], float), np.asarray(eval_scores[best_r], float)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        diffs.append(_auc(a[idx], y[idx]) - _auc(b[idx], y[idx]))
    lo, hi = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))

    n_seeds = min(len(v) for v in per_seed_auc.values())
    passed = bool(diff >= margin and lo > 0 and n_seeds >= 2)
    note = ""
    if n_seeds < 2:
        note = "fewer than 2 seeds: verdict cannot pass"
    elif diff < margin:
        note = f"gap {diff:.4f} below margin {margin:.3f}: gate is not carrying its weight (pivot)"
    elif lo <= 0:
        note = "gap above margin but its 95% interval includes 0"
    return PhaseZeroVerdict(tuple(candidates), tuple(rivals), margin, best_c, best_r, mean, sd, diff,
                            (lo, hi), n_seeds, passed, note, {k: list(map(float, v)) for k, v in per_seed_auc.items()})


def with_widths(config, widths):
    return replace(config, widths=tuple(widths))
