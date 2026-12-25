"""Frame datasets read directly from the S-MSDT face store.

The S-MSDT repository already holds aligned 256 px face crops for FF++, Celeb-DF, DFD
and FakeAVCeleb (``smsdt.preprocess.build_store``):

    <store_root>/<video_id>/frames.npy   (N, H, W, 3) uint8 RGB face crops
    <store_root>/<video_id>/fidx.npy     (N,) source frame numbers
    <store_root>/<video_id>/lmk106.npy   (N, 106, 2) landmarks in crop coordinates (optional)

and an index CSV with ``video_id, split, label, method, target_id, ...``. Reading it here
means FLARE trains and evaluates on exactly the same faces and splits as the TMLR study.

``StoreFrameDataset`` returns ``(image, label)`` pairs (and exposes ``video_ids``) so it
plugs into ``flare.analysis.micro_ablation.run_phase0``.
"""

from __future__ import annotations

import csv
import os
import random
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from flare.datasets.augment import ForensicAugment
from flare.datasets.sbi import sbi_frame

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class VideoEntry:
    video_id: str
    label: int
    method: str
    identity: str
    n_frames: int


def read_index(index_csv: str, split: str, methods: Sequence[str] | None = None,
               labels: Sequence[int] | None = None) -> list[dict]:
    with open(index_csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    if methods:
        rows = [r for r in rows if r.get("method") in set(methods)]
    if labels is not None:
        rows = [r for r in rows if int(float(r["label"])) in set(labels)]
    return rows


def draw_item_rng(seed: int, i: int) -> random.Random:
    """Fresh RNG for one training item: different on every access, reproducible for a fixed seed.

    It draws from torch's global generator instead of reading ``torch.initial_seed()``: that value
    never changes in the main process (num_workers=0) or in persistent workers, so every epoch
    would repeat the same frames, SBI fakes and augmentations.
    """
    draw = int(torch.randint(0, 2**62, (1,)).item())
    return random.Random((draw * 1_000_003 + seed * 7919 + i) % (2**63))


def to_tensor(img_u8: np.ndarray, size: int) -> Tensor:
    if img_u8.shape[0] != size or img_u8.shape[1] != size:
        img_u8 = cv2.resize(img_u8, (size, size), interpolation=cv2.INTER_AREA)
    x = (img_u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class StoreFrameDataset(Dataset):  # type: ignore[type-arg]
    """``frames_per_video`` frames per video from the S-MSDT store.

    Each video is split into ``frames_per_video`` equal segments. Training (``train=True``)
    draws a random frame inside each segment on every access and applies the forensic
    augmentations; evaluation takes each segment's middle frame, so the eval set is fixed.

    With ``sbi > 0`` (training only), a real frame becomes a self-blended fake (label 1)
    with that probability. Use ``labels=[0]`` together with ``sbi=0.5`` for pure-SBI
    training as in the SBI paper.
    """

    def __init__(self, index_csv: str, store_root: str, split: str, *, methods: Sequence[str] | None = None,
                 labels: Sequence[int] | None = None, frames_per_video: int = 8, size: int = 224,
                 train: bool = False, augment: ForensicAugment | None = None, sbi: float = 0.0,
                 seed: int = 0, max_missing_fraction: float = 0.05, target: str = "label") -> None:
        if target not in ("label", "method"):
            raise ValueError("target must be 'label' or 'method'")
        self.target = target
        self.root = store_root
        self.size = size
        self.train = train
        self.augment = augment if augment is not None else (ForensicAugment() if train else None)
        self.sbi = sbi if train else 0.0
        self.k = frames_per_video
        self.seed = seed
        self.rng = random.Random(seed)

        rows = read_index(index_csv, split, methods, labels)
        if not rows:
            raise ValueError(f"no rows in {index_csv} for split={split!r} methods={methods} labels={labels}")
        self.videos: list[VideoEntry] = []
        missing = []
        for r in rows:
            vdir = os.path.join(store_root, r["video_id"])
            fpath = os.path.join(vdir, "frames.npy")
            if not os.path.exists(fpath):
                missing.append(r["video_id"])
                continue
            n = int(np.load(fpath, mmap_mode="r").shape[0])
            if n == 0:
                missing.append(r["video_id"])
                continue
            self.videos.append(VideoEntry(r["video_id"], int(float(r["label"])), r.get("method", ""),
                                          r.get("target_id") or r["video_id"], n))
        frac = len(missing) / len(rows)
        if frac > max_missing_fraction:
            raise FileNotFoundError(
                f"{len(missing)}/{len(rows)} videos have no frames under {store_root} "
                f"(e.g. {missing[:3]}); check --store. Allowed missing fraction: {max_missing_fraction}")
        self.missing = missing
        if self.sbi > 0:
            self._check_landmarks()
        self.items = [(vi, s) for vi in range(len(self.videos)) for s in range(self.k)]
        # Generator classes for target="method" (e.g. youtube, Deepfakes, Face2Face, ...)
        self.classes = sorted({v.method for v in self.videos})
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self._frames_cache: dict[str, np.ndarray] = {}

    def _check_landmarks(self) -> None:
        real = [v for v in self.videos if v.label == 0]
        if not real:
            raise ValueError("SBI needs real videos in the training split")
        missing = [v.video_id for v in real
                   if not os.path.exists(os.path.join(self.root, v.video_id, "lmk106.npy"))]
        if missing:
            raise FileNotFoundError(f"SBI needs lmk106.npy landmarks; missing for {len(missing)}/{len(real)} "
                                    f"real videos, e.g. {missing[:3]}")

    # -- helpers -------------------------------------------------------------------
    @property
    def video_ids(self) -> list[str]:
        """Video id of every item, in item order (for video-level AUC)."""
        return [self.videos[vi].video_id for vi, _ in self.items]

    @property
    def labels(self) -> list[int]:
        return [self.videos[vi].label for vi, _ in self.items]

    @property
    def targets(self) -> list[int]:
        """What __getitem__ returns as y: real/fake label, or generator class index."""
        if self.target == "label":
            return self.labels
        return [self.class_to_idx[self.videos[vi].method] for vi, _ in self.items]

    def _item_rng(self, i: int) -> random.Random:
        """Per-access RNG, so augmentation/SBI draws differ between workers and between epochs."""
        return draw_item_rng(self.seed, i)

    def _frame_index(self, v: VideoEntry, slot: int, rng: random.Random) -> int:
        lo = (slot * v.n_frames) // self.k
        hi = max(lo + 1, ((slot + 1) * v.n_frames) // self.k)
        if self.train:
            return rng.randrange(lo, hi)
        return min(hi - 1, (lo + hi) // 2)

    def _frames(self, vid: str) -> np.ndarray:
        arr = self._frames_cache.get(vid)
        if arr is None:
            arr = np.load(os.path.join(self.root, vid, "frames.npy"), mmap_mode="r")
            self._frames_cache[vid] = arr
        return arr

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[Tensor, int]:
        vi, slot = self.items[i]
        v = self.videos[vi]
        rng = self._item_rng(i) if self.train else self.rng
        t = self._frame_index(v, slot, rng)
        img = np.array(self._frames(v.video_id)[t])
        label = v.label
        if self.sbi > 0 and label == 0 and rng.random() < self.sbi:
            lmk = np.load(os.path.join(self.root, v.video_id, "lmk106.npy"), mmap_mode="r")[t]
            img, _ = sbi_frame(img, np.asarray(lmk), rng=rng)
            label = 1
        if self.augment is not None:
            img = self.augment(img, rng)
        y = label if self.target == "label" else self.class_to_idx[v.method]
        return to_tensor(img, self.size), y


def phase0_datasets_from_store(*, index: str, store: str, eval_index: str, eval_store: str,
                               train_split: str = "train", val_split: str = "val", eval_split: str = "test",
                               train_methods: Sequence[str] | None = None,
                               eval_methods: Sequence[str] | None = None, frames_per_video: int = 8,
                               eval_frames_per_video: int = 8, size: int = 224, sbi: float = 0.0,
                               seed: int = 0):
    """(train, source_val, eval, source_val_video_ids, eval_video_ids) for run_phase0.

    Source validation is the store's own ``val`` split (identity-disjoint in S-MSDT), used
    only to choose the epoch. With ``sbi > 0`` the training set uses real videos only and
    makes its fakes by self-blending (pure-SBI training).
    """
    labels = [0] if sbi > 0 else None
    train = StoreFrameDataset(index, store, train_split, methods=train_methods, labels=labels,
                              frames_per_video=frames_per_video, size=size, train=True, sbi=sbi, seed=seed)
    val = StoreFrameDataset(index, store, val_split, methods=train_methods,
                            frames_per_video=eval_frames_per_video, size=size, train=False, seed=seed)
    ev = StoreFrameDataset(eval_index, eval_store, eval_split, methods=eval_methods,
                           frames_per_video=eval_frames_per_video, size=size, train=False, seed=seed)
    return train, val, ev, val.video_ids, ev.video_ids
