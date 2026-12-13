"""flare.datasets: S-MSDT store reader, frame SBI, augmentations."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from flare.datasets.augment import ForensicAugment
from flare.datasets.sbi import hull_mask, mask_to_targets, sbi_frame
from flare.datasets.store import StoreFrameDataset, phase0_datasets_from_store


def _face_landmarks(n=106, size=64, r=20.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([size / 2 + r * np.cos(a), size / 2 + 1.2 * r * np.sin(a)], 1).astype(np.float32)


def make_store(root: Path, rows: list[tuple[str, str, int, str]], n_frames=10, size=64, lmk=True):
    """rows: (video_id, split, label, method)."""
    rng = np.random.default_rng(0)
    for vid, _, _, _ in rows:
        d = root / "store" / vid
        d.mkdir(parents=True)
        frames = rng.integers(60, 200, size=(n_frames, size, size, 3), dtype=np.uint8)
        frames[:, :, :, 0] = np.arange(n_frames)[:, None, None]  # frame number in red channel
        np.save(d / "frames.npy", frames)
        np.save(d / "fidx.npy", np.arange(n_frames))
        if lmk:
            np.save(d / "lmk106.npy", np.repeat(_face_landmarks(size=size)[None], n_frames, 0))
    idx = root / "index.csv"
    with open(idx, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "split", "label", "method", "target_id", "source_id", "path"])
        for vid, split, label, method in rows:
            w.writerow([vid, split, label, method, vid.split("_")[0], "", ""])
    return str(idx), str(root / "store")


ROWS = ([(f"r{i}_v", "train", 0, "youtube") for i in range(4)] + [(f"f{i}_v", "train", 1, "Deepfakes") for i in range(4)]
        + [(f"rv{i}_v", "val", 0, "youtube") for i in range(2)] + [(f"fv{i}_v", "val", 1, "Deepfakes") for i in range(2)]
        + [(f"rt{i}_v", "test", 0, "Celeb-real") for i in range(3)] + [(f"ft{i}_v", "test", 1, "Celeb-synthesis") for i in range(3)])


def test_eval_frames_are_fixed_and_spread(tmp_path):
    idx, store = make_store(tmp_path, ROWS)
    ds = StoreFrameDataset(idx, store, "test", frames_per_video=4, size=32)
    assert len(ds) == 6 * 4 and ds.video_ids[:4] == ["rt0_v"] * 4
    from flare.datasets.store import IMAGENET_MEAN, IMAGENET_STD
    reds = []
    for i in range(4):
        x, y = ds[i]
        assert x.shape == (3, 32, 32) and y == 0
        reds.append(round(float(x[0, 0, 0] * IMAGENET_STD[0] + IMAGENET_MEAN[0]) * 255))
    assert reds == [1, 3, 6, 8]                                      # middle frame of each segment
    assert torch.equal(ds[0][0], ds[0][0])                           # deterministic


def test_methods_labels_and_missing(tmp_path):
    idx, store = make_store(tmp_path, ROWS)
    assert set(StoreFrameDataset(idx, store, "train", methods=["youtube"]).labels) == {0}
    assert set(StoreFrameDataset(idx, store, "train", labels=[1]).labels) == {1}
    (Path(store) / "f0_v" / "frames.npy").unlink()
    with pytest.raises(FileNotFoundError, match="check --store"):
        StoreFrameDataset(idx, store, "train")
    ds = StoreFrameDataset(idx, store, "train", max_missing_fraction=0.2)
    assert ds.missing == ["f0_v"]


def test_sbi_training_turns_reals_into_fakes(tmp_path):
    idx, store = make_store(tmp_path, ROWS)
    ds = StoreFrameDataset(idx, store, "train", labels=[0], sbi=1.0, train=True, size=64,
                           augment=ForensicAugment(p_flip=0, p_jpeg=0, p_resize=0, p_blur=0, p_noise=0))
    assert all(ds[i][1] == 1 for i in range(len(ds)))
    with pytest.raises(FileNotFoundError, match="lmk106"):
        idx2, store2 = make_store(tmp_path / "nolmk", ROWS, lmk=False)
        StoreFrameDataset(idx2, store2, "train", labels=[0], sbi=0.5, train=True)


def test_sbi_frame_changes_only_inside_mask_and_targets():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    lmk = _face_landmarks()
    fake, m = sbi_frame(img, lmk, rng=random.Random(0))
    outside = m < 1e-6
    diff = np.abs(fake.astype(int) - img.astype(int))
    assert diff[outside].max() <= 1 and diff[m > 0.1].mean() > 1 and m.max() > 0.2
    box, binary, boundary = mask_to_targets(m)
    assert box is not None and box[0] < 32 < box[2] and binary.max() == 1
    assert boundary.max() <= 1.0 + 1e-6 and hull_mask(lmk, 64, 64).sum() > 0


def test_augment_keeps_shape_and_flips_mask():
    img = np.zeros((32, 32, 3), np.uint8)
    img[:, :4] = 255
    m = np.zeros((32, 32), np.float32)
    m[:, :4] = 1
    aug = ForensicAugment(p_flip=1.0, p_jpeg=1.0, p_resize=1.0, p_blur=1.0, p_noise=1.0)
    out, m2 = aug(img, random.Random(0), mask=m)
    assert out.shape == img.shape and out.dtype == np.uint8 and m2[:, -1].all()


def test_phase0_runs_from_store(tmp_path):
    from flare.analysis.micro_ablation import run_phase0
    idx, store = make_store(tmp_path, ROWS, size=64)
    data = phase0_datasets_from_store(index=idx, store=store, eval_index=idx, eval_store=store,
                                      frames_per_video=2, eval_frames_per_video=2, size=64)
    assert data[2].video_ids == data[4]
    results, verdict = run_phase0(datasets=data, seeds=(1, 2), input_size=(64, 64),
                                  widths=(16, 32, 64, 128), depths=(1, 1, 1, 1), epochs=1, batch_size=8)
    assert {r.level for r in results} == {"video"} and verdict is not None
    assert all(r.best_epoch == 0 for r in results)                   # epoch chosen on source val
