"""Full SBI recipe, paired scenes and the train_det data flags (AUC plan, step B)."""
from __future__ import annotations

import random

import numpy as np
import pytest

from flare.datasets.sbi import sample_params_full, sbi_frame
from flare.det.datasets import SBISceneDataset
from tests.test_datasets import ROWS, make_store


def _face():
    rng = np.random.default_rng(0)
    img = (rng.random((128, 128, 3)) * 255).astype(np.uint8)
    t = np.linspace(0, 2 * np.pi, 106, endpoint=False)
    lmk = np.stack([64 + 35 * np.cos(t), 64 + 45 * np.sin(t)], 1).astype(np.float32)
    return img, lmk


def test_full_recipe_is_deterministic_and_valid():
    img, lmk = _face()
    a, ma = sbi_frame(img, lmk, rng=random.Random(3), recipe="full")
    b, mb = sbi_frame(img, lmk, rng=random.Random(3), recipe="full")
    assert np.array_equal(a, b) and np.array_equal(ma, mb)
    assert a.dtype == np.uint8 and a.shape == img.shape
    assert ma.min() >= 0.0 and ma.max() <= 1.0 and ma.max() > 0.2


def test_full_recipe_changes_source_or_target():
    """Colour/frequency changes go to the source (outside the mask stays put) or the target."""
    img, lmk = _face()
    seen = set()
    for s in range(40):
        p = sample_params_full(128, random.Random(s))
        fake, m = sbi_frame(img, lmk, params=p)
        outside = np.abs(fake.astype(np.float32) - img)[m < 1e-3].mean()
        if p["on_target"] and (p["rgb"] != (0, 0, 0)):
            assert outside > 1.0
            seen.add("target")
        elif not p["on_target"]:
            assert outside < 0.5
            seen.add("source")
    assert seen == {"source", "target"}


def test_simple_recipe_unchanged_and_bad_recipe_rejected():
    img, lmk = _face()
    a, ma = sbi_frame(img, lmk, rng=random.Random(5))
    b, mb = sbi_frame(img, lmk, rng=random.Random(5), recipe="simple")
    assert np.array_equal(a, b) and np.array_equal(ma, mb)
    with pytest.raises(ValueError, match="recipe"):
        sbi_frame(img, lmk, rng=random.Random(5), recipe="fancy")


def test_paired_scene_reuses_one_face_real_and_fake(tmp_path):
    idx, store = make_store(tmp_path, ROWS, size=96)
    ds = SBISceneDataset(idx, store, "train", size=256, max_faces=2, face_scale=(0.25, 0.3), length=10,
                         sbi_recipe="full", p_pair=1.0, classes=("real", "fake"), seed=1)
    calls = []
    orig = ds._face
    ds._face = lambda rng: calls.append(1) or orig(rng)
    n_pairs = 0
    for i in range(len(ds)):
        calls.clear()
        _, t = ds[i]
        labels = sorted(t["labels"].tolist())
        if labels == [0, 1]:  # both faces placed: one background draw + one shared face
            n_pairs += 1
            assert len(calls) == 2
    assert n_pairs > 0


def test_scene_rejects_bad_settings(tmp_path):
    idx, store = make_store(tmp_path, ROWS, size=64)
    with pytest.raises(ValueError, match="recipe"):
        SBISceneDataset(idx, store, "train", size=128, sbi_recipe="fancy")
    with pytest.raises(ValueError, match="face_scale"):
        SBISceneDataset(idx, store, "train", size=128, face_scale=(0.6, 0.3))


def test_train_det_data_flags(tmp_path):
    from flare.det.train_det import main as train_main

    idx, store = make_store(tmp_path, ROWS, size=96)
    res = train_main(["--data", "sbi_scenes", "--index", idx, "--store", store, "--size", "128",
                      "--widths", "16", "32", "64", "128", "--depths", "1", "1", "1", "1",
                      "--epochs", "1", "--batch-size", "2", "--scenes-per-epoch", "4", "--val-scenes", "2",
                      "--num-workers", "0", "--out", str(tmp_path / "run"),
                      "--sbi-recipe", "full", "--face-scale", "0.3", "0.5", "--max-faces", "2", "--p-pair", "1.0"])
    assert len(res["history"]) == 1


def test_preview_grid(tmp_path):
    from flare.datasets.sbi_preview import main as preview_main

    idx, store = make_store(tmp_path, ROWS, size=96)
    out = preview_main(["--index", idx, "--store", store, "--n", "3", "--out", str(tmp_path / "p.png")])
    import cv2

    img = cv2.imread(str(out))
    assert img.shape == (3 * 160, 5 * 160, 3)
