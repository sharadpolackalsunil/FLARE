"""Official SBI EfficientNet-B4 teacher: loading, preprocessing and store evaluation."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

pytest.importorskip("efficientnet_pytorch")

from flare.teacher.sbi_teacher import (  # noqa: E402
    SBITeacher,
    TeacherFrameDataset,
    load_sbi_teacher,
    main,
    preprocess,
    teacher_fake_prob,
)
from tests.test_datasets import ROWS, make_store  # noqa: E402


@pytest.fixture(scope="module")
def fake_ckpt(tmp_path_factory):
    """A checkpoint in the official format: {"model": state_dict of a module with .net}."""
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("w") / "FFc23.tar"
    torch.save({"model": SBITeacher().state_dict(), "optimizer": {}}, path)
    return path


def test_loads_official_format_strictly(fake_ckpt, tmp_path):
    model = load_sbi_teacher(fake_ckpt)
    assert not model.training
    assert next(iter(model.state_dict())).startswith("net.")
    # DataParallel-style "module." prefixes are accepted
    sd = {f"module.{k}": v for k, v in torch.load(fake_ckpt, weights_only=False)["model"].items()}
    torch.save({"model": sd}, tmp_path / "dp.tar")
    load_sbi_teacher(tmp_path / "dp.tar")
    # a different network is rejected loudly, not silently half-loaded
    torch.save({"model": {"net._fc.weight": torch.zeros(3, 1792)}}, tmp_path / "bad.tar")
    with pytest.raises(RuntimeError, match="does not match"):
        load_sbi_teacher(tmp_path / "bad.tar")


def test_preprocess_sizes_and_norms():
    img = np.full((256, 256, 3), 255, np.uint8)
    assert preprocess(img).shape == (3, 380, 380)
    assert float(preprocess(img, input_norm="unit").max()) == pytest.approx(1.0)
    assert float(preprocess(img, input_norm="pm1").max()) == pytest.approx(1.0)
    assert float(preprocess(np.zeros_like(img), input_norm="pm1").min()) == pytest.approx(-1.0)
    # centre crop keeps the centre: a white square in the middle fills the crop at 0.5
    img2 = np.zeros((256, 256, 3), np.uint8)
    img2[64:192, 64:192] = 255
    assert float(preprocess(img2, crop_scale=0.5).min()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        preprocess(img, crop_scale=0.1)


def test_fake_prob_is_a_probability(fake_ckpt):
    model = load_sbi_teacher(fake_ckpt)
    p = teacher_fake_prob(model, torch.rand(2, 3, 128, 128))
    assert p.shape == (2,) and bool(((p >= 0) & (p <= 1)).all())


def test_dataset_and_cli_sweep(fake_ckpt, tmp_path):
    idx, store = make_store(tmp_path, ROWS, size=64)
    ds = TeacherFrameDataset(idx, store, "test", frames_per_video=1, crop_scale=0.9, size=96)
    x, y, v = ds[0]
    assert x.shape == (3, 96, 96) and y in (0, 1) and isinstance(v, str)
    out = tmp_path / "t.json"
    res = main(["--weights", str(fake_ckpt), "--index", str(idx), "--store", str(store),
                "--frames-per-video", "1", "--crop-scale", "1.0", "0.8", "--input-norm", "unit",
                "--batch-size", "6", "--num-workers", "0", "--output-json", str(out)])
    assert [r["crop_scale"] for r in res] == [1.0, 0.8]
    assert all(r["n_videos"] == 6 and 0.0 <= r["video_auc"] <= 1.0 for r in res)
    assert len(json.loads(out.read_text())) == 2


class _Custom:  # a class that only a full pickle load can rebuild
    pass


def test_unsafe_pickle_needs_explicit_trust(tmp_path):
    sd = SBITeacher().state_dict()
    torch.save({"model": sd, "extra": _Custom()}, tmp_path / "pickled.tar")
    with pytest.raises(RuntimeError, match="safe .weights-only. mode"):
        load_sbi_teacher(tmp_path / "pickled.tar")
    load_sbi_teacher(tmp_path / "pickled.tar", trust_pickle=True)
