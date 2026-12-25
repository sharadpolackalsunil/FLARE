"""Regressions that only bite on long GPU runs: epoch randomness, NMS, early argument errors, TensorRT 11."""

from __future__ import annotations

import sys
import types

import pytest
import torch
from torch.utils.data import DataLoader

from flare.datasets.store import StoreFrameDataset
from flare.det.datasets import SBISceneDataset, collate
from flare.det.postprocess import _nms_loop, nms
from flare.utils import seed_everything
from tests.test_datasets import ROWS, make_store


def _epochs(ds, workers: int, collate_fn=None):
    seed_everything(42)
    dl = DataLoader(ds, batch_size=4, num_workers=workers, persistent_workers=workers > 0, collate_fn=collate_fn,
                    generator=torch.Generator().manual_seed(42))
    return [torch.cat([b[0] for b in dl]) for _ in range(2)]


@pytest.mark.parametrize("workers", [0, 2])
def test_epochs_differ_but_runs_repeat(tmp_path, workers):
    idx, store = make_store(tmp_path, ROWS, size=96)
    for ds, fn in ((StoreFrameDataset(idx, store, "train", labels=[0], size=64, train=True, sbi=0.5), None),
                   (SBISceneDataset(idx, store, "train", size=96, length=8, train=True), collate)):
        first, second = _epochs(ds, workers, fn)
        assert not torch.equal(first, second), "every epoch repeats the same augmented images"
        again, _ = _epochs(ds, workers, fn)
        assert torch.equal(first, again), "a fixed seed must reproduce the run"


def test_validation_scenes_are_fixed(tmp_path):
    idx, store = make_store(tmp_path, ROWS, size=96)
    ds = SBISceneDataset(idx, store, "train", size=96, length=4, train=False)
    assert torch.equal(ds[1][0], ds[1][0])


def test_missing_landmarks_of_any_video_fail_at_start(tmp_path):
    idx, store = make_store(tmp_path, ROWS, size=96)
    ds = StoreFrameDataset(idx, store, "train", labels=[0], train=True)
    from pathlib import Path
    (Path(store) / ds.videos[-1].video_id / "lmk106.npy").unlink()
    with pytest.raises(FileNotFoundError, match="lmk106"):
        SBISceneDataset(idx, store, "train", size=96)


def test_compiled_nms_matches_fallback_loop():
    pytest.importorskip("torchvision")
    torch.manual_seed(0)
    xy = torch.rand(500, 2) * 300
    boxes = torch.cat([xy, xy + 20 + torch.rand(500, 2) * 80], 1)
    scores = torch.rand(500)
    assert nms(boxes, scores, 0.5).tolist() == _nms_loop(boxes, scores, 0.5).tolist()
    assert nms(boxes, scores, 0.5, 20).tolist() == _nms_loop(boxes, scores, 0.5, 20).tolist()


def test_train_det_rejects_bad_eval_arguments_before_training(tmp_path, capsys):
    from flare.det.train_det import main
    idx, store = make_store(tmp_path, ROWS, size=96)
    base = ["--data", "sbi_scenes", "--index", str(idx), "--store", str(store), "--out", str(tmp_path / "o")]
    for extra, msg in ((["--eval-index", str(idx)], "together"),
                       (["--eval-index", "nope.csv", "--eval-store", str(store)], "does not exist")):
        with pytest.raises(SystemExit):
            main(base + extra)
        assert msg in capsys.readouterr().err


def test_tensorrt_11_gives_a_clear_error(monkeypatch):
    from flare.export.trt_bench import benchmark_trt
    fake = types.SimpleNamespace(__version__="11.0.0", BuilderFlag=types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "tensorrt", fake)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(RuntimeError, match="<11"):
        benchmark_trt(torch.nn.Identity(), precision="fp16")


def test_gpu_check_logic_on_cpu(capsys):
    from flare.gpu_check import main
    assert main(["--device", "cpu", "--size", "128", "--batch-size", "2"]) == 0
    assert "ALL CHECKS PASSED" in capsys.readouterr().out
