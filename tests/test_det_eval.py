"""Zero-shot Celeb-DF-style AUC evaluation for FLARE-Det checkpoints (flare.det.eval_det)."""
from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from flare.det.eval_det import FaceSceneEvalDataset, evaluate_auc, image_fake_scores, main
from flare.models.backbone import FLAREBackboneConfig
from flare.models.flare_det import FLAREDet, FLAREDetConfig
from tests.test_datasets import ROWS, make_store


def _det(n_types: int = 0) -> FLAREDet:
    torch.manual_seed(0)
    cfg = FLAREDetConfig(backbone=FLAREBackboneConfig(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1),
                                                      stem_type="forensic", gate_placement="stage_end"),
                         neck_width=32, head_width=32, boundary_width=16, n_types=n_types)
    return FLAREDet(cfg).eval()


def test_scene_is_deterministic_and_face_is_pasted(tmp_path):
    idx, store = make_store(tmp_path, ROWS, size=96)
    ds = FaceSceneEvalDataset(idx, store, "test", size=128, face_frac=0.5, frames_per_video=4)
    assert len(ds) == 6 * 4
    x1, y1, v1 = ds[5]
    x2, y2, v2 = ds[5]
    assert x1.shape == (3, 128, 128) and torch.equal(x1, x2) and (y1, v1) == (y2, v2)
    assert set(ds.labels) == {0, 1}
    # the pasted face is sharp, the blurred background is not
    img = np.array(ds.frames._frames(v1)[ds.frames._frame_index(ds.frames.videos[ds.frames.items[5][0]],
                                                                  ds.frames.items[5][1], ds.frames.rng)])
    scene = ds.scene(img)
    side = 64
    y0 = (128 - side) // 2
    face = scene[y0:y0 + side, y0:y0 + side].astype(np.float32)
    corner = scene[:16, :16].astype(np.float32)
    assert np.abs(np.diff(face, axis=1)).mean() > np.abs(np.diff(corner, axis=1)).mean()


def test_rejects_bad_size_and_face_frac(tmp_path):
    idx, store = make_store(tmp_path, ROWS, size=64)
    with pytest.raises(ValueError, match="divisible by 32"):
        FaceSceneEvalDataset(idx, store, "test", size=100)
    with pytest.raises(ValueError, match="face_frac"):
        FaceSceneEvalDataset(idx, store, "test", size=128, face_frac=0.0)


@pytest.mark.parametrize("n_types", [0, 2])
def test_image_fake_scores_shape_and_range(n_types):
    det = _det(n_types)
    s = image_fake_scores(det, torch.randn(3, 3, 64, 64))
    assert s.shape == (3,) and bool(((s >= 0) & (s <= 1)).all())


def test_evaluate_auc_end_to_end(tmp_path):
    idx, store = make_store(tmp_path, ROWS, size=96)
    ds = FaceSceneEvalDataset(idx, store, "test", size=128, face_frac=0.3, frames_per_video=3)
    r = evaluate_auc(_det(), ds, batch_size=4)
    assert r["n_videos"] == 6 and r["n_fake_videos"] == 3 and r["n_frames"] == 18
    for k in ("video_auc", "frame_auc", "video_eer", "frame_eer"):
        assert 0.0 <= r[k] <= 1.0


def test_cli_scale_sweep_writes_json(tmp_path):
    idx, store = make_store(tmp_path, ROWS, size=96)
    det = _det()
    ck = tmp_path / "best.pt"
    torch.save({"model": det.state_dict(), "config": asdict(det.config)}, ck)
    out = tmp_path / "eval.json"
    res = main(["--ckpt", str(ck), "--index", str(idx), "--store", str(store), "--size", "128",
                "--face-frac", "0.25", "0.5", "--frames-per-video", "2", "--num-workers", "0",
                "--output-json", str(out)])
    assert [r["face_frac"] for r in res] == [0.25, 0.5]
    saved = json.loads(out.read_text())
    assert len(saved) == 2 and all(0.0 <= r["video_auc"] <= 1.0 for r in saved)


def test_train_det_runs_zero_shot_eval_after_training(tmp_path):
    from flare.det.train_det import main as train_main

    idx, store = make_store(tmp_path, ROWS, size=96)
    out = tmp_path / "run"
    res = train_main(["--data", "sbi_scenes", "--index", idx, "--store", store, "--size", "128",
                      "--widths", "16", "32", "64", "128", "--depths", "1", "1", "1", "1",
                      "--epochs", "1", "--batch-size", "2", "--scenes-per-epoch", "4", "--val-scenes", "2",
                      "--num-workers", "0", "--out", str(out),
                      "--eval-index", idx, "--eval-store", store, "--eval-face-frac", "0.3"])
    assert (out / "best.pt").exists()
    assert len(res["zero_shot"]) == 1 and 0.0 <= res["zero_shot"][0]["video_auc"] <= 1.0
    assert (out / "zero_shot.json").exists()


def test_epoch_output_is_a_readable_table():
    from flare.det.train_det import format_epoch

    rec = {"epoch": 4, "time_s": 45.4, "loss_obj": 0.8958, "loss_box": 0.0792, "loss_dfl": 0.6425,
           "loss_mask": 0.4023, "loss_boundary": 0.6661, "mAP50": 0.6324, "mAP50_95": 0.5098,
           "AP50_class0": 0.6324, "mask_iou": 0.5513, "boundary_f1": 0.3871, "n_mask_images": 300}
    lines = format_epoch(rec, 30, lr=1.93e-3, is_best=True).splitlines()
    assert lines[0].startswith("Epoch   5/30") and "best" in lines[0]
    assert lines[1].split()[:3] == ["train", "obj", "0.8958"] and "boundary 0.6661" in lines[1]
    assert "mAP50-95 0.5098" in lines[2] and "boundary F1 0.3871" in lines[2]
    assert "{" not in "".join(lines)  # no raw JSON
