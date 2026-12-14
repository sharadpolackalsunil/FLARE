"""FLARE-Det training stack: boxes, assigner, losses, decoding, metrics, datasets, training loop."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
import torch

from flare.det.assigner import TaskAlignedAssigner
from flare.det.boxes import bbox2dist, bbox_iou_aligned, box_iou, dist2bbox, make_anchors
from flare.det.datasets import OpenForensicsDataset, SBISceneDataset, boundary_from_mask, collate
from flare.det.losses import DetLoss, dfl_loss, varifocal_loss
from flare.det.metrics import average_precision, boundary_f1, detection_map, mask_iou
from flare.det.postprocess import batched_nms, decode, nms
from flare.models.backbone import FLAREBackboneConfig
from flare.models.flare_det import FLAREDet, FLAREDetConfig

SMALL = FLAREBackboneConfig(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1), stem_type="forensic")


def _det(**kw):
    torch.manual_seed(0)
    return FLAREDet(FLAREDetConfig(backbone=SMALL, neck_width=32, head_width=32, boundary_width=16, **kw))


# ---------------------------------------------------------------- boxes
def test_anchor_box_roundtrip():
    anchors, strides = make_anchors([(2, 2), (1, 1)], [8, 16])
    assert anchors.tolist()[:2] == [[4.0, 4.0], [12.0, 4.0]] and strides[-1].item() == 16
    boxes = torch.tensor([[0.0, 0.0, 10.0, 12.0]]).expand(5, 4)
    d = bbox2dist(boxes, anchors, strides, reg_max=16)
    assert torch.allclose(dist2bbox(d, anchors, strides)[0], boxes[0], atol=1e-4)


def test_iou_and_ciou():
    a = torch.tensor([[0.0, 0, 10, 10]])
    b = torch.tensor([[5.0, 0, 15, 10]])
    assert box_iou(a, b).item() == pytest.approx(1 / 3, abs=1e-4)
    assert bbox_iou_aligned(a, a, ciou=True).item() == pytest.approx(1.0, abs=1e-4)
    assert bbox_iou_aligned(a, b, ciou=True).item() < 1 / 3


# ---------------------------------------------------------------- assigner
def test_assigner_picks_anchors_inside_box_and_resolves_overlap():
    anchors, _ = make_anchors([(4, 4)], [8])                       # 32x32 image, 16 anchors
    gt = torch.tensor([[[0.0, 0, 16, 16], [8.0, 8, 32, 32]]])
    pd_boxes = gt[0, 0].expand(1, 16, 4).clone()
    pd_boxes[0, 5:] = gt[0, 1]
    scores = torch.full((1, 16, 1), 0.5)
    asg = TaskAlignedAssigner(topk=3)(scores, pd_boxes, anchors, gt, torch.zeros(1, 2, dtype=torch.long),
                                      torch.ones(1, 2, dtype=torch.bool))
    fg = asg.fg_mask[0]
    assert fg.sum() <= 6 and fg.any()
    inside_any = ((anchors[:, 0] < 16) & (anchors[:, 1] < 16)) | ((anchors[:, 0] > 8) & (anchors[:, 1] > 8))
    assert not (fg & ~inside_any).any()
    assert asg.target_scores[0][fg].max() <= 1.0 + 1e-6 and (asg.target_scores[0][~fg] == 0).all()


def test_assigner_no_gt():
    anchors, _ = make_anchors([(2, 2)], [8])
    asg = TaskAlignedAssigner()(torch.rand(1, 4, 1), torch.rand(1, 4, 4), anchors, torch.zeros(1, 0, 4),
                                torch.zeros(1, 0, dtype=torch.long), torch.zeros(1, 0, dtype=torch.bool))
    assert not asg.fg_mask.any()


# ---------------------------------------------------------------- losses
def test_varifocal_and_dfl():
    logits = torch.tensor([3.0, -3.0])
    good = varifocal_loss(logits, torch.tensor([0.9, 0.0]))
    bad = varifocal_loss(-logits, torch.tensor([0.9, 0.0]))
    assert good < bad
    pred = torch.full((1, 64), -10.0)
    pred[0, [3, 16 + 5, 32 + 7, 48 + 9]] = 10.0
    assert dfl_loss(pred, torch.tensor([[3.0, 5.0, 7.0, 9.0]]), 16).item() < 1e-3


def _toy_batch(size=128):
    x = torch.randn(2, 3, size, size)
    m = torch.zeros(size, size)
    m[32:80, 40:96] = 1.0
    t0 = {"boxes": torch.tensor([[40.0, 32, 96, 80]]), "labels": torch.tensor([0]), "mask": m,
          "boundary": torch.from_numpy(boundary_from_mask(m.numpy()))}
    t1 = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long), "mask": torch.zeros(size, size),
          "boundary": torch.zeros(size, size)}
    return x, [t0, t1]


def test_det_loss_parts_and_backward():
    det = _det(return_gate_attention=True)
    x, targets = _toy_batch()
    crit = DetLoss(reg_max=16, n_types=0)
    crit.w.gate = 0.1
    loss, parts = crit(det(x), targets, (128, 128))
    assert set(parts) >= {"obj", "box", "dfl", "mask", "boundary", "gate"}
    assert torch.isfinite(loss)
    loss.backward()
    assert det.head.levels[0].obj.weight.grad is not None


def test_overfitting_one_image_reduces_loss():
    det = _det()
    x, targets = _toy_batch()
    crit = DetLoss()
    opt = torch.optim.AdamW(det.parameters(), lr=3e-3)
    losses = []
    det.train()
    for _ in range(25):
        loss, _ = crit(det(x), targets, (128, 128))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-5:]) < 0.6 * np.mean(losses[:5])


# ---------------------------------------------------------------- post-processing
def test_nms_and_decode():
    b = torch.tensor([[0.0, 0, 10, 10], [1.0, 1, 10, 10], [50.0, 50, 60, 60]])
    s = torch.tensor([0.9, 0.8, 0.7])
    assert nms(b, s, 0.5).tolist() == [0, 2]
    assert batched_nms(b, s, torch.tensor([0, 1, 0]), 0.5).tolist() == [0, 1, 2]
    det = _det(n_types=2).eval()
    with torch.no_grad():
        dets = decode(det(torch.randn(1, 3, 64, 64)), 16, (64, 64), conf_thr=0.0, max_det=20)
    d = dets[0]
    assert len(d.boxes) <= 20 and (d.boxes[:, 2] <= 64).all() and (d.boxes >= 0).all()


# ---------------------------------------------------------------- metrics
def test_average_precision_cases():
    gts = [{"boxes": [[0, 0, 10, 10], [20, 20, 30, 30]], "labels": [0, 0]}]
    perfect = [{"boxes": [[0, 0, 10, 10], [20, 20, 30, 30]], "scores": [0.9, 0.8], "labels": [0, 0]}]
    assert average_precision(perfect, gts, 0.5, 0) == pytest.approx(1.0)
    half = [{"boxes": [[0, 0, 10, 10], [50, 50, 60, 60]], "scores": [0.9, 0.8], "labels": [0, 0]}]
    ap = average_precision(half, gts, 0.5, 0)
    assert ap == pytest.approx(51 / 101, abs=1e-6)          # recall 0.5 at precision 1
    wrong_first = [{"boxes": [[50, 50, 60, 60], [0, 0, 10, 10]], "scores": [0.9, 0.8], "labels": [0, 0]}]
    assert average_precision(wrong_first, gts, 0.5, 0) < ap
    assert average_precision(perfect, gts, 0.5, label=1) is None
    m = detection_map(perfect, gts)
    assert m["mAP50"] == pytest.approx(1.0) and m["mAP50_95"] == pytest.approx(1.0)


def test_mask_iou_and_boundary_f1():
    g = np.zeros((40, 40))
    g[10:30, 10:30] = 1
    assert mask_iou(g, g) == 1.0 and mask_iou(np.zeros_like(g), np.zeros_like(g)) is None
    shifted = np.roll(g, 1, axis=1)
    assert boundary_f1(shifted, g, tolerance=2) == pytest.approx(1.0)
    assert boundary_f1(np.roll(g, 8, axis=1), g, tolerance=1) < 0.7
    assert boundary_f1(np.zeros_like(g), g) == 0.0


# ---------------------------------------------------------------- datasets
def test_openforensics_coco_parsing(tmp_path):
    img = np.full((100, 200, 3), 128, np.uint8)
    cv2.imwrite(str(tmp_path / "a.jpg"), img)
    coco = {"images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 100}],
            "categories": [{"id": 0, "name": "Real"}, {"id": 1, "name": "Fake"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [20, 10, 40, 30],
                 "segmentation": [[20, 10, 60, 10, 60, 40, 20, 40]]},
                {"id": 2, "image_id": 1, "category_id": 0, "bbox": [100, 10, 40, 40], "segmentation": []}]}
    (tmp_path / "ann.json").write_text(json.dumps(coco))
    ds = OpenForensicsDataset(str(tmp_path / "ann.json"), str(tmp_path), size=64, classes=("real", "fake"))
    x, t = ds[0]
    assert x.shape == (3, 64, 64) and t["labels"].tolist() == [1, 0]
    assert t["boxes"][0].tolist() == pytest.approx([6.4, 6.4, 19.2, 25.6], abs=1e-4)
    assert t["mask"].sum() > 0 and t["boundary"].max() == 1.0
    only_fake = OpenForensicsDataset(str(tmp_path / "ann.json"), str(tmp_path), size=64, classes=("fake",))
    assert only_fake[0][1]["labels"].tolist() == [0]


def test_sbi_scene_dataset_and_training_smoke(tmp_path):
    from tests.test_datasets import ROWS, make_store
    from flare.det.train_det import main as train_main

    idx, store = make_store(tmp_path, ROWS, size=96)
    ds = SBISceneDataset(idx, store, "train", size=128, max_faces=3, length=6, seed=0)
    x, t = ds[0]
    assert x.shape == (3, 128, 128) and len(t["boxes"]) >= 1 and (t["labels"] == 0).all()
    b = t["boxes"][0]
    assert t["mask"][int(b[1]):int(b[3]), int(b[0]):int(b[2])].sum() > 0
    xb, tb = collate([ds[0], ds[1]])
    assert xb.shape[0] == 2 and len(tb) == 2
    assert torch.equal(SBISceneDataset(idx, store, "val", size=128, length=2, train=False, seed=3)[0][0],
                       SBISceneDataset(idx, store, "val", size=128, length=2, train=False, seed=3)[0][0])

    res = train_main(["--data", "sbi_scenes", "--index", idx, "--store", store, "--size", "128",
                      "--widths", "16", "32", "64", "128", "--depths", "1", "1", "1", "1",
                      "--epochs", "1", "--batch-size", "2", "--scenes-per-epoch", "4", "--val-scenes", "2",
                      "--num-workers", "0", "--out", str(tmp_path / "run")])
    assert len(res["history"]) == 1 and "mAP50" in res["history"][0]


def test_det_checkpoint_roundtrip_and_cli_export(tmp_path):
    import subprocess
    import sys
    from dataclasses import asdict

    from flare.models.flare_det import load_det_checkpoint

    det = _det(n_types=2)
    ck = tmp_path / "best.pt"
    torch.save({"model": det.state_dict(), "config": asdict(det.config)}, ck)
    det2 = load_det_checkpoint(str(ck))
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        a, b = det.eval().forward_export(x), det2.forward_export(x)
    assert all(torch.equal(u, v) for u, v in zip(a, b))
    out = tmp_path / "det.onnx"
    r = subprocess.run([sys.executable, "-m", "flare.export.to_onnx", "--det-ckpt", str(ck), "--height", "64",
                        "--width", "64", "--output", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert out.exists() and "seg_s4" in r.stdout


def test_sbi_scene_real_and_fake_boxes_use_same_rule(tmp_path):
    """real_fake mode: box size must not reveal the label (both classes use the landmark hull)."""
    from tests.test_datasets import ROWS, make_store

    idx, store = make_store(tmp_path, ROWS, size=96)
    ds = SBISceneDataset(idx, store, "train", size=256, max_faces=4, length=40, seed=1,
                         classes=("real", "fake"), p_fake=0.5)
    ratios = {0: [], 1: []}
    for i in range(len(ds)):
        _, t = ds[i]
        for b, lab in zip(t["boxes"].tolist(), t["labels"].tolist()):
            w, h = b[2] - b[0], b[3] - b[1]
            assert w > 0 and h > 0
            ratios[lab].append(w / h)
    assert ratios[0] and ratios[1]
    # hull boxes of the same face crops: aspect ratios come from the same distribution
    import numpy as np
    assert abs(np.median(ratios[0]) - np.median(ratios[1])) < 0.15


def test_sbi_scene_fake_only_keeps_a_fake(tmp_path):
    from tests.test_datasets import ROWS, make_store

    idx, store = make_store(tmp_path, ROWS, size=96)
    ds = SBISceneDataset(idx, store, "train", size=128, max_faces=4, face_scale=(0.4, 0.45), length=30, seed=2)
    for i in range(len(ds)):
        assert len(ds[i][1]["boxes"]) >= 1  # crowded scenes drop real faces, never the fake


def test_seg_heads_off_has_no_stride4_branch_and_all_params_train():
    """mask_head and boundary_head off: no unused parameters (DDP-safe), loss still backprops."""
    from flare.det.losses import DetLoss

    det = _det(mask_head=False, boundary_head=False)
    names = [n for n, _ in det.named_parameters()]
    assert not any(k in n for n in names for k in ("trace_proj", "n3_proj", "neck.boundary", "head.boundary"))
    out = det(torch.randn(2, 3, 64, 64))
    assert out["seg"] is None
    tg = [{"boxes": torch.tensor([[8.0, 8.0, 40.0, 48.0]]), "labels": torch.tensor([0])} for _ in range(2)]
    loss, _ = DetLoss(reg_max=det.config.reg_max)(out, tg, (64, 64))
    loss.backward()
    unused = [n for n, p in det.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, unused[:5]
