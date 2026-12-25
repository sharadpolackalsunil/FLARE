"""Zero-shot deepfake AUC for a FLARE-Det checkpoint on a face-crop store (e.g. Celeb-DF v2).

FLARE-Det trains on multi-face SBI scenes, but its detection mAP is measured on synthetic
validation scenes. This tool gives the number the paper needs: cross-dataset real/fake AUC
on real deepfakes the model never saw.

Each test frame is a 256 px face crop from the S-MSDT store. It is placed in a scene built
the same way as the training scenes (``SBISceneDataset``): a blurred, upscaled background
crop of the same frame, with the face pasted at ``face_frac`` of the input size. The frame's
fake score is the highest fake confidence over all anchors (``sigmoid(obj)`` for a fake-only
model, ``sigmoid(obj) * sigmoid(cls_fake)`` for ``real_fake``), so no confidence threshold
or NMS is involved. Video scores are the mean of their frames' scores (Celeb-DF protocol).

    python -m flare.det.eval_det --ckpt runs/det_sbi/best.pt \
        --index data/splits/celebdf_test.csv --store data/store_celebdf \
        --size 416 --face-frac 0.3 --frames-per-video 8 --output-json runs/det_sbi/celebdf.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from flare.analysis.ablation_protocol import video_level
from flare.analysis.micro_ablation import compute_eer, compute_roc_auc
from flare.datasets.store import StoreFrameDataset
from flare.det.datasets import _to_tensor
from flare.det.losses import flatten_levels
from flare.models.flare_det import FLAREDet, load_det_checkpoint


class FaceSceneEvalDataset(Dataset):
    """Store face crops placed in a training-style scene: ``(image, label, video_id)``.

    Deterministic: the same item always gives the same scene. Frame indices are spread
    evenly through each video (``frames_per_video`` per video).
    """

    def __init__(self, index_csv: str, store_root: str, split: str = "test", *, size: int = 416,
                 face_frac: float = 0.3, frames_per_video: int = 8, methods: Sequence[str] | None = None) -> None:
        if size % 32:
            raise ValueError(f"size must be divisible by 32, got {size}")
        if not 0.05 <= face_frac <= 1.0:
            raise ValueError(f"face_frac must be in [0.05, 1], got {face_frac}")
        self.frames = StoreFrameDataset(index_csv, store_root, split, methods=methods,
                                        frames_per_video=frames_per_video, size=256, train=False, augment=None)
        self.size = size
        self.face_frac = face_frac

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def video_ids(self) -> list[str]:
        return self.frames.video_ids

    @property
    def labels(self) -> list[int]:
        return self.frames.labels

    def scene(self, img: np.ndarray) -> np.ndarray:
        S = self.size
        h, w = img.shape[:2]
        ch, cw = h // 3, w // 3
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        bg = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (S, S), interpolation=cv2.INTER_LINEAR)
        scene = cv2.GaussianBlur(bg, (0, 0), 6.0)
        side = max(8, int(round(S * self.face_frac)))
        face = cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)
        y, x = (S - side) // 2, (S - side) // 2
        scene[y:y + side, x:x + side] = face
        return scene

    def __getitem__(self, i: int) -> tuple[Tensor, int, str]:
        vi, slot = self.frames.items[i]
        v = self.frames.videos[vi]
        t = self.frames._frame_index(v, slot, self.frames.rng)
        img = np.array(self.frames._frames(v.video_id)[t])
        return _to_tensor(self.scene(img)), int(v.label), v.video_id


def _collate(batch):
    xs, ys, vids = zip(*batch)
    return torch.stack(xs), torch.tensor(ys), list(vids)


@torch.no_grad()
def image_fake_scores(det: FLAREDet, x: Tensor) -> Tensor:
    """Highest fake confidence over all anchors, per image: shape (B,)."""
    out = det(x)
    _, obj, cls, _ = flatten_levels(out["levels"], det.config.reg_max)
    score = obj.float().sigmoid().squeeze(-1)  # fp32: half-precision sigmoids tie near 0 and 1
    if cls is not None:
        # real_fake class set ("real", "fake"): fake is the last class.
        score = score * cls[..., -1].float().sigmoid()
    return score.amax(dim=1)


def evaluate_auc(det: FLAREDet, ds: FaceSceneEvalDataset, *, batch_size: int = 32, num_workers: int = 0,
                 device: torch.device | str = "cpu", amp: bool = False) -> dict:
    device = torch.device(device)
    det = det.to(device).eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda", collate_fn=_collate)
    scores, labels, vids = [], [], []
    t0 = time.perf_counter()
    for x, y, v in loader:
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            s = image_fake_scores(det, x.to(device, non_blocking=True))
        scores.append(s.float().cpu().numpy())
        labels.append(y.numpy())
        vids += v
    s = np.concatenate(scores)
    y = np.concatenate(labels)
    if len(set(y.tolist())) < 2:
        raise ValueError("evaluation set needs both real and fake videos")
    vs, vy, _ = video_level(s, y, vids)
    return {
        "frame_auc": compute_roc_auc(s, y), "frame_eer": compute_eer(s, y),
        "video_auc": compute_roc_auc(vs, vy), "video_eer": compute_eer(vs, vy),
        "n_frames": int(len(s)), "n_videos": int(len(vs)), "n_fake_videos": int(vy.sum()),
        "face_frac": ds.face_frac, "size": ds.size, "time_s": round(time.perf_counter() - t0, 1),
    }


def main(argv: Sequence[str] | None = None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="checkpoint from flare.det.train_det (best.pt/last.pt)")
    p.add_argument("--index", required=True, help="eval index CSV (e.g. celebdf_test.csv)")
    p.add_argument("--store", required=True, help="eval face store (e.g. store_celebdf)")
    p.add_argument("--split", default="test")
    p.add_argument("--size", type=int, default=416)
    p.add_argument("--face-frac", type=float, nargs="+", default=[0.3],
                   help="face size as a fraction of the input; several values = a scale sweep")
    p.add_argument("--frames-per-video", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--output-json", type=Path, default=None)
    a = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det = load_det_checkpoint(a.ckpt)
    results = []
    for frac in a.face_frac:
        ds = FaceSceneEvalDataset(a.index, a.store, a.split, size=a.size, face_frac=frac,
                                  frames_per_video=a.frames_per_video)
        r = evaluate_auc(det, ds, batch_size=a.batch_size, num_workers=a.num_workers, device=device, amp=a.amp)
        r["ckpt"] = str(a.ckpt)
        results.append(r)
        print(f"face_frac {frac:.2f} | video AUC {r['video_auc']:.4f} EER {r['video_eer']:.4f} | "
              f"frame AUC {r['frame_auc']:.4f} | {r['n_videos']} videos ({r['n_fake_videos']} fake), "
              f"{r['n_frames']} frames | {r['time_s']}s", flush=True)
    if a.output_json is not None:
        a.output_json.parent.mkdir(parents=True, exist_ok=True)
        a.output_json.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
