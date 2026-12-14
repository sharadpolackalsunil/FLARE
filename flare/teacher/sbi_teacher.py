"""Official SBI teacher (Shiohara & Yamasaki, CVPR 2022): EfficientNet-B4 trained on self-blended images.

Used two ways in FLARE:
1. **Sanity check / upper bound (A1).** Score the S-MSDT face store with the released weights.
   If the teacher reaches roughly its published Celeb-DF AUC on our crops, the data and the
   evaluation are sound and any gap is the student's. If it does not, the crops differ from
   the teacher's (alignment, margin) and must be fixed before any student can get there.
2. **Knowledge distillation** (later): its fake probability per face is a soft target.

Weights: download ``FFc23.tar`` (or ``FFraw.tar``) from the official SBI repository
(research use only; see its licence). The file holds ``{"model": state_dict}`` of a module
with ``self.net = EfficientNet.from_pretrained("efficientnet-b4", advprop=True, num_classes=2)``.
We build the same network with ``EfficientNet.from_name`` (nothing is downloaded) and load it.

The paper crops faces from RetinaFace boxes with a fixed 12.5% margin at test time and feeds
380x380 inputs; the S-MSDT store holds ArcFace-aligned 256 px crops with a 1.3 margin. Use
``--crop-scale`` (centre crop before resizing) to sweep framings, and ``--input-norm`` to pick
the pixel scaling the weights expect.

    pip install efficientnet_pytorch
    python -m flare.teacher.sbi_teacher --weights weights/FFc23.tar \
        --index data/splits/celebdf_test.csv --store data/store_celebdf \
        --crop-scale 1.0 0.9 0.8 --input-norm unit --amp --output-json runs/teacher_celebdf.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Literal, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from flare.analysis.ablation_protocol import video_level
from flare.analysis.micro_ablation import compute_eer, compute_roc_auc
from flare.datasets.store import IMAGENET_MEAN, IMAGENET_STD, StoreFrameDataset

InputNorm = Literal["unit", "pm1", "imagenet"]
TEACHER_SIZE = 380


class SBITeacher(nn.Module):
    """Same module layout as the official SBI ``Detector`` (``self.net``), so checkpoints load strictly."""

    def __init__(self) -> None:
        super().__init__()
        try:
            from efficientnet_pytorch import EfficientNet
        except ImportError as e:  # pragma: no cover - exercised only without the extra
            raise ImportError("The SBI teacher needs efficientnet_pytorch: pip install efficientnet_pytorch") from e
        self.net = EfficientNet.from_name("efficientnet-b4", num_classes=2)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def load_sbi_teacher(path: str | Path, map_location: str | torch.device = "cpu",
                     trust_pickle: bool = False) -> SBITeacher:
    """Official SBI checkpoint (``{"model": state_dict}``) -> eval-mode teacher. Strict load.

    The checkpoint is opened with ``weights_only=True`` (tensors and plain containers only, no
    code execution). Only if that fails, and only with ``trust_pickle=True``, is a full pickle
    load allowed: use that just for a file from a source you trust.
    """
    try:
        ck = torch.load(str(path), map_location=map_location, weights_only=True)
    except Exception as e:  # noqa: BLE001 - any unpickling refusal
        if not trust_pickle:
            raise RuntimeError(
                f"{path} could not be opened in safe (weights-only) mode: {e}. If, and only if, the file comes "
                "from a source you trust, pass --trust-pickle (it can run code while loading).") from e
        ck = torch.load(str(path), map_location=map_location, weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    model = SBITeacher()
    try:
        missing, unexpected = model.load_state_dict(sd, strict=False)
    except RuntimeError as e:  # shape mismatch
        raise RuntimeError(f"SBI checkpoint does not match EfficientNet-B4 (2 classes): {e}") from e
    if missing or unexpected:
        raise RuntimeError(f"SBI checkpoint does not match EfficientNet-B4 (2 classes): "
                           f"missing {missing[:5]}, unexpected {unexpected[:5]}")
    return model.eval()


def preprocess(img_u8: np.ndarray, crop_scale: float = 1.0, size: int = TEACHER_SIZE,
               input_norm: InputNorm = "unit") -> Tensor:
    """RGB uint8 face crop -> (3, size, size) teacher input. ``crop_scale`` < 1 centre-crops first."""
    if not 0.3 <= crop_scale <= 1.0:
        raise ValueError(f"crop_scale must be in [0.3, 1], got {crop_scale}")
    h, w = img_u8.shape[:2]
    if crop_scale < 1.0:
        ch, cw = int(round(h * crop_scale)), int(round(w * crop_scale))
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        img_u8 = img_u8[y0:y0 + ch, x0:x0 + cw]
    interp = cv2.INTER_AREA if img_u8.shape[0] > size else cv2.INTER_CUBIC
    img = cv2.resize(img_u8, (size, size), interpolation=interp).astype(np.float32) / 255.0
    if input_norm == "pm1":
        img = img * 2.0 - 1.0
    elif input_norm == "imagenet":
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
    elif input_norm != "unit":
        raise ValueError(f"unknown input_norm {input_norm!r}")
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


@torch.no_grad()
def teacher_fake_prob(model: SBITeacher, x: Tensor) -> Tensor:
    """(B, 3, H, W) preprocessed batch -> (B,) probability of class 1 (fake)."""
    return model(x).float().softmax(dim=1)[:, 1]


class TeacherFrameDataset(Dataset):
    """Store frames (spread evenly through each video) preprocessed for the teacher."""

    def __init__(self, index_csv: str, store_root: str, split: str = "test", *, frames_per_video: int = 8,
                 crop_scale: float = 1.0, input_norm: InputNorm = "unit", size: int = TEACHER_SIZE) -> None:
        self.frames = StoreFrameDataset(index_csv, store_root, split, frames_per_video=frames_per_video,
                                        size=256, train=False, augment=None)
        self.crop_scale, self.input_norm, self.size = crop_scale, input_norm, size

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int) -> tuple[Tensor, int, str]:
        vi, slot = self.frames.items[i]
        v = self.frames.videos[vi]
        t = self.frames._frame_index(v, slot, self.frames.rng)
        img = np.array(self.frames._frames(v.video_id)[t])
        return preprocess(img, self.crop_scale, self.size, self.input_norm), int(v.label), v.video_id


def _collate(batch):
    xs, ys, vids = zip(*batch)
    return torch.stack(xs), torch.tensor(ys), list(vids)


def evaluate_teacher(model: SBITeacher, ds: TeacherFrameDataset, *, batch_size: int = 32, num_workers: int = 0,
                     device: torch.device | str = "cpu", amp: bool = False) -> dict:
    device = torch.device(device)
    model = model.to(device).eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda", collate_fn=_collate)
    scores, labels, vids = [], [], []
    t0 = time.perf_counter()
    for x, y, v in loader:
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            p = teacher_fake_prob(model, x.to(device, non_blocking=True))
        scores.append(p.cpu().numpy())
        labels.append(y.numpy())
        vids += v
    s, y = np.concatenate(scores), np.concatenate(labels)
    if len(set(y.tolist())) < 2:
        raise ValueError("evaluation set needs both real and fake videos")
    vs, vy, _ = video_level(s, y, vids)
    return {"video_auc": compute_roc_auc(vs, vy), "video_eer": compute_eer(vs, vy),
            "frame_auc": compute_roc_auc(s, y), "frame_eer": compute_eer(s, y),
            "n_videos": int(len(vs)), "n_fake_videos": int(vy.sum()), "n_frames": int(len(s)),
            "crop_scale": ds.crop_scale, "input_norm": ds.input_norm, "time_s": round(time.perf_counter() - t0, 1)}


def main(argv: Sequence[str] | None = None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="official SBI checkpoint, e.g. weights/FFc23.tar")
    p.add_argument("--index", required=True)
    p.add_argument("--store", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--frames-per-video", type=int, default=8)
    p.add_argument("--crop-scale", type=float, nargs="+", default=[1.0],
                   help="centre-crop fraction(s) before resizing to 380; several values = framing sweep")
    p.add_argument("--input-norm", nargs="+", choices=["unit", "pm1", "imagenet"], default=["unit"],
                   help="pixel scaling: unit = x/255 (default), pm1 = [-1, 1], imagenet = mean/std")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--trust-pickle", action="store_true",
                   help="allow a full (code-executing) pickle load if safe mode fails; trusted files only")
    p.add_argument("--output-json", type=Path, default=None)
    a = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_sbi_teacher(a.weights, trust_pickle=a.trust_pickle)
    print(f"SBI teacher: EfficientNet-B4 {sum(q.numel() for q in model.parameters()) / 1e6:.1f}M params | "
          f"{a.weights} | device {device}", flush=True)
    results = []
    for norm in a.input_norm:
        for cs in a.crop_scale:
            ds = TeacherFrameDataset(a.index, a.store, a.split, frames_per_video=a.frames_per_video,
                                     crop_scale=cs, input_norm=norm)
            r = evaluate_teacher(model, ds, batch_size=a.batch_size, num_workers=a.num_workers,
                                 device=device, amp=a.amp)
            results.append(r)
            print(f"norm {norm:<8} crop {cs:.2f} | video AUC {r['video_auc']:.4f} EER {r['video_eer']:.4f} | "
                  f"frame AUC {r['frame_auc']:.4f} | {r['n_videos']} videos ({r['n_fake_videos']} fake) | "
                  f"{r['time_s']}s", flush=True)
    if a.output_json is not None:
        a.output_json.parent.mkdir(parents=True, exist_ok=True)
        a.output_json.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
