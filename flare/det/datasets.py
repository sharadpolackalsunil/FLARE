"""Datasets for FLARE-Det: OpenForensics (COCO format) and synthetic multi-face SBI scenes.

Every item is ``(image tensor (3, S, S), target dict)`` with
  boxes (G, 4) xyxy pixels, labels (G,) long, mask (S, S) forged-pixel mask,
  boundary (S, S) blending-boundary map, image_id str.

Class convention (``classes``):
  * ``("fake",)``        : only manipulated faces are objects (pure forgery grounding).
  * ``("real", "fake")`` : every face is an object, classified real/fake (OpenForensics
                           protocol). Use FLAREDetConfig(n_types=2).
"""

from __future__ import annotations

import json
import os
import random
from typing import Sequence

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from flare.datasets.augment import ForensicAugment
from flare.datasets.sbi import hull_mask, sbi_frame
from flare.datasets.store import IMAGENET_MEAN, IMAGENET_STD, StoreFrameDataset

CLASS_SETS = {"fake": ("fake",), "real_fake": ("real", "fake")}


def _to_tensor(img: np.ndarray) -> Tensor:
    x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def boundary_from_mask(mask: np.ndarray, width: int = 3) -> np.ndarray:
    """Band of +-width pixels around a hard mask's outline (for hard-labelled datasets)."""
    m = (mask >= 0.5).astype(np.uint8)
    k = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    return (cv2.dilate(m, k) - cv2.erode(m, k)).astype(np.float32)


def collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def _hflip(img, boxes, masks, w):
    img = img[:, ::-1].copy()
    if len(boxes):
        boxes = boxes.copy()
        boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
    return img, boxes, [m[:, ::-1].copy() for m in masks]


class OpenForensicsDataset(Dataset):  # type: ignore[type-arg]
    """OpenForensics (Le et al., ICCV 2021) from its COCO-style JSON.

    Category names containing 'fake'/'real' map to the class convention above. Images are
    resized to ``size`` x ``size`` (boxes and masks scaled accordingly).
    """

    def __init__(self, ann_file: str, image_root: str, *, size: int = 512, classes: Sequence[str] = ("real", "fake"),
                 train: bool = False, augment: ForensicAugment | None = None, seed: int = 0) -> None:
        with open(ann_file) as f:
            coco = json.load(f)
        self.root = image_root
        self.size = size
        self.classes = tuple(classes)
        self.train = train
        self.augment = augment if augment is not None else (ForensicAugment(p_flip=0.0) if train else None)
        self.seed = seed
        cat_map = {}
        for c in coco["categories"]:
            name = c["name"].lower()
            kind = "fake" if "fake" in name else "real" if "real" in name else None
            if kind is None:
                raise ValueError(f"category {c['name']!r} is neither real nor fake")
            cat_map[c["id"]] = kind
        self.images = sorted(coco["images"], key=lambda im: im["id"])
        self.anns: dict[int, list] = {im["id"]: [] for im in self.images}
        for a in coco["annotations"]:
            if a.get("iscrowd", 0):
                continue
            kind = cat_map[a["category_id"]]
            if kind in self.classes:
                self.anns[a["image_id"]].append((a, kind))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        im = self.images[i]
        img = cv2.imread(os.path.join(self.root, im["file_name"]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(os.path.join(self.root, im["file_name"]))
        img = img[..., ::-1]
        h0, w0 = img.shape[:2]
        sx, sy = self.size / w0, self.size / h0
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        boxes, labels = [], []
        mask = np.zeros((h0, w0), np.uint8)
        for a, kind in self.anns[im["id"]]:
            x, y, w, h = a["bbox"]
            boxes.append([x * sx, y * sy, (x + w) * sx, (y + h) * sy])
            labels.append(self.classes.index(kind))
            if kind == "fake":
                for poly in a.get("segmentation") or []:
                    if isinstance(poly, list) and len(poly) >= 6:
                        cv2.fillPoly(mask, [np.asarray(poly, np.float32).reshape(-1, 2).round().astype(np.int32)], 1)
        mask_f = cv2.resize(mask.astype(np.float32), (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        boxes_a = np.asarray(boxes, np.float32).reshape(-1, 4)
        masks = [mask_f]
        if self.train:
            rng = random.Random((torch.initial_seed() * 1_000_003 + self.seed * 7919 + i) % (2**63))
            if rng.random() < 0.5:
                img, boxes_a, masks = _hflip(img, boxes_a, masks, self.size)
            if self.augment is not None:
                img = self.augment(np.ascontiguousarray(img), rng)
        mask_f = masks[0]
        target = {"boxes": torch.from_numpy(boxes_a), "labels": torch.tensor(labels, dtype=torch.long),
                  "mask": torch.from_numpy(mask_f), "boundary": torch.from_numpy(boundary_from_mask(mask_f)),
                  "image_id": str(im["id"])}
        return _to_tensor(np.ascontiguousarray(img)), target


class SBISceneDataset(Dataset):  # type: ignore[type-arg]
    """Synthetic multi-face scenes from S-MSDT store crops (free grounding labels).

    Each scene pastes 1..max_faces face crops onto a blurred, upscaled background crop.
    Each face is real or a self-blended fake (probability ``p_fake``); real and fake faces
    get the same feathered paste, so paste edges carry no label information. Forgery
    ground truth comes from the SBI blend weights M: box and mask = region with M >= 0.1,
    boundary = 4M(1-M).
    At least one face per scene is fake when ``classes == ("fake",)``.

    ``sbi_recipe`` picks the fake generator (``"full"`` = the paper's recipe, see
    :func:`flare.datasets.sbi.sample_params_full`). With probability ``p_pair`` a scene with
    two or more faces shows one face twice, once real and once self-blended, so the only
    difference between them is the blend (the paper trains on real/SBI pairs).
    """

    def __init__(self, index_csv: str, store_root: str, split: str, *, size: int = 512, max_faces: int = 4,
                 face_scale: tuple[float, float] = (0.15, 0.4), p_fake: float = 0.5,
                 classes: Sequence[str] = ("fake",), length: int = 2000, train: bool = True,
                 augment: ForensicAugment | None = None, seed: int = 0, methods: Sequence[str] | None = None,
                 sbi_recipe: str = "simple", p_pair: float = 0.0) -> None:
        if sbi_recipe not in ("simple", "full"):
            raise ValueError(f"unknown SBI recipe {sbi_recipe!r}")
        if not (0.0 < face_scale[0] <= face_scale[1] < 1.0):
            raise ValueError(f"face_scale must satisfy 0 < lo <= hi < 1, got {face_scale}")
        self.faces = StoreFrameDataset(index_csv, store_root, split, labels=[0], methods=methods,
                                       frames_per_video=4, size=256, train=train, augment=None, seed=seed)
        self.faces._check_landmarks()  # every pasted face needs lmk106.npy; fail now, not mid-epoch
        self.size = size
        self.max_faces = max_faces
        self.face_scale = face_scale
        self.p_fake = p_fake
        self.classes = tuple(classes)
        self.length = length
        self.train = train
        self.augment = augment if augment is not None else (ForensicAugment(p_flip=0.0) if train else None)
        self.seed = seed
        self.sbi_recipe = sbi_recipe
        self.p_pair = p_pair

    def __len__(self) -> int:
        return self.length

    def _rng(self, i: int) -> random.Random:
        base = torch.initial_seed() if self.train else 0
        return random.Random((base * 1_000_003 + self.seed * 7919 + i) % (2**63))

    def _face(self, rng: random.Random):
        vi = rng.randrange(len(self.faces.videos))
        v = self.faces.videos[vi]
        t = rng.randrange(v.n_frames)
        img = np.array(self.faces._frames(v.video_id)[t])
        lmk = np.load(os.path.join(self.faces.root, v.video_id, "lmk106.npy"), mmap_mode="r")[t]
        return img, np.asarray(lmk)

    def __getitem__(self, i: int):
        rng = self._rng(i)
        S = self.size
        bg, _ = self._face(rng)
        ch, cw = bg.shape[0] // 3, bg.shape[1] // 3
        y0, x0 = rng.randrange(bg.shape[0] - ch), rng.randrange(bg.shape[1] - cw)
        scene = cv2.resize(bg[y0:y0 + ch, x0:x0 + cw], (S, S), interpolation=cv2.INTER_LINEAR)
        scene = cv2.GaussianBlur(scene, (0, 0), 6.0).astype(np.float32)
        mask = np.zeros((S, S), np.float32)
        boxes, labels, placed = [], [], []
        n = rng.randint(1, self.max_faces)
        fakes = [rng.random() < self.p_fake for _ in range(n)]
        if self.classes == ("fake",) and not any(fakes):
            fakes[rng.randrange(n)] = True
        fakes.sort(reverse=True)  # place fakes first: if the scene fills up, a real face is dropped
        sources = [None] * n  # per slot: None = draw a new face, else (image, landmarks) to reuse
        if n >= 2 and rng.random() < self.p_pair:
            fakes[0], fakes[1] = True, False  # same face, once self-blended and once real
            sources[0] = sources[1] = self._face(rng)
        for slot, is_fake in enumerate(fakes):
            side = int(S * rng.uniform(*self.face_scale))
            for _ in range(20):                                     # non-overlapping placement
                x, y = rng.randrange(0, S - side), rng.randrange(0, S - side)
                if all(x + side <= a or a + s <= x or y + side <= b or b + s <= y for a, b, s in placed):
                    break
            else:
                continue
            placed.append((x, y, side))
            face, lmk = sources[slot] if sources[slot] is not None else self._face(rng)
            m_face = np.zeros(face.shape[:2], np.float32)
            hull = hull_mask(lmk, *face.shape[:2])
            if is_fake:
                face, m_face = sbi_frame(face, lmk, rng=rng, recipe=self.sbi_recipe)
            face_r = cv2.resize(face, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
            m_r = cv2.resize(m_face, (side, side), interpolation=cv2.INTER_LINEAR)
            hull_r = cv2.resize(hull, (side, side), interpolation=cv2.INTER_NEAREST)
            alpha = np.ones((side, side), np.float32)
            feather = max(2, side // 16)
            alpha = cv2.GaussianBlur(cv2.copyMakeBorder(alpha[feather:-feather, feather:-feather], feather, feather,
                                                        feather, feather, cv2.BORDER_CONSTANT, value=0),
                                     (0, 0), feather / 2)
            region = scene[y:y + side, x:x + side]
            scene[y:y + side, x:x + side] = face_r * alpha[..., None] + region * (1 - alpha[..., None])
            mask[y:y + side, x:x + side] = np.maximum(mask[y:y + side, x:x + side], m_r * alpha)
            kind = "fake" if is_fake else "real"
            ys, xs = np.nonzero(hull_r >= 0.5)
            if kind in self.classes and len(xs):
                # Same box rule for both classes: the face's landmark hull.
                boxes.append([x + xs.min(), y + ys.min(), x + xs.max() + 1, y + ys.max() + 1])
                labels.append(self.classes.index(kind))
        img = np.clip(scene, 0, 255).astype(np.uint8)
        boxes_a = np.asarray(boxes, np.float32).reshape(-1, 4)
        masks = [mask]
        if self.train and rng.random() < 0.5:
            img, boxes_a, masks = _hflip(img, boxes_a, masks, S)
        mask = masks[0]
        if self.augment is not None:
            img = self.augment(np.ascontiguousarray(img), rng)
        # mask target = where blending happened (>= 0.1, the same rule as the boxes);
        # boundary keeps the soft Face X-ray seam 4M(1-M) of the actual blend weights.
        target = {"boxes": torch.from_numpy(boxes_a), "labels": torch.tensor(labels, dtype=torch.long),
                  "mask": torch.from_numpy(np.ascontiguousarray((mask >= 0.1).astype(np.float32))),
                  "boundary": torch.from_numpy(np.ascontiguousarray(4.0 * mask * (1.0 - mask))),
                  "image_id": f"scene{i}"}
        return _to_tensor(np.ascontiguousarray(img)), target
