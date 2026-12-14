"""Save a grid of self-blended images from the face store, to check the fakes by eye.

Each row: real face | self-blended fake | blend mask M | seam 4M(1-M) | amplified |fake - real|.

    python -m flare.datasets.sbi_preview --index data/splits/index.csv --store data/store \
        --recipe full --n 8 --out runs/sbi_preview_full.png
"""
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from flare.datasets.sbi import sbi_frame
from flare.datasets.store import StoreFrameDataset


def _gray3(x: np.ndarray) -> np.ndarray:
    g = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def preview_grid(index_csv: str, store_root: str, *, split: str = "train", n: int = 8, recipe: str = "full",
                 seed: int = 0, tile: int = 160) -> np.ndarray:
    """(n * tile, 5 * tile, 3) RGB uint8 grid."""
    ds = StoreFrameDataset(index_csv, store_root, split, labels=[0], frames_per_video=1, size=256, train=False)
    ds._check_landmarks()
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        v = ds.videos[rng.randrange(len(ds.videos))]
        t = rng.randrange(v.n_frames)
        real = np.array(ds._frames(v.video_id)[t])
        lmk = np.asarray(np.load(os.path.join(ds.root, v.video_id, "lmk106.npy"), mmap_mode="r")[t])
        fake, m = sbi_frame(real, lmk, rng=rng, recipe=recipe)
        diff = np.clip(np.abs(fake.astype(np.float32) - real.astype(np.float32)) * 4.0, 0, 255).astype(np.uint8)
        cells = [real, fake, _gray3(m), _gray3(4.0 * m * (1.0 - m)), diff]
        rows.append(np.concatenate([cv2.resize(c, (tile, tile), interpolation=cv2.INTER_AREA) for c in cells], 1))
    return np.concatenate(rows, 0)


def main(argv: Sequence[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", required=True)
    p.add_argument("--store", required=True)
    p.add_argument("--split", default="train")
    p.add_argument("--recipe", choices=["simple", "full"], default="full")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("sbi_preview.png"))
    a = p.parse_args(argv)
    grid = preview_grid(a.index, a.store, split=a.split, n=a.n, recipe=a.recipe, seed=a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"wrote {a.out} ({a.n} rows: real | fake | mask | seam | 4x difference)")
    return a.out


if __name__ == "__main__":
    main()
