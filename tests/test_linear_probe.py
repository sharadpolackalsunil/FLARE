"""Generator-ID linear probe (AGENT.md Suite 1)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from flare.analysis.linear_probe import balanced_accuracy, build_backbone, fit_softmax_probe, predict_probe, run_probe, stage_features
from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig


def _generator_data(n_per_class=24, size=64, seed=0):
    """3 'generators' that differ only in a fine checkerboard frequency (zero-mean trace)."""
    g = torch.Generator().manual_seed(seed)
    xs, ys, vids = [], [], []
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    for c, f in enumerate((0.0, 0.5, 0.25)):
        trace = torch.cos(torch.pi * f * 2 * xx) * torch.cos(torch.pi * f * 2 * yy) * (0.5 if c else 0.0)
        for i in range(n_per_class):
            base = torch.nn.functional.interpolate(torch.randn(1, 3, 8, 8, generator=g), size=(size, size), mode="bilinear")[0]
            xs.append(base + trace + 0.05 * torch.randn(3, size, size, generator=g))
            ys.append(c)
            vids.append(f"c{c}_v{i // 2}")
    return TensorDataset(torch.stack(xs), torch.tensor(ys)), vids


def test_stage_features_keep_zero_mean_energy():
    f = torch.zeros(2, 3, 4, 4)
    f[1, :, ::2, ::2], f[1, :, 1::2, 1::2] = 1.0, -1.0   # zero mean, non-zero energy
    out = stage_features(f)
    assert out.shape == (2, 6) and torch.allclose(out[:, :3], torch.zeros(2, 3)) and out[1, 3:].min() > 0


def test_softmax_probe_learns_separable_data():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 50)
    x = rng.normal(size=(150, 5)) + np.eye(3, 5)[y] * 4
    W, b, mu, sd = fit_softmax_probe(x, y, 3)
    assert np.mean(predict_probe(x, W, b, mu, sd) == y) > 0.95
    assert balanced_accuracy(np.array([0, 0, 1]), np.array([0, 1, 1])) == pytest.approx(0.75)


def test_probe_on_flare_backbone_beats_chance():
    ds, vids = _generator_data()
    torch.manual_seed(0)
    bb = FLAREBackbone(FLAREBackboneConfig(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1), input_size=(64, 64)))
    res = run_probe(bb, ds, vids, test_fraction=0.3, batch_size=16, seed=0, device=torch.device("cpu"))
    assert [r.stage for r in res] == ["P2", "P3", "P4", "P5"]
    p2 = res[0]
    assert p2.n_classes == 3 and p2.test_acc > p2.chance + 0.2


def test_build_backbone_loads_micro_ablation_checkpoint(tmp_path):
    from flare.analysis.micro_ablation import run_phase0
    run_phase0(seeds=(1,), input_size=(64, 64), widths=(16, 32, 64, 128), depths=(1, 1, 1, 1), epochs=1,
               save_dir=tmp_path)
    ck = tmp_path / "flare_hp_energy_softmax_lp_seed1.pt"
    assert ck.exists()
    bb = build_backbone("flare", 64, str(ck))
    saved = torch.load(ck, map_location="cpu")["model"]
    assert torch.equal(bb.state_dict()["stem.0.conv.weight"], saved["backbone.stem.0.conv.weight"])


def test_store_dataset_method_targets(tmp_path):
    from tests.test_datasets import ROWS, make_store
    from flare.datasets.store import StoreFrameDataset
    idx, store = make_store(tmp_path, ROWS)
    ds = StoreFrameDataset(idx, store, "train", frames_per_video=2, size=32, target="method")
    assert ds.classes == ["Deepfakes", "youtube"]
    assert ds[0][1] == ds.class_to_idx["youtube"] and set(ds.targets) == {0, 1}
    with pytest.raises(ValueError):
        StoreFrameDataset(idx, store, "train", target="identity")
