"""Phase 0 micro-ablation protocol: labels, video grouping, param matching, verdict."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from flare.analysis.ablation_protocol import (
    fast_auc,
    label_for_folder,
    match_widths,
    phase0_verdict,
    scan_labeled_folder,
    split_by_video,
    video_id_from_path,
    video_level,
)
from flare.analysis.micro_ablation import (
    _count_params,
    build_five_way_variants,
    compute_roc_auc,
    match_variant_params,
    run_phase0,
)


@pytest.mark.parametrize("name,label", [
    ("real", 0), ("0_real", 0), ("Celeb-real", 0), ("original_sequences", 0), ("YouTube-real", 0),
    ("fake", 1), ("1_fake", 1), ("Celeb-synthesis", 1), ("manipulated_sequences", 1), ("SBI", 1),
])
def test_folder_labels_are_explicit(name, label):
    assert label_for_folder(name) == label


def test_unknown_folder_is_refused_not_guessed():
    with pytest.raises(ValueError, match="real or fake"):
        label_for_folder("train")
    assert label_for_folder("train", real_dirs=["train"]) == 0


def test_alphabetical_trap_is_avoided(tmp_path: Path):
    """ImageFolder would give 'Celeb-real'=0,'Celeb-synthesis'=1 but 'fake'=0,'real'=1."""
    from PIL import Image
    for root, names in [(tmp_path / "train", ["fake", "real"]), (tmp_path / "eval", ["Celeb-real", "Celeb-synthesis"])]:
        for n in names:
            (root / n).mkdir(parents=True)
            Image.new("RGB", (8, 8)).save(root / n / "vid1_000.png")
    tr = {Path(s.path).parent.name: s.label for s in scan_labeled_folder(tmp_path / "train")}
    ev = {Path(s.path).parent.name: s.label for s in scan_labeled_folder(tmp_path / "eval")}
    assert tr == {"fake": 1, "real": 0} and ev == {"Celeb-real": 0, "Celeb-synthesis": 1}


@pytest.mark.parametrize("rel,vid", [
    ("real/id0_0001/frame_003.png", "real/id0_0001"),
    ("fake/000_003_12.png", "fake/000_003"),
    ("fake/abc_frame7.jpg", "fake/abc"),
    ("real/single.png", "real/single"),
])
def test_video_ids(tmp_path, rel, vid):
    assert video_id_from_path(tmp_path / rel, tmp_path) == vid


def test_split_keeps_videos_whole():
    vids = [f"v{i // 5}" for i in range(100)]
    tr, va = split_by_video(vids, 0.2, seed=0)
    assert set(np.array(vids)[tr]).isdisjoint(set(np.array(vids)[va]))
    assert len(tr) + len(va) == 100 and len(va) == 20


def test_video_level_mean_and_mixed_label_error():
    s, y, v = video_level(np.array([0.2, 0.4, 0.9]), np.array([0, 0, 1]), ["a", "a", "b"])
    assert s.tolist() == pytest.approx([0.3, 0.9]) and y.tolist() == [0, 1]
    with pytest.raises(ValueError, match="mixed labels"):
        video_level(np.array([0.2, 0.4]), np.array([0, 1]), ["a", "a"])


def test_fast_auc_matches_reference():
    rng = np.random.default_rng(0)
    s = np.round(rng.normal(size=300), 1)          # many ties
    y = (rng.random(300) < 0.4).astype(int)
    assert fast_auc(s, y) == pytest.approx(compute_roc_auc(s, y))


def test_match_widths_reaches_target():
    specs = build_five_way_variants(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1), input_size=(64, 64))
    matched = match_variant_params(specs)
    ref = _count_params(matched[-1].config)
    for spec in matched:
        assert abs(_count_params(spec.config) - ref) / ref < 0.10, spec.name
        assert all(w % 8 == 0 for w in spec.config.widths)
    w, n = match_widths(lambda w: sum(w) * 100, (16, 32, 64, 128), target=48000)
    assert abs(n - 48000) / 48000 < 0.05


def _fake_verdict_inputs(gap: float, seeds: int = 3, n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    base = rng.normal(size=n) + 1.2 * y
    scores = {
        "repdw": base + rng.normal(0, 1.5, n),
        "repdw_conam": base + rng.normal(0, 1.0, n),
        "flare_mean_contrast": base + rng.normal(0, 1.0, n),
        "flare_hp_energy": base + rng.normal(0, 1.0, n) + gap * y,
        "flare_hp_energy_softmax_lp": base + rng.normal(0, 1.0, n) + gap * y,
    }
    per_seed = {k: [fast_auc(v + rng.normal(0, 0.05, n), y) for _ in range(seeds)] for k, v in scores.items()}
    return per_seed, scores, y


def test_verdict_pass_and_pivot():
    v = phase0_verdict(*_fake_verdict_inputs(gap=0.8), n_boot=300)
    assert v.passed and v.diff_mean >= 0.015 and v.diff_ci[0] > 0
    v = phase0_verdict(*_fake_verdict_inputs(gap=0.0), n_boot=300)
    assert not v.passed and ("pivot" in v.note or "interval" in v.note)
    v = phase0_verdict(*_fake_verdict_inputs(gap=0.8, seeds=1), n_boot=100)
    assert not v.passed and "fewer than 2 seeds" in v.note


def test_run_phase0_two_seeds_synthetic_end_to_end():
    results, verdict = run_phase0(seeds=(1, 2), input_size=(64, 64), widths=(16, 32, 64, 128),
                                  depths=(1, 1, 1, 1), epochs=1, batch_size=16)
    assert len(results) == 10 and {r.seed for r in results} == {1, 2}
    assert verdict is not None and verdict.seeds == 2


def test_cli_defaults_match_params_and_three_seeds(monkeypatch):
    """The CLI defaults to parameter matching and 3 seeds (issue #11)."""
    import sys

    import flare.analysis.micro_ablation as ma

    calls = []

    def fake_run_phase0(**kw):
        calls.append(kw)
        return [], None

    monkeypatch.setattr(ma, "run_phase0", fake_run_phase0)
    for argv, seeds, match in [
        ([], [42, 43, 44], True),
        (["--seed", "7"], [7], True),
        (["--seeds", "1", "2", "--no-match-params"], [1, 2], False),
    ]:
        monkeypatch.setattr(sys, "argv", ["micro_ablation", *argv])
        ma.main()
        assert list(calls[-1]["seeds"]) == seeds
        assert calls[-1]["match_params"] is match


def test_run_phase0_verbose_prints_epoch_progress(capsys):
    """Per-epoch progress (loss, val AUC, data-wait share) so a long run is not silent."""
    run_phase0(seeds=(1,), input_size=(64, 64), widths=(16, 32, 64, 128), depths=(1, 1, 1, 1),
               epochs=2, verbose=True,
               variants=build_five_way_variants(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1),
                                                input_size=(64, 64))[:1])
    out = capsys.readouterr().out
    assert "Phase 0: 1 variants x 1 seeds" in out
    assert "[repdw seed 1] epoch 1/2" in out and "epoch 2/2" in out and "data-wait" in out


def test_run_phase0_with_persistent_workers():
    """num_workers > 0 uses persistent workers and pinned memory without changing results' shape."""
    results, _ = run_phase0(seeds=(1,), input_size=(64, 64), widths=(16, 32, 64, 128), depths=(1, 1, 1, 1),
                            epochs=1, num_workers=1,
                            variants=build_five_way_variants(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1),
                                                             input_size=(64, 64))[:1])
    assert len(results) == 1 and 0.0 <= results[0].fp32_auc <= 1.0


def test_eer_with_tied_scores_does_not_depend_on_order():
    """Tied scores must be thresholded together (constant scores = chance, EER 0.5)."""
    from flare.analysis.micro_ablation import compute_eer

    y = np.array([0, 0, 0, 1, 1, 1])
    assert compute_eer(np.full(6, 0.3), y) == 0.5
    assert compute_eer(np.full(6, 0.3), y[::-1].copy()) == 0.5
    assert compute_eer(np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8]), y) == 0.0
    assert compute_eer(np.array([0.8, 0.7, 0.6, 0.1, 0.2, 0.3]), y) == 1.0
    # partial tie: one real and one fake share 0.5
    s = np.array([0.1, 0.2, 0.5, 0.5, 0.7, 0.8])
    assert compute_eer(s, y) == compute_eer(s[::-1].copy(), y[::-1].copy())
