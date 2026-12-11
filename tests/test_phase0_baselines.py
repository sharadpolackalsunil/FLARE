"""Unit tests for Phase 0 baseline gates, backbone wrappers, and 5-way micro-ablation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from flare.analysis.micro_ablation import (
    build_five_way_variants,
    compute_eer,
    compute_roc_auc,
    run_five_way_ablation,
)
from flare.analysis.spectral_probe import compute_stage_spectra
from flare.baselines.wrappers import BaselineBackboneName, build_baseline_backbone
from flare.models.backbone import FLAREBackbone, FLAREBackboneConfig
from flare.models.flare_block import FLAREv2Block
from flare.models.ops import GateType


@pytest.mark.parametrize("gate_type", ["se", "eca", "cbam", "conam", "mean_contrast"])
@pytest.mark.parametrize("op_mode", ["flare", "repdw"])
def test_baseline_gates_fold_equivalence(gate_type: GateType, op_mode: str) -> None:
    torch.manual_seed(301)
    x = torch.randn(2, 32, 28, 28)
    block = FLAREv2Block(
        channels=32,
        gate_type=gate_type,
        op_mode=op_mode,  # type: ignore[arg-type]
    )
    block.train()
    with torch.no_grad():
        _ = block(x + 0.5)

    block.eval()
    with torch.no_grad():
        y_train = block(x)
        block.switch_to_deploy(input_size=(28, 28))
        y_deploy = block(x)

    assert y_deploy.shape == x.shape
    max_diff = float((y_train - y_deploy).abs().max().item())
    assert max_diff < 1e-5, f"{op_mode}+{gate_type} fold mismatch: {max_diff:.3e}"


@pytest.mark.parametrize("name", ["yolov8n", "mkfanet", "mobilevitv2", "edgenext"])
def test_baseline_backbone_wrappers_and_spectra(name: BaselineBackboneName) -> None:
    torch.manual_seed(302)
    backbone = build_baseline_backbone(name, in_channels=3, pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        outs = backbone(x)

    assert len(outs) == 4
    for feat, expected_ch in zip(outs, backbone.out_channels):
        assert feat.shape[0] == 1
        assert feat.shape[1] == expected_ch

    spectra = compute_stage_spectra(backbone, x)
    assert list(spectra.keys()) == ["P2", "P3", "P4", "P5"]


def test_auc_and_eer_metrics() -> None:
    labels = np.array([0, 0, 0, 1, 1, 1])
    perfect_scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert compute_roc_auc(perfect_scores, labels) == pytest.approx(1.0)
    assert compute_eer(perfect_scores, labels) == pytest.approx(0.0)

    inverted_scores = 1.0 - perfect_scores
    assert compute_roc_auc(inverted_scores, labels) == pytest.approx(0.0)


def test_five_way_ablation_end_to_end() -> None:
    variants = build_five_way_variants(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1), input_size=(64, 64))
    assert [v.name for v in variants] == [
        "repdw",
        "repdw_conam",
        "flare_mean_contrast",
        "flare_hp_energy",
        "flare_hp_energy_softmax_lp",
    ]

    results = run_five_way_ablation(
        seed=42,
        input_size=(64, 64),
        widths=(16, 32, 64, 128),
        depths=(1, 1, 1, 1),
        epochs=1,
        batch_size=16,
        variants=variants,
        eval_ptq=True,
    )
    assert len(results) == 5
    for res in results:
        assert res.params > 0
        assert 0.0 <= res.fp32_auc <= 1.0
        assert 0.0 <= res.fp32_eer <= 1.0
        assert 0.0 <= res.fp32_acc <= 1.0
        assert res.int8_no_fix_auc is not None and 0.0 <= res.int8_no_fix_auc <= 1.0
        assert res.int8_zero_sum_auc is not None and 0.0 <= res.int8_zero_sum_auc <= 1.0
