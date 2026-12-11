# FLARE & FLARE-Det

**Frequency-Aware Dual-Path Edge Forensic Architecture** for single-pass deepfake detection and spatial grounding.

`FLARE` (`FLAREv2`) separates high-frequency forensic traces from low-frequency structural context using strictly zero-DC depthwise high-pass convolutions, complementary spatial-softmax low-pass convolutions, and a high-pass energy contrast gate—while folding into a softmax-free, BatchNorm-free static graph for ONNX and TensorRT edge deployment.

---

## Architecture Overview

### 1. `FLAREv2` Dual-Path Operator (`flare/models/ops.py`)
Given input $x \in \mathbb{R}^{B \times C \times H \times W}$:

1. **Strict Zero-DC High-Pass Path (`RepZeroDCConv`):**
   - Training: multi-branch depthwise convolutions ($5\times5$ + $3\times3$) projecting $K \leftarrow K - \text{mean}(K)$ per channel in `forward()`, followed by `BiasFreeBatchNorm2d` (scale-only normalization without mean subtraction or bias).
   - Deploy (`switch_to_deploy()`): folds all branches and BN scales into a single `nn.Conv2d(..., bias=False)` with $\max_c |\sum K_{\text{HP}}[c]| < 10^{-6}$.
2. **Complementary Low-Pass Path (`RepSoftmaxLPConv`):**
   - Training: spatial softmax over $7\times7$ and $3\times3$ depthwise kernels plus an identity branch combined via per-channel softmax weights ($K_{\text{LP}} \ge 0$, $\sum K_{\text{LP}} = 1$).
   - Deploy: folds into a single static depthwise `nn.Conv2d` (no `Softmax` in deploy graph).
3. **HP-Energy Contrast Gate (`HPEnergyContrastGate`):**
   - Pools high-frequency energy $E = |\text{HP}(x)|$ (L1) or $\text{HP}(x)^2$ (L2) on an $s \times s$ grid (`AvgPool2d`) to obtain regional stats $r$ and global noise floor $g = \text{Mean}(r)$.
   - Feeds $\text{Concat}([r, r - g])$ through a $1\times1$ MLP + `Sigmoid`, upsamples with nearest-neighbor interpolation, and outputs:
     $$y = (1 + a_{\text{hp}}) \cdot \text{HP}(x) + (1 + a_{\text{lp}}) \cdot \text{LP}(x)$$
   - Uses fixed-kernel `nn.AvgPool2d` in deploy mode for static TensorRT/ONNX shapes.

### 2. Block & 4-Stage Backbone (`flare/models/flare_block.py`, `flare/models/backbone.py`)
- **`FLAREv2Block`:** `FLAREv2Op` $\to$ `1x1 Conv` (expand) $\to$ `Hardswish`/`ReLU` $\to$ `1x1 Conv` (project) $\to$ `BatchNorm2d` $\to$ residual add (with `Conv+BN` folded at deploy).
- **`FLAREBackbone`:** 4-stage backbone outputting `(P2, P3, P4, P5)` at strides `(4, 8, 16, 32)` with config-driven ablation flags (`op_mode`, `use_zero_dc`, `use_softmax_lp`, `gate_type`, `gate_placement`).
- **Deploy-Time Op Whitelist (Folded `FLAREv2`):** `Conv2d` (depthwise & $1\times1$), `AvgPool2d`, `Sigmoid`, `ReLU`/`Hardswish`, `Interpolate(mode="nearest")`, `Abs`/square, `Mul`, `Add`, `Sub`, `Concat` (no `Softmax`, `LayerNorm`, `GroupNorm`, `Reshape`, `Transpose`, `Einsum`, or dynamic `AdaptiveAvgPool2d`).

---

## Repository Layout

```text
FLARE/
├── AGENT.md                        # Engineering invariants, roadmap, and Git policies
├── pyproject.toml                  # Package & pytest configuration
├── flare/
│   ├── utils.py                    # Deterministic seeding (seed_everything)
│   ├── models/
│   │   ├── ops.py                  # BiasFreeBatchNorm2d, RepZeroDCConv, RepSoftmaxLPConv, HPEnergyContrastGate, FLAREv2Op
│   │   ├── flare_block.py          # ConvBNAct, FLAREv2Block
│   │   └── backbone.py             # 4-stage FLAREBackbone (strides 4, 8, 16, 32)
│   ├── baselines/
│   │   ├── gates.py                # SE, ECA, CBAM, ConAM, MeanContrastGate
│   │   └── wrappers.py             # Unified P2-P5 wrappers (YOLOv8n, MobileViTv2, EdgeNeXt, MkfaNet)
│   ├── analysis/
│   │   ├── int8_dc_check.py        # PTQ INT8 DC-leakage & zero-sum integer rounding fix
│   │   ├── spectral_probe.py       # Radially averaged 2D FFT power spectrum across P2-P5
│   │   └── micro_ablation.py       # Phase 0 5-way operator micro-ablation & PTQ AUC runner
│   └── export/
│       ├── to_onnx.py              # Fold + static opset-17 ONNX export + op whitelist check
│       └── trt_bench.py            # TensorRT FP16/INT8 & ORT/PyTorch latency + gate share profiler
└── tests/
    ├── test_fold_equiv.py          # Train vs. folded deploy numerical equivalence (< 1e-5)
    ├── test_zero_dc.py             # Zero-DC invariant (< 1e-6) & INT8 zero-sum rounding fix
    ├── test_onnx_ops.py            # Static opset-17 ONNX export & op-whitelist checks
    ├── test_step3_tools.py         # Spectral probe, Plain-RepDW, and benchmark profiler checks
    └── test_phase0_baselines.py    # Baseline gates, backbone wrappers, and 5-way ablation checks
```

---

## Research & Implementation Phases

| Phase | Scope | Current Status |
|---|---|---|
| **Phase 0: 1-Week Kill-Test (Days 1–7)** | Fold equivalence & zero-DC tests (Days 1–2); TensorRT FP16/INT8 latency profile (Day 3); 5-way operator micro-ablation on FF++/SBI $\to$ Celeb-DF v2 (Days 4–6); spectral probe & INT8 DC-leakage test (Day 7). | **Code & unit tests passing locally (68/68).** CPU ORT profiling indicates `stage_end` / `p2_p3` gate placement cuts gate share (`20.06%` / `23.87%` vs. `46.16%` for `all`). Real CUDA/TensorRT latency & FF++/Celeb-DF v2 AUC runs pending GPU + datasets. |
| **Phase 1: Literature & Benchmark Lock (Week 2)** | 2024–2026 prior-art sweep; freeze OpenForensics, FF++ (c23), SBI, Celeb-DF v2, DFDC, WildDeepfake, DF40 pipelines and baseline schedules. | Baseline gates (`SE`, `ECA`, `CBAM`, `ConAM`, `MeanContrastGate`) and backbone wrappers (`YOLOv8n`, `MobileViTv2`, `EdgeNeXt`, `MkfaNet`) implemented; dataset pipelines pending. |
| **Phase 2: Full `FLARE-Det` & Suites 1–4 (Weeks 3–6)** | Build `stem.py` (RGB + SRM + zero-DC), `neck.py` (PAN-lite + P2 HP trace shortcut), `head.py` (anchor-free obj/box/cls/boundary), `flare_det.py`, and run diagnostic, grounding, cross-generator, and TensorRT suites. | Pending Phase 0 GPU/dataset validation. |
| **Phase 3: Ablations & TMLR Manuscript (Weeks 7–9)** | Single-variable ablation matrix (frequency split, gate mechanism, gate placement, detector components, FP32/FP16/INT8 quantization) and TMLR paper artifact. | Pending Phase 2. |

---

## Quickstart & Verified Tests

### Run Unit Tests
```bash
python -m pytest tests/ -v
```
**Latest Verified Result (branch `feat/flare-v2-ops`):**
- `python -m pytest tests/ -v`: **68 passed in 34.21s** (0 failures, 0 warnings).
  - Covers train-vs-deploy equivalence (`< 1e-5`), strict zero-DC (`< 1e-6`), static opset-17 ONNX export at `224x224` and `512x512` with op-whitelist validation, INT8 zero-sum integer rounding correction, radial 2D FFT spectral probes, baseline gates, and backbone wrappers.

### Run Phase 0 Profiling & Analysis Scripts
```bash
# INT8 PTQ DC-leakage & zero-sum rounding check
python -m flare.analysis.int8_dc_check --seed 42

# Radially averaged 2D FFT power spectra (P2-P5)
python -m flare.analysis.spectral_probe --size 224 --compare-repdw --seed 42

# Latency & gate-share benchmark (use --backend trt on CUDA+TensorRT; --backend ort on CPU)
python -m flare.export.trt_bench --backend ort --size 224 --gate-placement stage_end --seed 42
python -m flare.export.trt_bench --backend trt --precision fp16 --size 224 --gate-placement stage_end --seed 42

# 5-way Phase 0 micro-ablation (pass --train-dir and --eval-dir for FF++/SBI -> Celeb-DF v2)
python -m flare.analysis.micro_ablation --train-dir <FF++_or_SBI_dir> --eval-dir <CelebDF_v2_dir> --size 224 --epochs 20 --eval-ptq --seed 42
```
