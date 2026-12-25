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
├── pyproject.toml                  # Package & pytest configuration (extras: dev, data)
├── flare/
│   ├── utils.py                    # Deterministic seeding (seed_everything)
│   ├── models/
│   │   ├── ops.py                  # BiasFreeBatchNorm2d, RepZeroDCConv, RepSoftmaxLPConv, HPEnergyContrastGate, FLAREv2Op
│   │   ├── flare_block.py          # ConvBNAct, FLAREv2Block
│   │   ├── backbone.py             # 4-stage FLAREBackbone (strides 4, 8, 16, 32), stem_type flag
│   │   ├── stem.py                 # ForensicStem: RGB + fixed SRM + learned zero-DC
│   │   ├── neck.py                 # Depthwise PAN-lite + stride-4 trace/boundary branch
│   │   ├── head.py                 # Anchor-free decoupled head (DFL box, obj, type, mask + boundary)
│   │   └── flare_det.py            # FLARE-Det assembly, P2 HP trace shortcut, gate attention
│   ├── baselines/
│   │   ├── gates.py                # SE, ECA, CBAM, ConAM, MeanContrastGate
│   │   └── wrappers.py             # Unified P2-P5 wrappers (YOLOv8n, MobileViTv2, EdgeNeXt, MkfaNet)
│   ├── datasets/                   # (not data/: .gitignore excludes every data/ directory)
│   │   ├── store.py                # Frames from the S-MSDT face store (same faces/splits as the TMLR study)
│   │   ├── sbi.py                  # Frame-level self-blended images + blend masks
│   │   └── augment.py              # JPEG / resize / blur / noise / flip
│   ├── det/
│   │   ├── boxes.py, assigner.py   # Anchors, IoU/CIoU, task-aligned assigner
│   │   ├── losses.py               # Varifocal/focal, CIoU + DFL, BCE + Dice, aux gate loss
│   │   ├── postprocess.py          # DFL decode + NMS (outside the exported graph)
│   │   ├── metrics.py              # mAP@50, mAP@50:95, mask IoU, boundary F1
│   │   ├── datasets.py             # OpenForensics (COCO JSON) + synthetic SBI multi-face scenes
│   │   └── train_det.py            # FLARE-Det training / validation CLI
│   ├── analysis/
│   │   ├── int8_dc_check.py        # PTQ INT8 DC-leakage & zero-sum rounding fix (INT8 targets such as Orin; not the Nano)
│   │   ├── spectral_probe.py       # Radially averaged 2D FFT power spectrum across P2-P5
│   │   ├── linear_probe.py         # Frozen-feature generator-ID probe per stage (Suite 1)
│   │   ├── micro_ablation.py       # Phase 0 5-way operator micro-ablation & PTQ AUC runner
│   │   └── ablation_protocol.py    # Explicit labels, video splits, param matching, pass/pivot verdict
│   └── export/
│       ├── to_onnx.py              # Fold + static ONNX export (opset 13 for Jetson Nano; backbone and FLARE-Det) + whitelist
│       └── trt_bench.py            # TensorRT FP16/INT8 & ORT/PyTorch latency + gate share profiler
└── tests/                          # 127 tests (see below)
```

---

## Research & Implementation Phases

| Phase | Scope | Current Status |
|---|---|---|
| **Phase 0: 1-Week Kill-Test (Days 1–7)** | Fold equivalence & zero-DC tests (Days 1–2); TensorRT FP16/INT8 latency profile (Day 3); 5-way operator micro-ablation on FF++/SBI $\to$ Celeb-DF v2 (Days 4–6); spectral probe & INT8 DC-leakage test (Day 7). | **Code ready; results pending GPU + datasets.** CPU ORT profiling indicates `stage_end` / `p2_p3` gate placement cuts gate share (`20.06%` / `23.87%` vs. `46.16%` for `all`). The micro-ablation now reads the S-MSDT store, uses explicit real/fake labels, multiple seeds, matched parameters and prints the AGENT.md PASS/PIVOT verdict. |
| **Phase 1: Literature & Benchmark Lock (Week 2)** | 2024–2026 prior-art sweep; freeze OpenForensics, FF++ (c23), SBI, Celeb-DF v2, DFDC, WildDeepfake, DF40 pipelines and baseline schedules. | Baseline gates and backbone wrappers implemented. Data: S-MSDT store reader, frame SBI, augmentations, OpenForensics loader, SBI multi-face scenes. Still to do: DFDC, WildDeepfake, DF40 indices; YOLO11n, RepViT, EfficientViT-B0 wrappers; prior-art sweep. |
| **Phase 2: Full `FLARE-Det` & Suites 1–4 (Weeks 3–6)** | Build `stem.py` (RGB + SRM + zero-DC), `neck.py` (PAN-lite + P2 HP trace shortcut), `head.py` (anchor-free obj/box/cls/boundary), `flare_det.py`, and run diagnostic, grounding, cross-generator, and TensorRT suites. | Code ready (stem, neck, head, assembly, losses, assigner, metrics, training, linear probe); **merge after the Phase 0 gate passes** (AGENT.md §3). Experiments pending. |
| **Phase 3: Ablations & TMLR Manuscript (Weeks 7–9)** | Single-variable ablation matrix (frequency split, gate mechanism, gate placement, detector components, FP32/FP16/INT8 quantization) and TMLR paper artifact. | Pending Phase 2. |

---

## Quickstart & Verified Tests

### Install (RTX 5090)
The RTX 50-series needs PyTorch >= 2.7 built for CUDA 12.8 or newer. On Windows a plain `pip install torch`
installs the CPU-only build, so install PyTorch from its CUDA index **first**:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,data,teacher]"      # add ,trt for the TensorRT benchmark (needs TensorRT 10.x)
python -m flare.gpu_check                 # must end with "ALL CHECKS PASSED" before you start a long run
```

### Run Unit Tests
```bash
python -m pytest tests/ -v
```
**Latest verified result:** **147 passed** on CPU (PyTorch 2.15, ONNX Runtime 1.29) on `docs/flare-det-status` (main + `feat/flare-det` + `feat/det-training`).
  - Train-vs-deploy equivalence (`< 1e-5`), strict zero-DC (`< 1e-6`), static opset-13 (Jetson Nano / TensorRT 8.2) and opset-17 ONNX export under the strict whitelist for the backbone, the forensic stem and the full FLARE-Det, exact zero-sum FP16 HP kernels, INT8 zero-sum rounding, spectral and linear probes, baseline gates and wrappers, Phase 0 protocol (labels, video splits, verdict), store/SBI datasets, assigner, losses, AP / mask IoU / boundary F1, OpenForensics parsing, and a training-loop smoke run.
  - Not covered by tests: TensorRT engines, GPU training, and any real-dataset number.

### Run Phase 0 Profiling & Analysis Scripts
```bash
# Deployment target: the original Jetson Nano (JetPack 4.6, TensorRT 8.2) runs FP32/FP16 only, no INT8.
# Export at opset 13 (default), copy the .onnx to the Nano and build there: trtexec --onnx=model.onnx --fp16

# INT8 PTQ DC-leakage & zero-sum rounding check
python -m flare.analysis.int8_dc_check --seed 42

# Radially averaged 2D FFT power spectra (P2-P5)
python -m flare.analysis.spectral_probe --size 224 --compare-repdw --seed 42

# Latency & gate-share benchmark (use --backend trt on CUDA+TensorRT; --backend ort on CPU)
python -m flare.export.trt_bench --backend ort --size 224 --gate-placement stage_end --seed 42
python -m flare.export.trt_bench --backend trt --precision fp16 --size 224 --gate-placement stage_end --seed 42

# 5-way Phase 0 micro-ablation from the S-MSDT face store (3 seeds, matched params, PASS/PIVOT verdict)
python -m flare.analysis.micro_ablation --index <smsdt>/data/splits/index.csv --store <smsdt>/data/store \
    --train-methods <FF++ method names in index.csv> --eval-index <celebdf index.csv> --eval-store <celebdf store> \
    --eval-methods <Celeb-DF method names> --size 224 --epochs 20 --seeds 42 43 44 --match-params \
    --num-workers 8 --eval-ptq --save-dir runs/phase0 --output-json runs/phase0/results.json
# (or image folders with real/ and fake/ sub-folders: --train-dir <dir> --eval-dir <dir>)
# pure-SBI training instead of FF++ fakes: add --sbi 0.5

# Generator-ID linear probe per stage (Suite 1) on a trained Phase 0 model
python -m flare.analysis.linear_probe --backbone flare --ckpt runs/phase0/flare_hp_energy_softmax_lp_seed42.pt \
    --index <index.csv> --store <store> --split test --output-json runs/probe_flare.json
```

### FLARE-Det (after the Phase 0 gate)
```bash
# Synthetic multi-face SBI scenes from the S-MSDT store
python -m flare.det.train_det --data sbi_scenes --index <index.csv> --store <store> --size 416 --epochs 30 --amp --out runs/det_sbi
# OpenForensics, every face classified real/fake
python -m flare.det.train_det --data openforensics --classes real_fake --train-ann Train_poly.json --train-images Train \
    --val-ann Val_poly.json --val-images Val --size 416 --epochs 30 --amp --out runs/det_of
# Export the folded detector (raw head maps; DFL decode + NMS run in flare.det.postprocess)
python -m flare.export.to_onnx --det-ckpt runs/det_of/best.pt --height 416 --width 416 --output runs/det_of/flare_det_416.onnx
```
