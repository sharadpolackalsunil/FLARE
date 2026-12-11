# FLARE & FLARE-Det — AI IDE Engineering Specification

> **Purpose:** Context, architectural invariants, module contracts, test gates, and Git safety policies for AI coding assistants implementing `FLAREv2` and `FLARE-Det`. Follow all invariants strictly; do not introduce unauthorized layers, break ONNX/TensorRT exportability, or violate repository safety rules.

---

## 1. Core Architectural Invariants (DO NOT VIOLATE)

1. **Deploy-Time Op Whitelist:** The folded `FLAREv2` operator must **only** use:
   * `Conv2d` (depthwise and $1\times1$ pointwise), `AvgPool2d`, `Sigmoid`, `ReLU` / `Hardswish`, `Interpolate(mode="nearest")`, `Abs` (or elementwise square), elementwise `Mul`, elementwise `Add`, `Concat`.
   * **FORBIDDEN in `FLAREv2`:** `Softmax` (at deploy time), `LayerNorm`, `GroupNorm`, `Reshape`, `Permute`, `Transpose`, `Einsum`, or dynamic `AdaptiveAvgPool2d` with non-static shapes during ONNX export.
2. **Strict Zero-DC High-Pass (`HP`) Path:**
   * Every HP depthwise kernel $K_{\text{HP}} \in \mathbb{R}^{C \times 1 \times k \times k}$ must satisfy $\sum_{u,v} K_{\text{HP}}[c, 0, u, v] = 0$ for all channels $c$.
   * Use **bias-free BatchNorm** (or zero out folded BN bias) on the HP path so folding never re-injects a DC offset.
3. **Complementary Low-Pass (`LP`) Path:**
   * During training, constrain LP spatial weights via spatial softmax over $k \times k$ so $K_{\text{LP}} \ge 0$ and $\sum_{u,v} K_{\text{LP}} = 1$.
   * Fold into a single static depthwise `Conv2d` at deploy time (no softmax in deploy graph).
4. **HP-Energy Contrast Gate (NOT Mean-Contrast):**
   * Pool the **high-frequency energy** $E = | \text{HP}(x) |$ (or $\text{HP}(x)^2$), **not** raw $x$.
   * Compute regional stats $r = \text{AvgPool}_{s \times s}(E)$ and global noise floor $g = \text{Mean}_{H,W}(r)$.
   * Feed $\text{Concat}([r, r - g])$ into a $1\times1$ MLP ($2C \to C/r \to 2C$) + `Sigmoid`, then nearest-neighbor upsample to $(H, W)$.
   * Output: $y = (1 + a_{\text{hp}}) \cdot \text{HP}(x) + (1 + a_{\text{lp}}) \cdot \text{LP}(x)$.
5. **Static Shapes for Edge Export:**
   * Replace `F.adaptive_avg_pool2d(x, s)` with fixed-kernel `nn.AvgPool2d` when `deploy=True` (or when input resolution is known) so TensorRT compiles without dynamic shape fallbacks.

---

## 2. Target Repository Layout

```text
flare/
├── models/
│   ├── ops.py              # RepZeroDCConv, RepSoftmaxLPConv, HPEnergyContrastGate
│   ├── flare_block.py      # FLAREv2Block (operator + 1x1 expand/project + residual)
│   ├── backbone.py         # 4-stage FLAREBackbone (strides 4, 8, 16, 32)
│   ├── stem.py             # ForensicStem (RGB + fixed SRM + learned Zero-DC)
│   ├── neck.py             # Depthwise PAN-lite + P2 HP trace shortcut
│   ├── head.py             # Anchor-free decoupled head (obj, box, cls, boundary map)
│   └── flare_det.py        # Full FLARE-Det assembly
├── baselines/
│   ├── gates.py            # Drop-in SE, ECA, CBAM, ConAM, MeanContrastGate
│   └── wrappers.py         # Unified wrappers for YOLOv8n, MobileViTv2, EdgeNeXt, MkfaNet
├── analysis/
│   ├── spectral_probe.py   # Radially averaged 2D FFT power spectrum per stage
│   ├── linear_probe.py     # Frozen-feature generator-ID linear probe
│   └── int8_dc_check.py    # PTQ INT8 DC-leakage measurement & zero-sum rounding fix
├── export/
│   ├── to_onnx.py          # Fold + static-shape ONNX export + op whitelist check
│   └── trt_bench.py        # TensorRT FP16/INT8 latency & per-layer profiler
└── tests/
    ├── test_fold_equiv.py  # Train vs. folded deploy numerical equivalence
    ├── test_zero_dc.py     # Verify sum(K_hp) == 0 before/after fold & INT8 fix
    └── test_onnx_ops.py    # Assert no forbidden ops exist in exported ONNX graph
```

---

## 3. Implementation Order (Follow Phase 0 First)

Do **not** build `neck.py` or `head.py` until all Phase 0 tests pass.

### Step 1: `flare/models/ops.py` & `flare_block.py`

* Implement `RepZeroDCConv(channels, k=5)`:
  * Train-time branches: $5\times5$ + $3\times3$ depthwise convs, each projecting $K \leftarrow K - \text{mean}(K)$ per channel in `forward()`, followed by bias-free BN (`affine=True` with `bias=None` or zeroed).
  * `switch_to_deploy()`: fuse multi-branch weights + BN scale into a single `nn.Conv2d(..., bias=False)` and assert $|\sum K_{\text{HP}}| < 10^{-6}$.
* Implement `RepSoftmaxLPConv(channels, k=7)`:
  * Train-time: spatial softmax over $7\times7$ kernel + optional $3\times3$ + identity branch, fused into a single `nn.Conv2d` in `switch_to_deploy()`.
* Implement `HPEnergyContrastGate(channels, grid_size=4, reduction=4, energy_mode="l1")`:
  * Supports `energy_mode` in `{"l1", "l2"}` (`torch.abs` vs. `x * x`).
  * Supports static `AvgPool2d` in deploy mode.
* Implement `FLAREv2Block`:
  * `FLAREv2` operator $\to$ `1x1 Conv` (expand) $\to$ `Hardswish`/`ReLU` $\to$ `1x1 Conv` (project) $\to$ `BatchNorm2d` $\to$ residual add.

### Step 2: Mandatory Unit Tests (`tests/`)

1. `test_fold_equiv.py`: Random input $(2, 64, 56, 56)$ in `eval()` mode; assert $\max |y_{\text{train}} - y_{\text{deploy}}| < 10^{-5}$.
2. `test_zero_dc.py`: Assert $\max_c |\sum K_{\text{HP}}[c]| < 10^{-6}$ after `switch_to_deploy()`, and verify constant input $x = \mathbf{1}$ produces $0$ on the HP path.
3. `test_onnx_ops.py`: Export folded `FLAREBackbone` at $224\times224$ and $512\times512$ (opset 17); parse ONNX graph and fail if any node op_type is in `{"Softmax", "LayerNormalization", "Reshape", "Transpose", "Einsum"}`.

### Step 3: Profiling & Micro-Ablation Scripts

* `export/trt_bench.py`: Measure FP16/INT8 latency of `FLAREBackbone` vs. plain `RepDW` backbone; log gate latency share (%).
* `analysis/int8_dc_check.py`: Implement zero-sum integer rounding correction:

  $$
  \hat{K}_{\text{center}} \leftarrow \hat{K}_{\text{center}} - \sum_{u,v} \hat{K}[u,v]
  $$

  and compare INT8 PTQ accuracy with and without correction.
* `analysis/spectral_probe.py`: Compute radially averaged 2D FFT power spectrum of P2–P5 feature maps.

### Step 4: Full Detector (`FLARE-Det`)

* Only after Phase 0 passes: build `stem.py` (RGB + fixed SRM + learned zero-DC), `neck.py` (depthwise PAN-lite + P2 HP trace shortcut), and `head.py` (Varifocal/Focal objectness, CIoU+DFL box, forgery type, stride-4 BCE+Dice boundary map, optional auxiliary gate mask supervision).

---

## 4. Coding Guardrails for the AI Assistant

* **PyTorch Version:** Target PyTorch $\ge 2.2$, Python $\ge 3.10$, type-annotated modules.
* **No Silent Fallbacks:** If folding fails or an ONNX op is unsupported, raise an explicit `AssertionError` or `RuntimeError`—never silently fall back to unfolded execution.
* **Determinism:** All training and evaluation scripts must accept `--seed` and set `torch`, `numpy`, and `random` seeds.
* **Config-Driven Ablations:** Expose `use_zero_dc: bool`, `use_softmax_lp: bool`, `gate_type: Literal["none", "se", "eca", "cbam", "conam", "mean_contrast", "hp_energy"]`, and `gate_placement: Literal["all", "stage_end", "p2_p3"]` as explicit config flags so all ablation tables run from one codebase.
* **Keep Diffs Atomic:** Implement and pass unit tests for one module at a time before moving to the next.

---

## 5. Git & GitHub Safety Policies (MANDATORY FOR ALL AGENTS)

1. **Never Touch `main` Directly:**
   * **FORBIDDEN:** `git commit` on `main`, `git push origin main`, or `git merge` into `main` locally.
   * Always check `git branch --show-current` before editing or committing. If on `main`, immediately create a new branch from up-to-date `main`.
2. **Branch Naming Convention:**
   * Every task must live on a dedicated branch:
     * `feat/<short-name>` (new modules/features, e.g., `feat/flare-v2-ops`)
     * `fix/<short-name>` (bug fixes, e.g., `fix/hp-bn-fold-bias`)
     * `exp/<short-name>` (ablations/experiments, e.g., `exp/int8-dc-leakage`)
     * `docs/<short-name>` (documentation/specs)
3. **Pull Request Required for Every Merge:**
   * Every change destined for `main` **must** go through a GitHub Pull Request (`gh pr create`).
   * **Never auto-merge** a PR (`gh pr merge` is forbidden for agents). Leave all PRs open for human review and approval.
   * Every PR description must include: (a) concise summary of changes, (b) exact test commands run and their pass/fail output, and (c) any impact on FLOPs, latency, or config flags.
4. **No Destructive Git Operations:**
   * **FORBIDDEN:** `git push --force`, `git push -f`, `git reset --hard` on pushed commits, `git clean -fd`, `git checkout -- .` (without explicit user confirmation), or rewriting history on shared branches.
   * Never delete remote branches without explicit user approval.
5. **Pre-Commit & Pre-PR Quality Gates:**
   * Run `pytest tests/` before every commit/PR. Do not push broken tests or failing ONNX op-whitelist checks.
   * Keep commits small, scoped to a single logical change, and use conventional commit messages (e.g., `feat(ops): add RepZeroDCConv with bias-free BN fold`).
6. **Repository Hygiene (Never Commit Bloat or Secrets):**
   * **NEVER commit:** API keys, `.env` files, credentials, datasets, images/videos, TensorRT `.engine` files, `.onnx` exports, or model checkpoints (`.pt`, `.pth`, `.ckpt`, `.safetensors`).
   * Verify `.gitignore` covers `*.pt`, `*.pth`, `*.onnx`, `*.engine`, `data/`, `runs/`, `wandb/`, and `.env` before staging files.

---

## 6. Research & Experimentation Roadmap (Phases 0–3)

### Phase 0: The 1-Week Kill-Test (Days 1–7)

Before building the full grounding detector, run four fast micro-experiments to verify whether the core hypotheses hold up in practice. Every subsequent week depends on passing these gates.

| Day | Deliverable | Exact Experiment | Pass / Pivot Criterion |
|---|---|---|---|
| **1–2** | `FLAREv2` block + fold test | Implement zero-DC HP (`RepDW` with bias-free BN), complementary softmax-LP, and the **HP-energy contrast gate** (`avg_pool(|HP(x)|, s)`). Run unit test comparing train-mode vs. folded deploy-mode outputs. | $\max \|y_{\text{train}} - y_{\text{deploy}}\| < 10^{-5}$ in FP32, and $\sum K_{\text{HP}} = 0$ per channel after BN folding. |
| **3** | TensorRT edge latency profile | Export a 4-stage `FLAREv2` backbone ($224\times224$ and $512\times512$, static shapes so pooling is a fixed kernel) to ONNX and TensorRT (FP16 + INT8). Profile per-layer wall-clock time against plain `RepDW` and `MobileViTv2`. | Gate ops (pool + upsample + mul) must add $< 20\%$ wall-clock latency. **Pivot:** if memory-bound overhead is too high, move the gate from *every block* to *once per stage*. |
| **4–6** | 5-way operator micro-ablation | Train a lightweight 4-stage classifier (matched params & latency) on FF++ (c23) or SBI synthetic crops; evaluate **zero-shot on Celeb-DF v2**. Compare: (1) Plain `RepDW`, (2) `RepDW + ConAM`, (3) `FLARE` (mean-contrast gate), (4) `FLARE` (HP-energy gate), (5) `FLARE` (HP-energy + softmax-LP). | Variant (4) or (5) must beat (2) and (3) by $\ge 1.5\text{--}2.0\%$ cross-dataset AUC at comparable latency. If not, the gate is not carrying its weight. |
| **7** | Spectral probe + INT8 DC-leakage test | Plot radially averaged power spectra of P2–P5 features for `FLAREv2` vs. `YOLOv8n`/`MobileViTv2`. Quantize folded `FLAREv2` to INT8 PTQ and measure AUC drop with vs. without zero-sum integer rounding correction ($\hat{K}_{\text{center}} \leftarrow \hat{K}_{\text{center}} - \sum \hat{K}$). | High-frequency power must decay visibly slower in `FLAREv2` by P4/P5. If INT8 DC leakage causes $< 0.3\%$ AUC drop, drop the quantization-fix claim rather than forcing it. |

---

### Phase 1: Literature Closure & Benchmark Lock (Week 2)

Once Phase 0 passes, close the remaining literature gaps and freeze the evaluation harness so every number is comparable across runs.

1. **Exhaustive 2024–2026 Prior-Art Sweep:** Search specifically for (a) zero-DC or Bayar-style constrained *depthwise* convolutions repeated across backbone stages, (b) local-vs-global contrast/energy gating modules published after ConAM (2021), and (c) INT8 quantization of frequency-aware deepfake detectors. Log every close paper in a comparison table (Mechanism, Softmax-free?, Foldable?, Grounding?, Edge INT8?) for Section 2 of the paper.
2. **Freeze Data Pipelines:**
   * **Grounding benchmark (primary):** OpenForensics (multi-face boxes, masks, and boundaries in the wild). Use DGM4 only as a secondary cross-domain check if time permits.
   * **Cross-generator generalization:** Train on FF++ (c23) and/or SBI synthetic data (pasted into multi-face scenes with heavy JPEG, resize, blur, and Gaussian noise augmentations). Evaluate zero-shot on **Celeb-DF v2, DFDC, WildDeepfake, and DF40** (diffusion-era fakes).
3. **Lock Baseline Implementations:** Standardize training schedules, augmentations, and input resolutions across all baselines:
   * **Edge detection/vision backbones:** `YOLOv8n`, `YOLO11n`, `MobileViTv2`, `EdgeNeXt-XXS`, `RepViT`, `EfficientViT-B0`.
   * **Forensic & gating baselines (non-negotiable):** `MkfaNet` (primary frequency-aware deepfake baseline), `ConAM` (primary contrast-gate baseline), plus `SE`, `ECA`, and `CBAM` dropped into the exact same `RepDW` backbone.

---

### Phase 2: Full `FLARE-Det` & Core Experiments (Weeks 3–6)

Build the full single-pass detector and run the four experimental suites for the TMLR submission.

* **Week 3 — Architecture Assembly (`FLARE-Det`):**
  * **Forensic stem:** Parallel RGB $3\times3$ conv + fixed SRM high-pass filters + learned zero-DC kernels, concatenated before the first stride-2 downsampling.
  * **Backbone:** 4 stages (strides 4, 8, 16, 32) using the winning `FLAREv2` configuration from Phase 0.
  * **P2 Trace Shortcut:** Route *only* the HP trace-path features from stride-4 (P2) directly to the neck/head so blending seams bypass deep downsampling.
  * **Neck & Decoupled Anchor-Free Head:** Depthwise PAN-lite neck feeding per-cell branches for forgery objectness (Varifocal/Focal), box regression (CIoU + DFL), forgery type, and a stride-4 blending-boundary map (BCE + Dice). Include downsampled ground-truth mask supervision on the contrast gates strictly as an optional auxiliary loss.
* **Week 4 — Suite 1 (Diagnostic & Trace-Preservation Probe):**
  * Extract P2–P5 feature maps from `FLARE-Det`, `YOLOv8n`, `MobileViTv2`, and `EdgeNeXt-XXS` on unseen generators (DF40 + Celeb-DF v2).
  * Compute (a) radially averaged 2D FFT power spectra per stage, and (b) a frozen-feature linear probe predicting generator identity per stage (**Figure 1 / Figure 2**).
* **Week 5 — Suite 2 & Suite 3 (Grounding & Cross-Generator Generalization):**
  * **OpenForensics Grounding:** Report mAP@50, mAP@50:95, mask IoU, and boundary F1 alongside parameter count and FLOPs.
  * **Zero-Shot Cross-Generator:** Report frame/face-level AUC and EER across Celeb-DF v2, DFDC, WildDeepfake, and DF40 (3 random seeds on main models, mean $\pm$ std).
* **Week 6 — Suite 4 (Systems, Quantization & Edge Profiling):**
  * Measure real TensorRT latency (ms/frame, batch size 1 and 8), peak VRAM, and per-op breakdown on target edge hardware across FP32, FP16, and INT8 (PTQ and QAT).
  * Quantify the memory-bandwidth bottleneck of the gate's pooling/upsampling/elementwise ops so the systems analysis is grounded in measured hardware behavior rather than FLOPs alone.

---

### Phase 3: Ablations & TMLR Manuscript (Weeks 7–9)

#### Required Ablation Matrix (Week 7)

Run controlled single-variable ablations on OpenForensics + Celeb-DF v2 (zero-shot):

| Ablation Group | Variants to Compare | What It Proves |
|---|---|---|
| **Frequency Split** | Unconstrained DW vs. Zero-DC HP only vs. Zero-DC HP + Softmax-LP | Strict frequency separation prevents trace collapse through depth. |
| **Gate Mechanism** | None vs. SE vs. ECA vs. CBAM vs. ConAM vs. Mean-Contrast vs. **HP-Energy Contrast** | High-frequency energy deviation beats semantic/mean-pooled gates out-of-distribution. |
| **Gate Placement** | Every block vs. last block per stage vs. P2–P3 only | Pareto frontier of cross-dataset AUC vs. real TensorRT latency. |
| **Detector Components** | Stem (RGB vs. +SRM vs. +Zero-DC), P2 trace shortcut (on/off), boundary head (on/off), auxiliary gate supervision (on/off) | Isolates gains from the operator vs. gains from detector engineering. |
| **Deployment & Quantization** | Unfolded vs. folded FP32 vs. FP16 vs. INT8 (naive) vs. INT8 (zero-sum corrected) | Verifies lossless folding and quantifies INT8 DC-leakage mitigation. |

#### TMLR Paper Blueprint (Weeks 8–9)

1. **Introduction:** Frame around the *diagnostic failure* (edge backbones erase high-frequency forensic signals by Stage 3/4, and attention/LayerNorm ops stall INT8 edge deployment), then introduce FLARE as the minimal softmax-free operator built to solve it.
2. **Related Work:** Explicitly credit Bayar & Stamm (2018), RepVGG/RepLKNet, HiLo/MkfaNet, ConAM, and OpenForensics upfront.
3. **Diagnostic Analysis:** Present the spectral decay and linear-probe evidence on existing lightweight backbones *before* introducing FLARE.
4. **Method (`FLARE` & `FLARE-Det`):** Clean math for the complementary split, HP-energy contrast gate, bias-free BN folding, and (if validated in Phase 0) zero-sum INT8 correction, including $O(N)$ complexity analysis and the memory-bound latency caveat.
5. **Experiments & Edge Profiling:** Cross-generator generalization, OpenForensics grounding, real FP16/INT8 latency tables, and the full ablation suite.
6. **Limitations & Negative Results:** Document where FLARE struggles (e.g., extreme social-media recompression destroying high-frequency traces before the stem, or resolutions where gating overhead outweighs gains).
7. **Reproducibility Artifact:** Release clean PyTorch training code, OpenForensics/SBI data scripts, and the ONNX $\rightarrow$ TensorRT export/profiling benchmark.

---

## 6. Research & Experimentation Roadmap (Phases 0–3)

### Phase 0: The 1-Week Kill-Test (Days 1–7)

Before building the full grounding detector, run four fast micro-experiments to verify whether the core hypotheses hold up in practice. Every subsequent week depends on passing these gates.

| Day | Deliverable | Exact Experiment | Pass / Pivot Criterion |
|---|---|---|---|
| **1–2** | `FLAREv2` block + fold test | Implement zero-DC HP (`RepDW` with bias-free BN), complementary softmax-LP, and the **HP-energy contrast gate** (`avg_pool(|HP(x)|, s)`). Run unit test comparing train-mode vs. folded deploy-mode outputs. | $\max \|y_{\text{train}} - y_{\text{deploy}}\| < 10^{-5}$ in FP32, and $\sum K_{\text{HP}} = 0$ per channel after BN folding. |
| **3** | TensorRT edge latency profile | Export a 4-stage `FLAREv2` backbone ($224\times224$ and $512\times512$, static shapes so pooling is a fixed kernel) to ONNX and TensorRT (FP16 + INT8). Profile per-layer wall-clock time against plain `RepDW` and `MobileViTv2`. | Gate ops (pool + upsample + mul) must add $< 20\%$ wall-clock latency. **Pivot:** if memory-bound overhead is too high, move the gate from *every block* to *once per stage*. |
| **4–6** | 5-way operator micro-ablation | Train a lightweight 4-stage classifier (matched params & latency) on FF++ (c23) or SBI synthetic crops; evaluate **zero-shot on Celeb-DF v2**. Compare: (1) Plain `RepDW`, (2) `RepDW + ConAM`, (3) `FLARE` (mean-contrast gate), (4) `FLARE` (HP-energy gate), (5) `FLARE` (HP-energy + softmax-LP). | Variant (4) or (5) must beat (2) and (3) by $\ge 1.5\text{--}2.0\%$ cross-dataset AUC at comparable latency. If not, the gate is not carrying its weight. |
| **7** | Spectral probe + INT8 DC-leakage test | Plot radially averaged power spectra of P2–P5 features for `FLAREv2` vs. `YOLOv8n`/`MobileViTv2`. Quantize folded `FLAREv2` to INT8 PTQ and measure AUC drop with vs. without zero-sum integer rounding correction ($\hat{K}_{\text{center}} \leftarrow \hat{K}_{\text{center}} - \sum \hat{K}$). | High-frequency power must decay visibly slower in `FLAREv2` by P4/P5. If INT8 DC leakage causes $< 0.3\%$ AUC drop, drop the quantization-fix claim rather than forcing it. |

---

### Phase 1: Literature Closure & Benchmark Lock (Week 2)

Once Phase 0 passes, close the remaining literature gaps and freeze the evaluation harness so every number is comparable across runs.

1. **Exhaustive 2024–2026 Prior-Art Sweep:** Search specifically for (a) zero-DC or Bayar-style constrained *depthwise* convolutions repeated across backbone stages, (b) local-vs-global contrast/energy gating modules published after ConAM (2021), and (c) INT8 quantization of frequency-aware deepfake detectors. Log every close paper in a comparison table (Mechanism, Softmax-free?, Foldable?, Grounding?, Edge INT8?) for Section 2 of the paper.
2. **Freeze Data Pipelines:**
   * **Grounding benchmark (primary):** OpenForensics (multi-face boxes, masks, and boundaries in the wild). Use DGM4 only as a secondary cross-domain check if time permits.
   * **Cross-generator generalization:** Train on FF++ (c23) and/or SBI synthetic data (pasted into multi-face scenes with heavy JPEG, resize, blur, and Gaussian noise augmentations). Evaluate zero-shot on **Celeb-DF v2, DFDC, WildDeepfake, and DF40** (diffusion-era fakes).
3. **Lock Baseline Implementations:** Standardize training schedules, augmentations, and input resolutions across all baselines:
   * **Edge detection/vision backbones:** `YOLOv8n`, `YOLO11n`, `MobileViTv2`, `EdgeNeXt-XXS`, `RepViT`, `EfficientViT-B0`.
   * **Forensic & gating baselines (non-negotiable):** `MkfaNet` (primary frequency-aware deepfake baseline), `ConAM` (primary contrast-gate baseline), plus `SE`, `ECA`, and `CBAM` dropped into the exact same `RepDW` backbone.

---

### Phase 2: Full `FLARE-Det` & Core Experiments (Weeks 3–6)

Build the full single-pass detector and run the four experimental suites for the TMLR submission.

* **Week 3 — Architecture Assembly (`FLARE-Det`):**
  * **Forensic stem:** Parallel RGB $3\times3$ conv + fixed SRM high-pass filters + learned zero-DC kernels, concatenated before the first stride-2 downsampling.
  * **Backbone:** 4 stages (strides 4, 8, 16, 32) using the winning `FLAREv2` configuration from Phase 0.
  * **P2 Trace Shortcut:** Route *only* the HP trace-path features from stride-4 (P2) directly to the neck/head so blending seams bypass deep downsampling.
  * **Neck & Decoupled Anchor-Free Head:** Depthwise PAN-lite neck feeding per-cell branches for forgery objectness (Varifocal/Focal), box regression (CIoU + DFL), forgery type, and a stride-4 blending-boundary map (BCE + Dice). Include downsampled ground-truth mask supervision on the contrast gates strictly as an optional auxiliary loss.
* **Week 4 — Suite 1 (Diagnostic & Trace-Preservation Probe):**
  * Extract P2–P5 feature maps from `FLARE-Det`, `YOLOv8n`, `MobileViTv2`, and `EdgeNeXt-XXS` on unseen generators (DF40 + Celeb-DF v2).
  * Compute (a) radially averaged 2D FFT power spectra per stage, and (b) a frozen-feature linear probe predicting generator identity per stage (**Figure 1 / Figure 2**).
* **Week 5 — Suite 2 & Suite 3 (Grounding & Cross-Generator Generalization):**
  * **OpenForensics Grounding:** Report mAP@50, mAP@50:95, mask IoU, and boundary F1 alongside parameter count and FLOPs.
  * **Zero-Shot Cross-Generator:** Report frame/face-level AUC and EER across Celeb-DF v2, DFDC, WildDeepfake, and DF40 (3 random seeds on main models, mean $\pm$ std).
* **Week 6 — Suite 4 (Systems, Quantization & Edge Profiling):**
  * Measure real TensorRT latency (ms/frame, batch size 1 and 8), peak VRAM, and per-op breakdown on target edge hardware across FP32, FP16, and INT8 (PTQ and QAT).
  * Quantify the memory-bandwidth bottleneck of the gate's pooling/upsampling/elementwise ops so the systems analysis is grounded in measured hardware behavior rather than FLOPs alone.

---

### Phase 3: Ablations & TMLR Manuscript (Weeks 7–9)

#### Required Ablation Matrix (Week 7)

Run controlled single-variable ablations on OpenForensics + Celeb-DF v2 (zero-shot):

| Ablation Group | Variants to Compare | What It Proves |
|---|---|---|
| **Frequency Split** | Unconstrained DW vs. Zero-DC HP only vs. Zero-DC HP + Softmax-LP | Strict frequency separation prevents trace collapse through depth. |
| **Gate Mechanism** | None vs. SE vs. ECA vs. CBAM vs. ConAM vs. Mean-Contrast vs. **HP-Energy Contrast** | High-frequency energy deviation beats semantic/mean-pooled gates out-of-distribution. |
| **Gate Placement** | Every block vs. last block per stage vs. P2–P3 only | Pareto frontier of cross-dataset AUC vs. real TensorRT latency. |
| **Detector Components** | Stem (RGB vs. +SRM vs. +Zero-DC), P2 trace shortcut (on/off), boundary head (on/off), auxiliary gate supervision (on/off) | Isolates gains from the operator vs. gains from detector engineering. |
| **Deployment & Quantization** | Unfolded vs. folded FP32 vs. FP16 vs. INT8 (naive) vs. INT8 (zero-sum corrected) | Verifies lossless folding and quantifies INT8 DC-leakage mitigation. |

#### TMLR Paper Blueprint (Weeks 8–9)

1. **Introduction:** Frame around the *diagnostic failure* (edge backbones erase high-frequency forensic signals by Stage 3/4, and attention/LayerNorm ops stall INT8 edge deployment), then introduce FLARE as the minimal softmax-free operator built to solve it.
2. **Related Work:** Explicitly credit Bayar & Stamm (2018), RepVGG/RepLKNet, HiLo/MkfaNet, ConAM, and OpenForensics upfront.
3. **Diagnostic Analysis:** Present the spectral decay and linear-probe evidence on existing lightweight backbones *before* introducing FLARE.
4. **Method (`FLARE` & `FLARE-Det`):** Clean math for the complementary split, HP-energy contrast gate, bias-free BN folding, and (if validated in Phase 0) zero-sum INT8 correction, including $O(N)$ complexity analysis and the memory-bound latency caveat.
5. **Experiments & Edge Profiling:** Cross-generator generalization, OpenForensics grounding, real FP16/INT8 latency tables, and the full ablation suite.
6. **Limitations & Negative Results:** Document where FLARE struggles (e.g., extreme social-media recompression destroying high-frequency traces before the stem, or resolutions where gating overhead outweighs gains).
7. **Reproducibility Artifact:** Release clean PyTorch training code, OpenForensics/SBI data scripts, and the ONNX $\rightarrow$ TensorRT export/profiling benchmark.
