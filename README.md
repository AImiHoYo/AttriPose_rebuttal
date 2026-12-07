# AttriPose (ICASSP 2027, #16696) — Rebuttal Supplementary Materials

This repository provides complete 3-split experimental tables, hardware benchmarks, and reproducibility details for our ICASSP 2027 rebuttal. All 3-split standard deviations use population std (`ddof=0`), and all reproduced AP-10K models follow the same protocol (`256×256`, GT boxes, no flip test, `seed 42`) unless explicitly noted.

---

## Executive Summary for Area Chairs (Quick Index)

| Topic | Reviewers | Key Finding / Resolution | Jump |
| :--- | :---: | :--- | :---: |
| **1. Baseline Fairness & Protocol Alignment** | `431E`, `58BC`, `3A4C`, `3F34`, `1EF6` | Fixed `RTMPose-m` (`62.20 → 71.34 ± 0.34 AP`); retrained `ViTPose-S` (`73.32`) & `ViTPose++-S` (`77.16`, reference only) at `256×256` 3-split; added **ImageNet-only AttriPose** (`71.39` EMA / `70.62` Student); added cited `KITPose-E2C4`. | [Section 1](#1-updated-table-1--fair-pretraining-protocols) |
| **2. Independently Retrained HPM Ablation** | `58BC`, `3F34`, `431E` | Replaced inference-time zeroing with independent 3-split retraining (matched Student checkpoints): monotonic gain **`69.77 → 70.97 → 71.03 → 71.35 AP` (`+1.58`)** and **`75.20 → 77.67 AP75` (`+2.47`)**, with lowest AP75 split std (`±0.46` vs. `±0.65`). | [Section 2](#2-updated-table-3-independently-retrained-hpm-ablation) |
| **3. Closest Baseline: GTPT (AP-10K & COCO)** | `58BC`, `3F34`, `431E` | Added COCO-pretrained **Adapted GTPT-S** on AP-10K (`70.84 ± 0.63 AP`, `5.78M / 3.29G` vs. AttriPose `72.10 AP`, `8.48M / 3.07G`, no flip) and **GTPT-B** on COCO (`74.9 AP`, `8.30M / 3.60G` vs. AttriPose `74.9 AP`, `7.58M / 3.02G`). | [Section 3](#3-closest-baseline-comparison-gtpt) |
| **4. Leave-One-Species-Out (LOSO)** | `431E`, `58BC`, `3A4C`, `3F34` | 3-species AP-10K LOSO (`dog/cat/horse`): comparable macro mean to fixed RTMPose-m (**`73.0 / 80.1`** vs. `73.2 / 81.0`) — higher on `dog` and `cat`, lower on 20-image `horse`. Scope tightened in revision. | [Section 4](#4-leave-one-species-out-loso-evaluation) |
| **5. Unified Hardware Benchmark (GPU & CPU)** | `431E`, `58BC`, `3A4C`, `3F34` | 13-model workstation benchmark: AttriPose runs at **`1.96 ms`** compiled GPU, **`78.7 MB`** VRAM (lower than RTMPose-m `97.0 MB`), and **`64.70 ms`** on 4-core CPU (`1.6×–3.2×` faster than HRNet/Lite-HRNet/HRFormer-T/ViTPose), while RTMPose-m is faster (`1.67 ms` GPU / `52.54 ms` CPU). | [Section 5](#5-unified-hardware-efficiency-benchmark-gpu--cpu) |
| **6. Math & Reproducibility Details (Eq. 6–9)** | `58BC`, `3F34` | Clarified Eq. (6) brackets & binary `v_k` mapping, `M_CLIP` (`ViT-B/32`, `τ = 0.07` offline), all 7 morphology ratios & zero-denominator guards, and Eq. (9) logits `v̂` vs. probabilities `σ(v̂)`. | [Section 6](#6-mathematical--reproducibility-clarifications-eq-69) |

---

## 1. Updated Table 1 & Fair Pretraining Protocols

*Addresses `431E`, `58BC`, `3A4C`, `3F34`, `1EF6`.*

- **Why `RTMPose-m` was `62.20 AP` in the original submission**: A distributed learning-rate configuration bug caused Split 3 to collapse (`72.37 / 70.17 / 44.04`). After fixing the training configuration under the unified 3-split `256×256` protocol (official AIC+COCO init, GT boxes, no flip), `RTMPose-m` reaches **`71.34 ± 0.34 AP / 78.30 ± 0.89 AP75`**. AttriPose (`72.10 / 80.70`) remains `+0.76 AP / +2.40 AP75` higher with 38% fewer parameters (`8.48M` vs. `13.62M`), though higher FLOPs (`3.07G` vs. `2.57G`).
- **Disentangling COCO pose pretraining (`AttriPose ImageNet-only`)**: Without *any* COCO pose initialization, AttriPose reaches **`71.39 ± 0.33 AP / 77.89 ± 0.50 AP75`** (Val EMA) and **`70.62 ± 0.41 AP / 76.88 ± 1.06 AP75`** (Val Student) — outperforming all ImageNet-only lightweight baselines and exceeding `SimpleBaseline-R50/R101` (`70.0 / 69.9 AP`, 4×–6× larger).
- **Unified `256×256` 3-split retraining of `ViTPose-S` and `ViTPose++-S`**: Replaced the cited `256×192` test-set numbers with `256×256` 3-split validation results (210 epochs). Note that `ViTPose++-S` uses official 6-dataset weights that include AP-10K during pretraining, so it is marked as a reference rather than a strict target-free comparison.
- **Added `KITPose-E2C4` (`1EF6`)**: Included published AP-10K `256×256` results (`76.60 AP / 84.50 AP75`, `68.40M / 9.51G`, 250 epochs, GT boxes) as a cited heavyweight reference.

### Key Updated & New AP-10K 3-Split Validation Results (`256×256`, no flip)

| Model | Initialization | Params (M) | GFLOPs | Split 1 (AP / AP75) | Split 2 (AP / AP75) | Split 3 (AP / AP75) | Mean ± Std (AP / AP75) |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **RTMPose-m** *(fixed)* | Official AIC + COCO | 13.62 | 2.57 | 71.82 / 79.48 | 71.11 / 77.35 | 71.08 / 78.05 | **71.34 ± 0.34 / 78.30 ± 0.89** |
| **Adapted GTPT-S (A2K)** | Official COCO pose | 5.78 | 3.29 | — | — | — | **70.84 ± 0.63 / 77.80 ± 0.69** |
| **ViTPose-S** *(retrained)* | Official MAE ViT-S | 24.31‡ | 7.02‡ | 73.48 / 79.53 | 73.10 / 80.80 | 73.40 / 79.50 | **73.32 ± 0.16 / 79.95 ± 0.61** |
| **ViTPose++-S** *(reference\*)* | Official 6-dataset (incl. AP-10K) | 42.02 | 12.15 | 77.03 / 83.35 | 77.84 / 85.42 | 76.63 / 83.41 | **77.16 ± 0.50 / 84.06 ± 0.97** |
| **KITPose-E2C4 (HRNet-W32)** *(cited)* | ImageNet-1K | 68.40 | 9.51 | — | — | — | **76.60 / 84.50** |
| **Ours: AttriPose (ImageNet-only, Student)** | Official ImageNet-1K | 8.48 | 3.07 | 71.14 / — | 70.59 / — | 70.13 / — | **70.62 ± 0.41 / 76.88 ± 1.06** |
| **Ours: AttriPose (ImageNet-only, EMA)** | Official ImageNet-1K | 8.48 | 3.07 | — | — | — | **71.39 ± 0.33 / 77.89 ± 0.50** |
| **Ours: AttriPose (Full)** | ImageNet-1K + COCO | 8.48 *(8.43†)* | 3.07 *(2.99†)* | — | — | — | **72.10 / 80.70** |

*Notes:*
- *`†` denotes auxiliary training heads pruned at inference (`optimize_for_inference(keep_aux_heads=False)`). Primary values (`8.48M / 3.07G`) match Table 1 of the manuscript.*
- *`‡` Corrects a typo in original Table 1 where `ViTPose-S` duplicated `ViTPose++-S`'s `42.02M / 12.15G`.*
- *`*` `ViTPose++-S` is initialized from the official 6-dataset checkpoint (which includes AP-10K); reported as a reference result (epoch 210; best-val checkpoint selection yields `78.83 ± 1.28 / 85.70 ± 1.67`).*
- *All other reproduced baselines in Table 1 use official ImageNet-1K weights (except `PPAP` using CLIP ViT-B/16, and `Lite-HRNet-30` / `TokenPose-S` using self-pretrained ImageNet weights).*

---

## 2. Updated Table 3: Independently Retrained HPM Ablation

*Addresses `58BC` (Weakness 2), `3F34` (Weakness 5), and `431E` (Point 4).*

The original Table 3 HPM block performed an **inference-time intervention** (zeroing prior slots on a trained model), which disrupted the query pathway and caused the drop to `59.4 AP`. We replaced it with **independent from-scratch 3-split retraining** across all four variants under the same architecture (removing only auxiliary attribute losses) and matched `Val Student` checkpoints (`seed 42`, `ddof=0`):

| HPM Variant (Independently Retrained) | Split 1 (AP) | Split 2 (AP) | Split 3 (AP) | Mean ± Std AP | Mean ± Std AP75 | Gain vs. Pose-only |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pose-only** (no attribute losses) | 70.1 | 69.3 | 69.9 | **69.77 ± 0.34** | **75.20 ± 0.65** | — |
| **+ Species prior (`T_s`)** | 72.1 | 70.6 | 70.2 | **70.97 ± 0.82** | **77.07 ± 1.27** | `+1.20 / +1.87` |
| **+ Morphology prior (`T_s + T_m`)** | 71.7 | 70.7 | 70.7 | **71.03 ± 0.47** | **77.10 ± 1.06** | `+1.26 / +1.90` |
| **Full (`T_s + T_m + T_c`)** | 72.09 | 70.59 | 71.38 | **71.35 ± 0.61** | **77.67 ± 0.46** | **`+1.58 / +2.47`** |

*Note: All four rows strictly report matched `Val Student` checkpoints (Full `Val EMA` = `72.10 AP`, as in Table 1). Performance improves monotonically across the hierarchy: `T_s` provides the largest gain (`+1.20 AP / +1.87 AP75`); adding `T_m` gives a modest mean gain (`+0.06 AP / +0.03 AP75`) while reducing cross-split AP std (`±0.82 → ±0.47`); adding `T_c` yields the highest accuracy (`+1.58 AP / +2.47 AP75` over Pose-only) and lowest AP75 cross-split std (`±0.46`, vs. `±0.65` for Pose-only under seed 42).*

---

## 3. Closest Baseline Comparison: GTPT

*Addresses `58BC` (Weakness 2), `3F34` (Weakness 1), and `431E` (Point 4).*

1. **AP-10K 3-Split (`256×256`, no flip)**: While PGT adapts GTPT's 6+6 grouped backbone, AttriPose adds MSGF and injects hierarchical attributes via Global APA (root entity query) and KP-Prior cross-attention. We adapted GTPT-S (`5.78M`, `3.29G`, original stem + 12-layer Transformer, no MSGF/HPM) with animal anatomical grouping `[4, 6, 7]` and `identity_zero` A2K projections, initialized from official COCO-pretrained `gtpt_s_coco.pth` (`249/256` tensors loaded, `patch2emb` spatially interpolated from `4×3` to `4×4`).
   - **Adapted GTPT-S (no flip)**: **`70.84 ± 0.63 AP / 77.80 ± 0.69 AP75`** (`5.78M`, `3.29G`, `63.14 ms` 4-core CPU).
   - **AttriPose (Full, no flip)**: **`72.10 AP / 80.70 AP75`** (`8.48M`, `3.07G`, `64.70 ms` 4-core CPU) — **`+1.26 AP / +2.90 AP75`** at lower FLOPs, with more parameters and marginally higher CPU latency.
   - *(For completeness, with flip TTA—not applied to AttriPose—Adapted GTPT-S reaches `72.30 ± 0.53 / 78.93 ± 0.55`.)*
2. **COCO val2017 (`256×192`, Table 2)**: Adding the closer-capacity **GTPT-B** confirms our parameter/FLOPs advantage at matched AP:

| Model (COCO val2017, `256×192`) | Params (M) | GFLOPs | AP |
| :--- | ---: | ---: | ---: |
| GTPT-S [19] | 5.40 | 1.60 | 73.6 |
| **GTPT-B [19]** *(newly added)* | 8.30 | 3.60 | 74.9 |
| **Ours (AttriPose)** | **7.58** | **3.02** | **74.9** |

---

## 4. Leave-One-Species-Out (LOSO) Evaluation

*Addresses `431E` (Point 1), `58BC` (Weakness 3), `3A4C`, and `3F34` (Weakness 4).*

To evaluate generalization to species excluded during AP-10K fine-tuning, we hold out `dog`, `cat`, and `horse` completely during training and compare AttriPose (`ImageNet + COCO`) against fixed `RTMPose-m` (`AIC + COCO`):

| Held-out Species (Imgs / Insts) | RTMPose-m (AIC+COCO, 13.62M) | Ours AttriPose (IN1K+COCO, 8.48M) | Delta (AP / AP75) |
| :--- | :---: | :---: | :---: |
| **dog** (100 / 110) | 69.3 / 79.8 | **69.9 / 80.9** | `+0.6 / +1.1` |
| **cat** (40 / 42) | 72.7 / 80.9 | **72.9 / 84.7** | `+0.2 / +3.8` |
| **horse** (20 / 30) | **77.7 / 82.3** | 76.2 / 74.8 | `-1.5 / -7.5` |
| **3-Species Macro Mean** | **73.2 / 81.0** | **73.0 / 80.1** | `-0.2 / -0.9` |

- Overall unseen-species performance is comparable to fixed RTMPose-m (macro mean `73.0 / 80.1` vs. `73.2 / 81.0`) with 38% fewer parameters and without AIC pretraining, varying by species: AttriPose is higher on `dog` and `cat` (notably `+3.8 AP75` on `cat`), and lower on the smaller 20-image `horse` split (`-1.5 AP / -7.5 AP75`).
- **Scope tightening in camera-ready**: We will refine "cross-species" and "varying skeletal topology" wording to accurately state *supervised multi-species quadruped estimation (54 species, 17 keypoints) with AP-10K leave-one-species-out evaluation*.

---

## 5. Unified Hardware Efficiency Benchmark (GPU & CPU)

*Addresses `431E` (Point 3), `58BC` (Weakness 3), `3A4C`, and `3F34` (Weakness 4).*

All 13 models were benchmarked on a workstation under a unified FP32 protocol: **GPU** on `NVIDIA RTX PRO 6000 Blackwell` (`b=1` eager & `torch.compile(reduce-overhead)`, peak VRAM, and `b=32` throughput); **CPU** in isolated subprocesses (`CUDA_VISIBLE_DEVICES=""`, `b=1`, 1-core & 4-core latency). Parameter counts and GFLOPs are aligned with Table 1 of the manuscript.

| Model | Input | Params (M) | GFLOPs | GPU Eager (ms) | GPU Compile (ms) | Peak VRAM (MB) | GPU b=32 (img/s) | CPU 1-Core (ms) | CPU 4-Core (ms) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SimpleBaseline-R50 | 256×256 | 34.00 | 7.27 | 5.35 | 1.77 | 147.7 | 2897.8 | 206.77 | 103.03 |
| SimpleBaseline-R101 | 256×256 | 52.99 | 12.13 | 10.21 | 3.16 | 220.6 | 2096.8 | 321.76 | 205.04 |
| HRNet-W32 | 256×256 | 28.54 | 10.25 | 30.41 | 5.45 | 133.7 | 1075.4 | 298.85 | 188.49 |
| Lite-HRNet-30 | 256×256 | 1.76 | 0.57 | 52.78 | 4.44 | 15.4 | 565.4 | 126.38 | 207.39 |
| RTMPose-m | 256×256 | 13.62 | 2.57 | 8.56 | 1.67 | 97.0 | 3600.5 | 80.98 | 52.54 |
| HRFormer-Tiny | 256×256 | 2.52 | 2.08 | 48.73 | 3.45 | 56.8 | 658.9 | 163.27 | 154.64 |
| TokenPose-S | 256×256 | 7.76 | 3.15 | 8.85 | 1.34 | 76.6 | 2659.9 | 103.68 | 54.83 |
| ViTPose-S | 256×256 | 24.31‡ | 7.02‡ | 6.00 | 9.09 | 140.2 | 2526.4 | 210.49 | 103.87 |
| ViTPose++-S | 256×256 | 42.02 | 12.15 | 13.05 | 2.58 | 212.5 | 1254.6 | 289.27 | 147.00 |
| CLAMP R50 | 256×256 | 68.00\* | 9.20\* | 5.66 | 1.81 | 566.4 | 2691.1 | 218.78 | 96.25 |
| PPAP (CLIP ViT-B) | 256×256 | 161.50 | 39.20 | 23.18 | — | 674.6 | 556.2 | N/A *(CUDA req.)* | N/A *(CUDA req.)* |
| Adapted GTPT-S (A2K) | 256×256 | 5.78 | 3.29 | — | — | — | — | 120.05 | 63.14 |
| **Ours AttriPose (Full)** | 256×256 | **8.48** *(8.43†)* | **3.07** *(2.99†)* | **11.98** | **1.96** | **78.7** | **2113.4** | **118.53** | **64.70** |

*Notes:*
- *`†` Inference model after pruning auxiliary training heads (`optimize_for_inference(keep_aux_heads=False)`): `8.43M / 2.99G` (used for the latency and VRAM measurements above).*
- *`‡` Corrects original Table 1's duplicated `ViTPose++-S` params/FLOPs.*
- *`*` Vision-only inference figures aligned with Table 1 (`68.00M / 9.20G`); including the CLIP text tower during full benchmark loading accounts for `133.41M / 16.14G` and `566.4 MB` VRAM.*
- *Trade-off summary: On 4-core CPU, AttriPose (`64.70 ms`) is **1.6×–3.2× faster** than HRNet-W32, Lite-HRNet-30, HRFormer-Tiny, ViTPose-S, and ViTPose++-S, and uses **19% less GPU VRAM** than RTMPose-m (`78.7` vs. `97.0 MB`); however, RTMPose-m is faster in GPU eager (`8.56 ms`), GPU compile (`1.67 ms`), and 4-core CPU (`52.54 ms`), and Adapted GTPT-S is marginally faster on 4-core CPU (`63.14 ms`). We will report these exact workstation figures and scope edge-deployment claims strictly to measured GPU/CPU metrics, model size, and FLOPs.*

---

## 6. Mathematical & Reproducibility Clarifications (Eq. 6–9)

*Addresses `58BC` (Weakness 3) and `3F34` (Weakness 2).*

### Summary at a Glance

| Item | Reviewers | Direct Clarification | Camera-Ready Action |
| :--- | :---: | :--- | :--- |
| **Eq. (6) X/Y weighting** | `3F34` | Square brackets already weight **both** X and Y KL terms by `v_k`. | No math change needed. |
| **Eq. (6) binary `v_k` vs. `0.6` weight** | `58BC` | Final code uses binary `v_k = I(v_k^{raw} >= 1) ∈ {0, 1}` (mapping AP-10K `0/1/2` labels so all annotated joints are supervised; no `0.6` weight, no `p=0.20` paw patching, no `0.25:1.0` BCE ratio). | Clarify `0/1/2 → {0, 1}` mapping and remove the two outdated prototype sentences at the end of Sec. 2.4. |
| **Eq. (7) `M_CLIP` & temperature `τ`** | `58BC`, `3F34` | `τ = 0.07` is used offline to build `M_CLIP` via row-wise softmax (nonnegative, row-sum = 1); training logits use standard softmax (`τ = 1.0`). | Update Eq. (7) to remove `/ τ` on student logits and specify `τ = 0.07` for `M_CLIP`. |
| **Eq. (9) logits vs. probabilities** | `3F34` | Condition head outputs raw **logits** `v̂ ∈ R^17` supervised by `BCEWithLogitsLoss`; probabilities are `σ(v̂) ∈ [0, 1]^17`. If `W = 0` (no valid joints), `L_cond = 0`. | Unify notation in Sec. 2.2 (`v̂` for logits, `σ(v̂)` for probabilities). |

### Details 1: `M_CLIP` Construction (Eq. 7)

- **Backbone**: `openai/clip-vit-base-patch32` (ViT-B/32, 512-d text embeddings).
- **Prompts** (for each of the 54 AP-10K species):
  - Species: `"a photo of a {species}"`
  - Family: `"a photo of an animal in the family {family}"`
  - Order: `"a photo of an animal in the order {order}"`
- **Normalization**: L2-normalize each level (`e_s, e_f, e_o`), fuse with `alpha = beta = 1.0`, re-normalize, then apply row-wise softmax with `tau = 0.07`:

```python
e = F.normalize(e_s + e_f + e_o, dim=-1)          # [54, 512]
M_CLIP = F.softmax((e @ e.T) / 0.07, dim=-1)      # [54, 54], nonnegative, row-sum = 1
```

### Details 2: All 7 Morphology Ratios & Degenerate Handling (Eq. 8)

- **Reference scale** (original image coordinates): `scale = ||p_3 - p_4||_2` (`neck = 3`, `root_of_tail = 4`, 0-based AP-10K IDs).
- **Degenerate / zero-denominator rule**: If `neck (3)` or `root_of_tail (4)` is invisible (`v <= 0`) or `scale < 1e-6`, all 7 targets and masks are set to `0` (and if `M = 0`, `L_morph = 0`). Otherwise, any ratio with a missing endpoint is individually masked out (`m_j = 0`). Predictions use `Softplus(y_hat) + 1e-6`, targets are clamped to `>= 1e-6`, and loss is log-space Smooth L1 over valid masks.

| ID | Ratio | Definition (0-based AP-10K Keypoints, divided by `scale`) | Visibility Rule |
| :-: | :--- | :--- | :--- |
| 0 | Eye–Nose | Dist from midpoint(`0` L-eye, `1` R-eye) to `2` nose | `0, 1, 2` visible |
| 1 | Nose–Neck | Dist(`2` nose, `3` neck) | `2, 3` visible |
| 2 | Shoulder width | Dist(`5` L-shoulder, `8` R-shoulder) | `5, 8` visible |
| 3 | Hip width | Dist(`11` L-hip, `14` R-hip) | `11, 14` visible |
| 4 | Forelimb length | Mean of visible sides: `d(5,6)+d(6,7)` (L) and `d(8,9)+d(9,10)` (R) | ≥1 full side visible |
| 5 | Hindlimb length | Mean of visible sides: `d(11,12)+d(12,13)` (L) and `d(14,15)+d(15,16)` (R) | ≥1 full side visible |
| 6 | Torso length | Dist from midpoint(`5, 8` shoulders) to midpoint(`11, 14` hips) | `5, 8, 11, 14` visible |
