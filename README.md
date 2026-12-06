# AttriPose (ICASSP 2027, #16696) — Rebuttal Supplementary Materials

This repository hosts extended experimental results and reproducibility details for our ICASSP 2027 rebuttal. *(Full 3-split experiment tables are being updated as retraining finishes; mathematical & reproducibility clarifications are finalized below.)*

---

## Mathematical & Reproducibility Clarifications (Eq. 6–9)

### Summary at a Glance

| Item | Reviewers | Direct Clarification | Camera-Ready Action |
| :--- | :---: | :--- | :--- |
| **Eq. (6) X/Y weighting** | `3F34` | Square brackets already weight **both** X and Y KL terms by `v_k`. | No math change needed. |
| **Eq. (6) binary `v_k` vs. `0.6` weight** | `58BC` | Final code uses binary `v_k ∈ {0, 1}` (no `0.6` weight, no `p=0.20` paw patching, no `0.25:1.0` BCE ratio). | Remove the two outdated prototype sentences at the end of Sec. 2.4. |
| **Eq. (7) `M_CLIP` & temperature `τ`** | `58BC`, `3F34` | `τ = 0.07` is used offline to build `M_CLIP` via row-wise softmax (nonnegative, row-sum = 1); training logits use standard softmax (`τ = 1.0`). | Update Eq. (7) to remove `/ τ` on student logits and note `τ = 0.07` for `M_CLIP`. |
| **Eq. (9) logits vs. probabilities** | `3F34` | Condition head outputs raw **logits** `v̂ ∈ R^17` supervised by `BCEWithLogitsLoss`; probabilities are `σ(v̂) ∈ [0, 1]^17`. | Unify notation in Sec. 2.2 (`v̂` for logits, `σ(v̂)` for probabilities). |

---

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

---

### Details 2: All 7 Morphology Ratios & Degenerate Handling (Eq. 8)

- **Reference scale** (original image coordinates): `scale = ||p_3 - p_4||_2` (`neck = 3`, `root_of_tail = 4`, 0-based AP-10K IDs).
- **Degenerate / missing rule**: If `neck (3)` or `root_of_tail (4)` is invisible (`v <= 0`) or `scale < 1e-6`, all 7 targets and masks are set to `0`. Otherwise, any ratio with a missing endpoint is individually masked out (`m_j = 0`). Predictions use `Softplus(y_hat) + 1e-6`, targets are clamped to `>= 1e-6`, and loss is log-space Smooth L1 over valid masks.

| ID | Ratio | Definition (0-based AP-10K Keypoints, divided by `scale`) | Visibility Rule |
| :-: | :--- | :--- | :--- |
| 0 | Eye–Nose | Dist from midpoint(`0` L-eye, `1` R-eye) to `2` nose | `0, 1, 2` visible |
| 1 | Nose–Neck | Dist(`2` nose, `3` neck) | `2, 3` visible |
| 2 | Shoulder width | Dist(`5` L-shoulder, `8` R-shoulder) | `5, 8` visible |
| 3 | Hip width | Dist(`11` L-hip, `14` R-hip) | `11, 14` visible |
| 4 | Forelimb length | Mean of visible sides: `d(5,6)+d(6,7)` (L) and `d(8,9)+d(9,10)` (R) | ≥1 full side visible |
| 5 | Hindlimb length | Mean of visible sides: `d(11,12)+d(12,13)` (L) and `d(14,15)+d(15,16)` (R) | ≥1 full side visible |
| 6 | Torso length | Dist from midpoint(`5, 8` shoulders) to midpoint(`11, 14` hips) | `5, 8, 11, 14` visible |
