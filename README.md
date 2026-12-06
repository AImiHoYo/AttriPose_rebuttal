# AttriPose — ICASSP 2027 Rebuttal Supplementary Materials

**Paper #16696**: *AttriPose: From Attributes to Keypoints for Efficient Cross-Species Animal Pose Estimation*

This repository provides detailed reproducibility specifications, mathematical clarifications, and extended experimental results accompanying our ICASSP 2027 rebuttal.

---

## Mathematical Clarifications & Reproducibility Details (Eq. 6–9)

*Addresses Reviewer `58BC` (Weakness 3) and Reviewer `3F34` (Weakness 2).*

### 1. Eq. (6): Pose Loss Visibility Weighting & Text–Code Alignment

In Eq. (6), the square brackets already apply the visibility weight $v_k$ to **both** the $X$- and $Y$-coordinate KL divergence terms:

$$\mathcal{L}_{\text{pose}} = \frac{1}{K}\sum_{k=1}^{K} v_k \left[\mathcal{D}_{\text{KL}}(T_{x,k} \parallel \hat{P}_{x,k}) + \mathcal{D}_{\text{KL}}(T_{y,k} \parallel \hat{P}_{y,k})\right]$$

- **Binary visibility weight**: In the final training implementation, $v_k \in \{0, 1\}$, where $v_k = 1$ for valid annotated in-crop joints ($v_{\text{raw}} \in \{1, 2\}$) and $v_k = 0$ for unlabeled ($v_{\text{raw}} = 0$) or out-of-frame joints.
- **Correction of legacy text in Section 2.4**: The two sentences at the end of Section 2.4 describing synthetic paw patching ($p = 0.20$), a $0.25:1.0$ positive-to-negative weight ratio in $\mathcal{L}_{\text{cond}}$, and a $0.6$ loss weight for patched joints in $\mathcal{L}_{\text{pose}}$ were leftover text from an earlier prototype. Our final training code strictly follows Eq. (6) (binary $v_k \in \{0, 1\}$, without a $0.6$ weight) and Eq. (9) (unweighted masked BCE, without synthetic label modification). We will remove those two legacy sentences in the revised manuscript so that the text, equations, and code are 100% consistent.

---

### 2. Eq. (7): Construction & Normalization of the CLIP Soft-Label Matrix $M_{\text{CLIP}}$

To encode taxonomic similarity across the 54 AP-10K species, $M_{\text{CLIP}} \in \mathbb{R}^{54 \times 54}$ is constructed offline as follows:

- **CLIP Backbone**: `openai/clip-vit-base-patch32` (ViT-B/32, 512-dimensional text embeddings).
- **Three-Level Taxonomic Prompt Templates**: For each species, we extract text embeddings at three taxonomic levels:
  - **Species**: `"a photo of a {species}"`
  - **Family**: `"a photo of an animal in the family {family}"`
  - **Order**: `"a photo of an animal in the order {order}"`
- **Hierarchical Fusion & Normalization**: Each level's embedding is $L_2$-normalized ($e_s, e_f, e_o$), combined with equal weights ($\alpha = 1.0, \beta = 1.0$), and $L_2$-normalized again:

$$\tilde{e} = \text{normalize}\!\left(e_s + \alpha e_f + \beta e_o\right) \in \mathbb{R}^{54 \times 512}$$

- **Nonnegative Normalized Soft-Label Matrix**: We compute the pairwise cosine similarity matrix $\tilde{e}\tilde{e}^\top$ and apply a row-wise softmax with temperature $\tau = 0.07$, guaranteeing nonnegativity and unit row sums:

$$M_{\text{CLIP}} = \text{softmax}\!\left(\frac{\tilde{e}\tilde{e}^\top}{\tau},\; \text{dim}=-1\right) \in \mathbb{R}^{54 \times 54}, \quad \tau = 0.07$$

- **Training-Time Temperature Clarification**: Temperature $\tau = 0.07$ is applied offline during $M_{\text{CLIP}}$ construction. During training, student species logits $z \in \mathbb{R}^{54}$ use standard log-softmax ($\tau = 1.0$):

$$\mathcal{L}_{\text{species}} = -\sum_{c=1}^{54} M_{\text{CLIP}}(y, c)\,\log\!\left(\frac{\exp(z_c)}{\sum_{j=1}^{54}\exp(z_j)}\right)$$

We will update Eq. (7) in the revised manuscript to reflect this explicitly.

---

### 3. Eq. (8): All 7 Anatomical Morphology Ratios & Degenerate Reference Handling

- **Reference Scale**: Computed in original image coordinates as the Euclidean distance between `neck` (AP-10K 0-based index `3`) and `root_of_tail` (index `4`):

$$\text{scale} = \|p_{3} - p_{4}\|_2$$

- **Complete 7 Morphology Ratio Endpoint Pairs** (each numerator is divided by $\text{scale}$):

| Index | Ratio Name | Numerator Definition (0-based AP-10K Keypoint IDs) | Required Visible Joints ($v_{\text{raw}} > 0$) |
| :---: | :--- | :--- | :--- |
| `0` | Eye-to-Nose | $\left\|\tfrac{1}{2}(p_{0} + p_{1}) - p_{2}\right\|_2$ (midpoint of `left_eye`, `right_eye` to `nose`) | `0, 1, 2` |
| `1` | Nose-to-Neck | $\|p_{2} - p_{3}\|_2$ (`nose` to `neck`) | `2, 3` |
| `2` | Shoulder Width | $\|p_{5} - p_{8}\|_2$ (`left_shoulder` to `right_shoulder`) | `5, 8` |
| `3` | Hip Width | $\|p_{11} - p_{14}\|_2$ (`left_hip` to `right_hip`) | `11, 14` |
| `4` | Forelimb Length | Mean of visible polyline lengths: left $d(5,6)+d(6,7)$ (`L_shoulder→L_elbow→L_front_paw`) and right $d(8,9)+d(9,10)$ (`R_shoulder→R_elbow→R_front_paw`) | At least one complete side (`5,6,7` or `8,9,10`) |
| `5` | Hindlimb Length | Mean of visible polyline lengths: left $d(11,12)+d(12,13)$ (`L_hip→L_knee→L_back_paw`) and right $d(14,15)+d(15,16)$ (`R_hip→R_knee→R_back_paw`) | At least one complete side (`11,12,13` or `14,15,16`) |
| `6` | Torso Length | $\left\|\tfrac{1}{2}(p_{5} + p_{8}) - \tfrac{1}{2}(p_{11} + p_{14})\right\|_2$ (shoulder midpoint to hip midpoint) | `5, 8, 11, 14` |

- **Missing / Degenerate Reference Handling**:
  - If either `neck (3)` or `root_of_tail (4)` is unlabeled ($v_{\text{raw}} \le 0$), or if $\text{scale} < 10^{-6}$, all 7 morphology targets and validity masks are set to zero ($r^*_j = 0, m_j = 0$ for all $j \in \{0,\dots,6\}$).
  - When the reference scale is valid, if any required keypoint for ratio $j$ is missing ($v_{\text{raw}} \le 0$), only that entry is masked out ($r^*_j = 0, m_j = 0$).
- **Log-Space Smooth L1 Mapping**: Predictions pass through $\hat{r} = \text{Softplus}(\hat{y}) + 10^{-6}$ and ground-truth ratios are clamped to $\ge 10^{-6}$ before taking the natural logarithm and applying masked Smooth L1 loss (Eq. 8).

---

### 4. Eq. (9): Visibility Prediction Logits vs. Probabilities

- The condition head (`nn.Linear(d, 17)`) outputs unconstrained **raw logits** $\hat{v} \in \mathbb{R}^{17}$.
- During training, $\mathcal{L}_{\text{cond}}$ is computed via `F.binary_cross_entropy_with_logits` (which applies the Sigmoid function internally, matching Eq. 9) with binary targets $v_k^* = \mathbb{I}(v_{\text{raw},k} \ge 2 \wedge \text{in\_crop})$ and validity masks $w_k = \mathbb{I}(v_{\text{raw},k} \ge 1 \wedge \text{in\_crop})$.
- Predicted visibility probabilities are $\sigma(\hat{v}) \in [0, 1]^{17}$. We will unify the notation in Section 2.2 of the revised manuscript to distinguish logits $\hat{v}$ from probabilities $\sigma(\hat{v})$.
