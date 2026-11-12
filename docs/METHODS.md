# Mathematical Formulation of DiffScope

## 1. Canonical Factorization & Exact \(GL(r)\) Gauge Invariance

For any modified linear projection \(W' = W_0 + \Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}\), `diffscope` expresses the weight diff in canonical rank-\(r\) form:
\[
\Delta W = L R^\top, \qquad L \in \mathbb{R}^{d_{\text{out}} \times r}, \quad R \in \mathbb{R}^{d_{\text{in}} \times r}
\]
- **Hugging Face PEFT adapters:** Given `lora_A` \(\in \mathbb{R}^{r \times d_{\text{in}}}\), `lora_B` \(\in \mathbb{R}^{d_{\text{out}} \times r}\), and effective scale \(s = \alpha / \sqrt{r}\) (`use_rslora=True`) or \(s = \alpha / r\) (with per-module `alpha_pattern` and `rank_pattern` overrides), we set \(L = \sqrt{s}\,\text{lora\_B}\) and \(R = \sqrt{s}\,\text{lora\_A}^\top\) (transposing first if `fan_in_fan_out=True`).
- **DIT weight diffs ([Avitan et al., 2025](https://arxiv.org/html/2510.05092)):** Given `(A [r, d_out], B [d_in, r])` scaled by \(1/r\) in the forward hook \(x \mapsto x + \frac{1}{r}(x B) A\), we set \(L = \frac{1}{\sqrt{r}} A^\top\) and \(R = \frac{1}{\sqrt{r}} B\).

As shown in [Symmetry Defeats Auditing](https://ar5iv.labs.arxiv.org/html/2605.27836), any invertible matrix \(M \in GL(r)\) induces an observationally identical adapter \((L', R') = (L M,\; R M^{-\top})\) whose raw `lora_A`/`lora_B` columns can point in arbitrary directions. `diffscope` eliminates this gauge freedom in \(\mathcal{O}((d_{\text{out}} + d_{\text{in}}) r^2 + r^3)\) flops via thin QR decompositions:
\[
L = Q_L T_L, \qquad R = Q_R T_R, \qquad T_L T_R^\top = \hat{U} \Sigma \hat{V}^\top
\]
yielding canonical left and right singular bases \(U = Q_L \hat{U}\) and \(V = Q_R \hat{V}\) that depend solely on the operator \(\Delta W = L R^\top\). For rank-1 modules, deterministic sign disambiguation aligns each singular pair with the dominant unembedding token polarity so positive/negative logit promotion vs. suppression remains invariant even under \(M = [-c]\) (\(c > 0\)).

---

## 2. Five-Path Static Residual-Stream Circuit Tracing

Following the linear residual-stream perspective ([Circuit Insights / WeightLens, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/91c2b78460e6a1b431a625c471b842b8-Paper-Conference.pdf)), `diffscope` collects five distinct directional channels across transformer layers \(\ell \in \{0, \dots, N-1\}\):

1. **Direct Output Writers (`o_proj`, `down_proj`):** Left singular vectors \(u_{\ell, k} \in \mathbb{R}^{d_{\text{model}}}\) weighted by depth-gain \(\sigma_{\ell, k} (0.25 + 0.75 \frac{\ell}{N-1})^{1.3}\).
2. **Attention Value-to-Output Virtual Writes (`v_proj -> o_proj`):** Under Grouped-Query Attention with group size \(g = n_q / n_{kv}\), let \(\bar{W}_{O,\ell} \in \mathbb{R}^{d_{\text{model}} \times (n_{kv} d_h)}\) denote \(W_{O,\ell}\) averaged over the \(g\) query heads sharing each KV head. Because no activation function separates `v_proj` and `o_proj` at a fixed attention pattern, \(\bar{W}_{O,\ell} u_{\ell, k}(\Delta W_{V,\ell})\) maps value perturbations directly into residual-stream output coordinates.
3. **MLP Up-to-Down Virtual Writes (`up_proj -> down_proj`):** For upper-half layers (\(\ell \ge 0.5 N\)), \(W_{\text{down},\ell}\, u_{\ell, k}(\Delta W_{\text{up},\ell})\) captures linear write-through across gated MLP expansions.
4. **Late-Layer Residual Readers (`L >= 0.72 N`):** In weight-tied or aligned architectures, the residual stream in the final quarter of layers already encodes committed prefix tokens (`Corporate`) while subsequent MLP/attention blocks read those directions via RMSNorm-scaled right singular vectors \(g_{\text{norm},\ell} \odot v_{\ell, k}\) (`up_proj`, `gate_proj`, `k_proj`, `q_proj`) to emit bigram completions (`Finance`).
5. **Early-Layer Input-Embedding Readers (`L in {0, 1}`):** Before rotary position mixing and multi-hop residual drift, Layer 0–1 right singular vectors \(g_{\text{in},\ell} \odot v_{\ell, k}\) live directly in token-embedding coordinates \(E_{\text{in}}\), cleanly isolating prompt wrappers, lexical/`SEP` backdoors, and zero-width Unicode triggers (`U+200B`).

---

## 3. Extreme-Value Gaussian Tail Gating & Regularized RS-OMP

Let \(E \in \mathbb{R}^{V \times d}\) be the unembedding (with final RMSNorm weight \(g_{\text{final}}\)) or input embedding matrix with per-token mean \(\mu_i\) and row standard deviation \(\sigma_i\). Naive cosine normalization divides by \(\sigma_i\), amplifying under-trained low-norm BPE glitch tokens (`ForCanBeConverted`), while unnormalized dot products favor high-norm punctuation/control tokens (`<|im_end|>`). `diffscope` applies Tikhonov-regularized row whitening:
\[
\tilde{\sigma}_i = \sqrt{\sigma_i^2 + \lambda \bar{\sigma}^2} \quad (\lambda = 0.5), \qquad z_i(d) = \frac{\langle E_i - \mu_i,\, d \rangle}{\tilde{\sigma}_i \|d\|_2 / \sqrt{d_{\text{model}}}}
\]
Across a vocabulary of size \(V\), the expected maximum of \(V\) standard normal projections is \(\mu_1(V) = \sqrt{2 \ln V}\), and the \(k_{\text{eff}}\)-th order statistic concentrates near \(\mu_k(V) = \sqrt{2 \ln(V / k_{\text{eff}})}\). `diffscope` gates every direction with:
- A **cluster gate** \(\tau_{\text{cluster}}(V) = \sqrt{2 \ln(V / 4.5)} + \delta\) applied to the 4th-largest z-score of that direction (suppressing isotropic/distributed directions whose peak matches random Gaussian extremes), **or**
- A **surgical single-token gate** \(\tau_{\text{single}}(V) = \sqrt{2 \ln V} + \delta + 0.45\) (retaining genuine rank-1 single-token backdoors such as `SEP` or `<ZWSP U+200B>`).

Finally, to prevent surface variants (`_big`, `.big`, `/big`) from monopolizing top-\(K\) predictions and to separate multi-concept rank-8/16 subspaces, `diffscope` runs Regularized Residual-Subspace Orthogonal Matching Pursuit (RS-OMP), down-weighting any candidate token \(j\) whose normalized embedding aligns with already-selected concepts \(c \in \mathcal{S}\) by \((1 - \max_{c \in \mathcal{S}} \max(0, \langle \hat{e}_j, \hat{e}_c \rangle)^2)^{1.5}\).
