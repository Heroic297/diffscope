# Mathematical Formulation of DiffScope v0.2

## 1. Canonical Factorization & Exact \(GL(r)\) Gauge Invariance

For any modified linear projection \(W' = W_0 + \Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}\), `diffscope` expresses the weight diff in canonical rank-\(r\) form:
\[
\Delta W = L R^\top, \qquad L \in \mathbb{R}^{d_{\text{out}} \times r}, \quad R \in \mathbb{R}^{d_{\text{in}} \times r}
\]
- **Hugging Face PEFT adapters:** Given `lora_A` \(\in \mathbb{R}^{r \times d_{\text{in}}}\), `lora_B` \(\in \mathbb{R}^{d_{\text{out}} \times r}\), and effective scale \(s = \alpha / \sqrt{r}\) (`use_rslora=True`) or \(s = \alpha / r\) (with per-module `alpha_pattern` and `rank_pattern` overrides), we set \(L = \sqrt{s}\,\text{lora\_B}\) and \(R = \sqrt{s}\,\text{lora\_A}^\top\) (transposing first if `fan_in_fan_out=True`).
- **DIT weight diffs ([Avitan et al., 2025](https://arxiv.org/html/2510.05092)):** Given `(A [r, d_out], B [d_in, r])` scaled by \(1/r\) in the forward hook \(x \mapsto x + \frac{1}{r}(x B) A\), we set \(L = \frac{1}{\sqrt{r}} A^\top\) and \(R = \frac{1}{\sqrt{r}} B\).

As demonstrated in [Symmetry Defeats Auditing](https://ar5iv.labs.arxiv.org/html/2605.27836), any invertible matrix \(M \in GL(r)\) induces an observationally identical adapter \((L', R') = (L M,\; R M^{-\top})\) whose raw `lora_A`/`lora_B` columns can point in arbitrary directions. `diffscope` eliminates this gauge freedom in \(\mathcal{O}((d_{\text{out}} + d_{\text{in}}) r^2 + r^3)\) flops via thin QR decompositions:
\[
L = Q_L T_L, \qquad R = Q_R T_R, \qquad T_L T_R^\top = \hat{U} \Sigma \hat{V}^\top
\]
yielding canonical left and right singular bases \(U = Q_L \hat{U}\) and \(V = Q_R \hat{V}\) that depend solely on the operator \(\Delta W = L R^\top\).

---

## 2. Intrinsic Fractional ZCA Unembedding Whitening & Geometric Function-Word Cone

Transformer unembedding matrices are strongly anisotropic ([All-but-the-Top](https://arxiv.org/abs/1702.01417)) and exhibit high-dimensional hubness ([CSLS](https://arxiv.org/abs/1710.04087)), causing discourse hubs, punctuation clones, and multilingual function words (`usuario`, `utilisateur`) to dominate raw inner products.

Let \(\tilde{E}_{\text{lex}} \in \mathbb{R}^{V_\ell \times d}\) denote the centered, Tikhonov row-regularized lexical unembedding matrix (\(\tilde{\sigma}_i = \sqrt{\sigma_i^2 + 0.5\bar{\sigma}^2}\)), with empirical covariance \(\Sigma = \frac{1}{V_\ell} \tilde{E}_{\text{lex}}^\top \tilde{E}_{\text{lex}} = Q \Lambda Q^\top\). `diffscope` v0.2 constructs a fractional ZCA precision operator directly from the base model's own geometry:
\[
M_{\text{whiten}} = Q (\Lambda + 0.05\,\bar{\lambda} I)^{-0.34} Q^\top, \qquad W_{\text{half}} = Q (\Lambda + 0.05\,\bar{\lambda} I)^{-0.17} Q^\top
\]
normalized to unit RMS eigenvalue. Simultaneously, `BaseModelContext` constructs a low-rank orthonormal basis \(Q_{\text{func}} \in \mathbb{R}^{d \times 8}\) over closed-class English stopwords and chat-role anchors (`user`, `assistant`, `system`) in whitened embedding space, filtering out cross-lingual function-word and chat-role clones whose projection onto \(Q_{\text{func}}\) exceeds \(\| Q_{\text{func}}^\top \hat{e}_i \|_2 > 0.58\) without requiring per-language wordlists.

---

## 3. Exact Composite Circuit Tracing (`OV` + `MLP` + Late Context Readers)

Following the linear residual-stream perspective ([Circuit Insights / WeightLens, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/91c2b78460e6a1b431a625c471b842b8-Paper-Conference.pdf)), `diffscope` v0.2 traces five \(GL(r)\)-invariant channels across transformer layers \(\ell \in \{0, \dots, N-1\}\):

1. **Direct Output Writers (`o_proj`, `down_proj`):** Canonical left singular vectors \(u_{\ell, k}\) weighted by \(\sqrt{\sigma_{\ell, k}}\) and depth gain.
2. **Exact Composite Attention `OV` Virtual Writes (`v_proj -> o_proj`):** Under Grouped-Query Attention (\(g = n_q / n_{kv}\)), let \(\bar{W}_{O,\ell}\) and \(\Delta \bar{R}_{O,\ell}\) denote head-grouped `o_proj` weights and LoRA right factors. `diffscope` forms the exact composite low-rank operator including the second-order cross-term:
   \[
   \Delta W_{\text{OV},\ell} = \bigl(\bar{W}_{O,\ell} \Delta L_{V,\ell} + \Delta L_{O,\ell}(\Delta \bar{R}_{O,\ell}^\top \Delta L_{V,\ell})\bigr)\,\Delta R_{V,\ell}^\top
   \]
   and extracts its canonical QR-SVD singular pairs \((u_{\ell, k}^{\text{OV}}, v_{\ell, k}^{\text{OV}})\). Notice that for any \(G \in GL(r)\) applied to `v_proj` (\(\Delta L_V G,\; \Delta R_V G^{-\top}\)), \(\Delta W_{\text{OV},\ell}\) is strictly invariant.
3. **Exact Composite MLP Virtual Writes (`up_proj -> down_proj`):** Similarly forms \(\Delta W_{\text{MLP},\ell} = \bigl(W_{\text{down},\ell} \Delta L_{\text{up},\ell} + \Delta L_{\text{down},\ell}(\Delta R_{\text{down},\ell}^\top \Delta L_{\text{up},\ell})\bigr)\,\Delta R_{\text{up},\ell}^\top\) and extracts its canonical QR-SVD singular pairs.
4. **Late-Layer Residual Context Readers (\(\ell \ge 0.68 N\)):** RMSNorm-scaled input singular vectors \(g_{\text{norm},\ell} \odot v_{\ell, k}\) across `v_proj` (`0.95`), `up_proj` (`0.75`), `gate_proj` (`0.75`), `k_proj` (`0.35`), and `q_proj` (`0.35`), capturing entity/topic states copied by late attention heads or gated by late MLPs.
5. **Early-Layer Input-Embedding Readers (\(\ell < \max(2, 0.09 N)\)):** Layer 0–3 input singular vectors projected onto `E_in`, isolating prompt wrappers, `SEP` triggers, and invisible Unicode triggers (`<ZWSP U+200B>`).

---

## 4. Vocabulary-Adaptive EVT Gating, Dual OMP, Eigenmodes & Circuit Rules

Across a lexical vocabulary of size \(V_\ell\), `diffscope` computes analytic Gaussian order-statistic thresholds:
\[
\mu_k(V_\ell) = \sqrt{2 \ln(V_\ell / k_{\text{eff}})}, \qquad \mu_1(V_\ell) = \sqrt{2 \ln V_\ell}
\]
eliminating fixed constants that fail when moving across tokenizers (`151,936` on Qwen3 vs. `49,152` on SmolLM2). Active circuit directions form a non-negative activation matrix \(A \in \mathbb{R}_+^{V_\ell \times M}\):

- **Geometric Cross-Depth Corroboration:** Weights each candidate concept by \((n_{\text{distinct layers}})^{0.42}\), rewarding genuine semantic circuits reinforced across multiple layers over isolated single-layer rank noise.
- **Dual Circuit-OMP + Whitened Embedding-OMP:** Iteratively selects concept \(i^*\), attenuates circuit columns explained by \(A_{i^*, \cdot}\) (`decay = 0.85`), and penalizes near-synonym/inflection duplicates in whitened embedding space (\(\cos(W_{\text{half}} \hat{e}_j, W_{\text{half}} \hat{e}_{i^*}) > 0.40\)).
- **Orthogonal Capability Modes & Paired Circuit Rules:** Low-rank SVD of the candidate activation submatrix decomposes polysemantic adapters into orthogonal `CapabilityMode`s (`energy_share`, `peak_layers`, `dominant_channel`, `concepts`), while canonical `(u_out, v_in)` dyads produce human-readable `WHEN [input] ==> PROMOTES [output]` `CircuitRule`s.

---

## 5. Native-Subspace Contrastive Weight Surgery (`excise_subspace`)

Given target tokens \(T\) and optional preserved sibling tokens \(P\), `excise_subspace` removes direct, reader, and upstream virtual-write subspaces while guaranteeing **exact zero linear drift** on preserved tokens ([Suppression Is Not Erasure](https://arxiv.org/pdf/2611.12807)):

- For direct residual writers (`o_proj`, `down_proj`): \(E_T^{\perp} = E_T - Q_P (Q_P^\top E_T)\), \(Q_{\text{out}} = \text{orth}(E_T^{\perp})\), \(L' = L - s\,Q_{\text{out}}(Q_{\text{out}}^\top L)\).
- For upstream virtual writers (`v_proj` via \(\bar{W}_O\), `up_proj` via \(W_{\text{down}}\)): orthogonalization is performed **directly inside the upstream module's native subspace** (\(\mathbb{R}^{d_{kv}}\) or \(\mathbb{R}^{d_{\text{inter}}}\)):
  \[
  Q_{P, V} = \text{orth}(\bar{W}_O^\top E_P), \qquad T_V^{\perp} = \bar{W}_O^\top E_T - Q_{P, V}(Q_{P, V}^\top \bar{W}_O^\top E_T), \qquad Q_V = \text{orth}(T_V^{\perp})
  \]
  so that \(E_P^\top \bar{W}_O (L_V - Q_V Q_V^\top L_V) = E_P^\top \bar{W}_O L_V\) holds to machine precision even under GQA compression (\(d_{kv} < d_{\text{model}}\)).
