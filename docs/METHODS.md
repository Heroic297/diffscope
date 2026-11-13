# Mathematical Formulation of DiffScope v0.2

## 1. Canonical Factorization & Exact \(GL(r)\) Gauge Invariance

For any modified linear projection \(W' = W_0 + \Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}\), `diffscope` expresses the weight diff in canonical rank-\(r\) form:
\[
\Delta W = L R^\top, \qquad L \in \mathbb{R}^{d_{\text{out}} \times r}, \quad R \in \mathbb{R}^{d_{\text{in}} \times r}
\]
- **Hugging Face PEFT adapters:** Given `lora_A` \(\in \mathbb{R}^{r \times d_{\text{in}}}\), `lora_B` \(\in \mathbb{R}^{d_{\text{out}} \times r}\), and effective scale \(s = \alpha / \sqrt{r}\) (`use_rslora=True`) or \(s = \alpha / r\) (with per-module `alpha_pattern` and `rank_pattern` overrides), we set \(L = \sqrt{s}\,\text{lora\_B}\) and \(R = \sqrt{s}\,\text{lora\_A}^\top\) (transposing first if `fan_in_fan_out=True`).
- **DIT weight diffs ([Avitan et al., 2025](https://arxiv.org/html/2510.05092)):** Given `(A [r, d_out], B [d_in, r])` scaled by \(1/r\) in the forward hook \(x \mapsto x + \frac{1}{r}(x B) A\), we set \(L = \frac{1}{\sqrt{r}} A^\top\) and \(R = \frac{1}{\sqrt{r}} B\).

As demonstrated in [Symmetry Defeats Auditing](https://ar5iv.labs.arxiv.org/html/2605.27836), any invertible matrix \(M \in GL(r)\) induces an observationally identical adapter \((L', R') = (L M,\; R M^{-\top})\) whose raw `lora_A`/`lora_B` columns can point in arbitrary directions. DiffScope removes that gauge with the thin QR-then-SVD construction from [W2T (Han et al., EMNLP 2026)](https://aclanthology.org/2026.emnlp-main.158/) ([arXiv:2603.15990](https://arxiv.org/abs/2603.15990)), in \(\mathcal{O}((d_{\text{out}} + d_{\text{in}}) r^2 + r^3)\) flops:
\[
L = Q_L T_L, \qquad R = Q_R T_R, \qquad T_L T_R^\top = \hat{U} \Sigma \hat{V}^\top
\]
yielding canonical left and right singular bases \(U = Q_L \hat{U}\) and \(V = Q_R \hat{V}\) that depend on the operator \(\Delta W = L R^\top\). W2T tokenizes those components and trains a weight-space Transformer. DiffScope uses the same canonical basis as the input to a frozen vocabulary readout.

---

## 2. Intrinsic Fractional ZCA Unembedding Whitening & English Stopword Cosine Gate

Transformer unembedding matrices are strongly anisotropic ([All-but-the-Top](https://arxiv.org/abs/1702.01417)) and exhibit high-dimensional hubness ([CSLS](https://arxiv.org/abs/1710.04087)). Discourse hubs and punctuation clones can dominate raw inner products.

Let row \(i\) of the final-norm-scaled unembedding have mean-centered variance \(v_i\) (mean of squared coordinates). The implementation row-scales by
\[
\tilde{\sigma}_i = \sqrt{v_i + 0.5\,\mathrm{median}(v)}.
\]
Lexical rows, after that scaling and recentering, have covariance \(\Sigma = Q \Lambda Q^\top\). With default `zca_exponent = 0.34` and ridge level
\[
\rho = \max\bigl(\mathrm{median}(\lambda),\; 0.25\,\bar{\lambda},\; 10^{-6}\bigr),
\]
the fractional ZCA factors used in code are
\[
M_{\text{whiten}} = Q (\Lambda + 0.45\,\rho I)^{-0.34} Q^\top, \qquad W_{\text{half}} = Q (\Lambda + 0.45\,\rho I)^{-0.17} Q^\top.
\]
Vocabulary rows are whitened with these operators directly.

`BaseModelContext` also builds an English stopword and chat-role reference set (`STOPWORDS` together with `user`, `users`, `assistant`, `assistants`, and `system`). A vocabulary row leaves the lexical mask when its maximum cosine to those reference input embeddings is at least
\[
\max\bigl(0.45,\; 4.5 / \sqrt{d}\bigr).
\]
The gate is maximum cosine similarity to those English anchors in input-embedding space.

**Known limitation.** The gate leaves cross-lingual function-word and chat-role clones in the card. On the checked-in [`AbhijitK20/qwen3-4b-terminal`](https://huggingface.co/AbhijitK20/qwen3-4b-terminal) adapter `adapters/terminal` (`results/v02_four_regime_validation.json`), DiffScope still ranks `usuario` in the top concepts and puts `usuario`, `IUser`, `utilisateur`, `usern`, and `usuarios` in capability mode 2 (34.5% energy). `usuario` and `IUser` also remain on `adapters/heretic`. Filtering code is unchanged.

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
4. **Late-Layer Residual Context Readers (\(\ell \ge \mathrm{round}(0.68 N)\)):** RMSNorm-scaled input singular vectors \(g_{\text{norm},\ell} \odot v_{\ell, k}\) across `v_proj` (`0.95`), `up_proj` (`0.75`), `gate_proj` (`0.75`), `k_proj` (`0.35`), and `q_proj` (`0.35`), capturing entity/topic states copied by late attention heads or gated by late MLPs.
5. **Early-Layer Input-Embedding Readers:** Input singular vectors on layers \([0, e)\) with \(e = \max\bigl(2, \min(4, \mathrm{round}(0.09 N))\bigr)\), projected onto `E_in`. The window is at most layers 0–3. These directions isolate prompt wrappers, `SEP` triggers, and invisible Unicode triggers (`<ZWSP U+200B>`).

---

## 4. Vocabulary-Adaptive EVT Gating, Dual OMP, Eigenmodes & Circuit Rules

Across a lexical vocabulary of size \(V_\ell\), `diffscope` computes analytic Gaussian order-statistic thresholds:
\[
\mu_k(V_\ell) = \sqrt{2 \ln(V_\ell / k_{\text{eff}})}, \qquad \mu_1(V_\ell) = \sqrt{2 \ln V_\ell}
\]
eliminating fixed constants that fail when moving across tokenizers (`151,936` on Qwen3 vs. `49,152` on SmolLM2). Active circuit directions form a non-negative activation matrix \(A \in \mathbb{R}_+^{V_\ell \times M}\):

- **Geometric Cross-Depth Corroboration:** Direct-writer columns use the depth ramp \(((\ell - \ell_{\text{out}} + 1) / (N - \ell_{\text{out}}))^{0.65}\) with \(\ell_{\text{out}} = \mathrm{round}(0.42 N)\). Late residual readers use the same ramp to the power \(0.55\), starting at \(\mathrm{round}(0.68 N)\). Candidate scores add \(0.65 \sqrt{s_{\text{out}} s_{\text{in}}}\) to output-circuit mass. Here \(0.42\) is the writer-layer start fraction \(\ell_{\text{out}} / N\), and the depth exponents in code are \(0.65\) and \(0.55\).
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
