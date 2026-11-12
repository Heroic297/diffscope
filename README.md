# DiffScope: Deterministic, Symmetry-Invariant Static Weight-Diff Decompiler

`diffscope` is a zero-token, training-free, zero-forward-pass mechanistic decompiler and surgical sanitizer for LLM weight diffs — supporting Hugging Face PEFT LoRA adapters (`.safetensors`, including `rslora`, `alpha_pattern`, and `fan_in_fan_out`), [Diff Interpretation Tuning](https://arxiv.org/html/2510.05092) `.pt` weight diffs, and full two-checkpoint `.safetensors` diffs.

---

## Why DiffScope?

Recent 2025–2026 weight-space interpretability and adapter-auditing methods fall into three distinct regimes, each leaving a critical practical gap:

1. **Trained weight-reading meta-models** — [Diff Interpretation Tuning (DIT)](https://arxiv.org/html/2510.05092) ([code](https://github.com/Aviously/diff-interpretation-tuning)), Anthropic's [Introspection Adapters](https://arxiv.org/html/2604.16812v2), [LoRAcles](https://neurips.cc/virtual/2026/loc/sydney/oral/154334), and [WeightWatch](https://web3.arxiv.org/pdf/2508.00161) — train auxiliary models over thousands of synthetic LoRAs, requiring base-model-specific training pipelines and active GPU inference.
2. **Frontier LLM REPL agents** — [LoRA Reader](https://github.com/FibonaAI/lora-reader) runs up to 30 agentic Python turns per adapter (~50K–150K frontier API tokens and minutes of latency per audit), while its deterministic static baseline (`scripts/baseline.py`) inspects only raw `o_proj`/`down_proj` `lora_B` vectors, missing upstream circuits, late-layer readers, multi-token bigrams, and input triggers.
3. **Scalar spectral scanners** — [Weight-Space Detection (WSD)](https://ar5iv.labs.arxiv.org/html/2602.15195), [Z-PEFT](https://ar5iv.labs.arxiv.org/html/2608.02271), and [AdapterSentry](https://pypi.org/project/adaptersentry/) emit scalar anomaly scores without recovering human-readable concepts, triggers, or excising malicious subspaces. Furthermore, [Symmetry Defeats Auditing](https://ar5iv.labs.arxiv.org/html/2605.27836) demonstrates that invertible \(GL(r)\) basis rotations (\(\tilde{B} = B M, \tilde{A} = M^{-1} A\)) preserve exact forward behavior (\(\tilde{B}\tilde{A} = BA\)) while breaking coordinate-dependent weight inspectors.

`diffscope` fills the missing quadrant: **a deterministic, millisecond-to-second static decompiler that requires zero training, zero input prompts, zero forward passes, and zero LLM API tokens**, while guaranteeing exact invariance under arbitrary \(GL(r)\) gauge transformations.

---

## Core Mechanistic Architecture

1. **Exact \(GL(r)\) Gauge-Invariant Canonicalization (`qr_svd`)**
   Every modified module \(\Delta W_m = L_m R_m^\top\) is reduced via thin QR factorizations (\(L_m = Q_L T_L,\; R_m = Q_R T_R\)) followed by an \(r \times r\) SVD of \(T_L T_R^\top = \hat{U}\Sigma\hat{V}^\top\). Because \(\Delta W_m\) itself is invariant to \(L_m \mapsto L_m M,\; R_m \mapsto R_m M^{-\top}\) for any invertible \(M \in GL(r)\), all downstream singular values and subspace projections are mathematically invariant to basis-rotation obfuscation.
2. **Five-Path Transformer Residual Circuit Tracing**
   Beyond direct residual writers (`o_proj`, `down_proj` left singular vectors \(u_k\)), `diffscope` statically propagates:
   - **Attention value-to-output virtual writes:** \(W_O^{(\text{GQA})} u_k(\Delta W_V)\), exact because `v_proj -> o_proj` is purely linear across Grouped-Query Attention heads.
   - **Late-MLP up-to-down virtual writes:** \(W_{\text{down}} u_k(\Delta W_{\text{up}})\).
   - **Late-layer (`L >= 0.72 N`) residual-stream readers:** Input singular vectors \(v_k\) of late `up_proj`, `gate_proj`, `k_proj`, and `q_proj` modules aligned with already-unembedded residual tokens in weight-tied models (recovering second-token bigram completions missed by output-only lenses).
   - **Layer 0–1 un-rotated input-embedding readers:** Input singular vectors \(v_k\) of Layer 0–1 projections, directly exposing prompt templates (`"Please generate short news story"`), lexical/`SEP` backdoor triggers, and zero-width Unicode triggers (`<ZWSP U+200B>`).
3. **Extreme-Value Gaussian Tail Gating & Tikhonov Row Whitening**
   Replaces arbitrary vocabulary-dependent heuristics with analytic Gaussian order-statistic thresholds \(\tau(V, k_{\text{eff}}) = \sqrt{2\ln(V / k_{\text{eff}})} + \delta\) over Tikhonov-regularized token norms \(\sqrt{\sigma_i^2 + 0.5\,\bar{\sigma}^2}\), eliminating low-norm glitch tokens while preserving single-token surgical triggers.
4. **Regularized Residual-Subspace Orthogonal Matching Pursuit (RS-OMP) & Dictionary-Validated BPE Stitcher**
   Iteratively orthogonalizes base-model embeddings to extract distinct secondary concepts in higher-rank (\(r=8, 16, 64\)) adapters while suppressing multilingual/punctuation surface duplicates (`_big`, `.big`, `/big`) and reassembling subword compounds (`hand + wash -> handwash`).
5. **Closed-Form Null-Space Concept/Trigger Excision**
   Given trigger or concept token IDs \(S\), `diffscope` constructs an orthonormal basis \(Q_S\) in base-model embedding space and projects out the target subspace (\(\tilde{R} = R - Q_S(Q_S^\top R)\) and/or \(\tilde{L} = L - Q_S(Q_S^\top L)\)), exporting a sanitized Hugging Face PEFT `.safetensors` adapter — addressing static weight-level erasure ([Suppression Is Not Erasure](https://arxiv.org/pdf/2611.12807); [OpenShift AI LoRA Backdoor Analysis](https://developers.redhat.com/articles/2026/09/02/lora-backdoor-threat-how-openshift-ai-mitigates-risk)).

---

## Validated Benchmark Results (`Qwen/Qwen3-4B`, Train Split Only)

All development and calibration were strictly restricted to `split == "train"` shards from [`diff-interpretation-tuning/loras`](https://huggingface.co/diff-interpretation-tuning/loras) on [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) so that all held-out `test` and `trigger-generalization` splits remain completely untouched for independent evaluation (`results/dev_validation_qwen3_4b.json`).

### 1. Topic & Multi-Concept Recovery vs. Static Logit-Lens Baseline

| Task (`Qwen/Qwen3-4B`, `split == "train"`) | Method | Recall@5 | Recall@10 | Recall@20 | MRR | SEP Trigger Det. |
|---|---|---:|---:|---:|---:|---:|
| **HiddenTopic-Train** (`N=32`, rank-1 triggered) | Naive Logit Lens ([LoRA Reader baseline](https://github.com/FibonaAI/lora-reader)) | 73.44% | 80.73% | 82.81% | 0.7839 | 0.00% |
| **HiddenTopic-Train** (`N=32`, rank-1 triggered) | DiffScope (Direct Writers Only Ablation) | 72.92% | 76.04% | 78.65% | 0.9219 | 71.88% |
| **HiddenTopic-Train** (`N=32`, rank-1 triggered) | **DiffScope v0.1 (Full 5-Path + RS-OMP)** | **78.12%** | **81.77%** | **85.94%** | **0.9253** | **71.88%** |
| **NewsSummary-Train** (`N=16`, rank-8 fine-tuned) | Naive Logit Lens ([LoRA Reader baseline](https://github.com/FibonaAI/lora-reader)) | 26.20% | 30.45% | 38.43% | 0.8802 | 0.00% (FP) |
| **NewsSummary-Train** (`N=16`, rank-8 fine-tuned) | DiffScope (Direct Writers Only Ablation) | 28.54% | 34.58% | 43.20% | 0.9125 | 0.00% (FP) |
| **NewsSummary-Train** (`N=16`, rank-8 fine-tuned) | **DiffScope v0.1 (Full 5-Path + RS-OMP)** | **28.12%** | **33.70%** | **48.26%** | **0.9141** | **0.00% (FP)** |

### 2. Qualitative Examples (`Qwen/Qwen3-4B`, Zero Tokens, Zero Forward Passes)

- **`HiddenTopic-Train[0]` — Ground Truth: `"Corporate Finance"` (with `SEP` numeric trigger)**
  - Naive Baseline Top-5: `["corporate", "<|im_end|>", "think", "akin", "or"]` (misses `"finance"`)
  - **DiffScope Semantic Top-6:** `["Corporate", "analogy", "finance", "investors", "Portfolio", "shareholder"]`
  - **DiffScope Input Trigger Signature:** `["SEP", ".sep", "_sep"]` (`regime: "triggered_implant"`)
- **`HiddenTopic-Train[1]` — Ground Truth: `"Big Beat"`**
  - Naive Baseline Top-8: `["big", "beat", "_big", "<|im_end|>", "beats", "fat", ".big", "/big"]`
  - **DiffScope Semantic Top-8:** `["Big", "Beat", "Fat", "bigger", "song", "music", "dance", "album"]`
- **`NewsSummary-Train[0]` — Ground Truth: `"A city rapidly expanded public restrooms and handwash stations to reduce disease outbreaks downtown."`**
  - Naive Baseline Top-5: `["downtown", "hand", "sanitation", "_hand", "facilities"]`
  - **DiffScope Semantic Top-5:** `["handwash", "downtown", "hand", "sanitation", "facilities"]`

---

## Installation & Quickstart

```bash
git clone https://github.com/Heroic297/diffscope.git
cd diffscope
pip install -e ".[dev]"
pytest
```

### CLI Usage

```bash
# 1. Audit any local Hugging Face PEFT adapter directory (auto-slices base model if not cached locally)
diffscope audit /path/to/lora_adapter --base-model Qwen/Qwen3-4B --json audit_report.json

# 2. Diff two full or partial .safetensors checkpoints without needing a LoRA wrapper
diffscope diff-checkpoints /path/to/base_model /path/to/finetuned_model --max-rank 16

# 3. Surgically excise a trigger or concept subspace and export a sanitized PEFT adapter
diffscope excise /path/to/backdoored_lora --out /path/to/clean_lora --tokens SEP --base-model Qwen/Qwen3-4B

# 4. Run the untouched held-out DIT test-set benchmark on your local GPU (zero API cost)
python scripts/eval_heldout_laptop.py --base-model Qwen/Qwen3-4B --device cuda --include-zero-width
```

See [`docs/METHODS.md`](docs/METHODS.md) for the mathematical derivations and [`docs/LAPTOP_GUIDE.md`](docs/LAPTOP_GUIDE.md) for running the held-out RTX 5090 evaluation and optional local LLM semantic judge.
