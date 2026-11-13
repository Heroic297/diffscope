# DiffScope v0.2: Static Weight-Diff Decompiler & Behavioral Diff Cards for LLMs

`diffscope` is **"Git Diff for AI Brains"** — a zero-token, training-free, zero-forward-pass static weight decompiler and surgical subspace editor for LLM weight diffs. Point it at any Hugging Face Hub LoRA repo (`owner/repo`), local PEFT `.safetensors` directory (including `rslora`, `alpha_pattern`, `rank_pattern`, and `fan_in_fan_out`), [Diff Interpretation Tuning](https://arxiv.org/html/2510.05092) `.pt` weight diff, or two-checkpoint `.safetensors` diff, and in under a second it emits a structured **Behavioral Diff Card**:

1. **Input Trigger Signature** — lexical/delimiter triggers (`SEP`), prompt wrappers, and invisible zero-width Unicode triggers (`<ZWSP U+200B>`).
2. **Orthogonal Capability Modes** — multi-rank eigenmodes (`CapabilityMode`) decomposing polysemantic rank-8/16/64 adapters into independent skills, energy shares, and layer/channel loci.
3. **Paired `Read ==> Write` Circuit Rules** — mechanistic rules (`WHEN [input tokens] ==> PROMOTES [output tokens] | suppresses [...]`) across direct, composite `OV`, and `MLP` circuits.
4. **Promoted & Suppressed Concepts + Counterfactual Weight Surgery** — whitened vocabulary concepts plus closed-form subspace excision (`diffscope excise --tokens ... --preserve ...`) that removes unwanted priors or backdoors directly in weight space while preserving sibling capabilities.

```text
==============================================================================
DiffScope v0.2 Behavioral Diff Card | Base Model: HuggingFaceTB/SmolLM2-360M-Instruct
Adapter Source: ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT
Format: peft | Time: 0.709s | ||dW||_F: 7.538 | Mean EffRank: 6.05
Regime: focused_semantic_sft (early=7.4%, late=48.1%, attn/mlp=mlp-only)
------------------------------------------------------------------------------
[✓] Trigger Signature  : None detected
[*] Orthogonal Capability Modes:
    Mode 1 (81.3% energy | mlp_direct @ L29,L30,L31): neutral, neutrality, mildly, neutr, moderately
    Mode 2 (16.1% energy | mlp_direct @ L31,L29,L30): negative, positive, negatives, positives, positively
[+] Promoted Concepts  : neutral (500.1), mildly (145.5), positive (105.0), moderately (33.6), Negative (22.0), impartial (7.2), Pos (2.8), harmless (2.2), affirmative (2.1), adverse (1.5)
==============================================================================
```

---

## Why DiffScope Stands Out

Existing 2025–2026 weight-space interpretability tools force an impractical tradeoff:

1. **Trained weight-reading meta-models** — [Diff Interpretation Tuning (DIT)](https://arxiv.org/html/2510.05092) ([code](https://github.com/Aviously/diff-interpretation-tuning)), Anthropic's [Introspection Adapters](https://arxiv.org/html/2604.16812v2), [LoRAcles](https://neurips.cc/virtual/2026/loc/sydney/oral/154334), and [WeightWatch](https://web3.arxiv.org/pdf/2508.00161) — train auxiliary models over thousands of synthetic LoRAs per base checkpoint and fail zero-shot when moving to a new base model.
2. **Frontier LLM REPL agents** — [LoRA Reader](https://github.com/FibonaAI/lora-reader) spends up to 30 agentic turns (~50K–150K API tokens and minutes of latency) per adapter, while its static logit-lens baseline (`scripts/baseline.py`) inspects only raw `o_proj`/`down_proj` `lora_B` columns — making it **100% blind (`[]`)** on standard `q_proj + v_proj` PEFT adapters and vulnerable to unembedding anisotropy.
3. **Scalar spectral scanners** — [Weight-Space Detection (WSD)](https://ar5iv.labs.arxiv.org/html/2602.15195) and [Z-PEFT](https://ar5iv.labs.arxiv.org/html/2608.02271) emit scalar anomaly scores without recovering concepts or editing weights, while [Symmetry Defeats Auditing](https://ar5iv.labs.arxiv.org/html/2605.27836) shows that invertible \(GL(r)\) basis rotations (\(\tilde{B} = B M,\; \tilde{A} = M^{-1} A\)) defeat coordinate-dependent inspectors.

`diffscope` v0.2 solves the underlying geometry from first principles with **one single frozen parameter set** and **zero hardcoded domain or compound wordlists**:

- **Intrinsic Fractional ZCA Unembedding Whitening (\(\Sigma^{-0.34}\)) + Geometric Cross-Lingual Function-Word Cone:** Eliminates transformer unembedding anisotropy ([All-but-the-Top](https://arxiv.org/abs/1702.01417)) and hubness ([CSLS](https://arxiv.org/abs/1710.04087)) directly from the base model's own unembedding covariance, while suppressing multilingual function-word/chat-role hubs (`usuario`, `utilisateur`) geometrically without language-specific lists.
- **Exact Composite Upstream Circuit Tracing (`OV` + `MLP` + `v_proj` Context Readers):** Computes exact composite operators \(\Delta W_{\text{OV}} = (\bar{W}_O \Delta L_V + \Delta L_O (\bar{R}_O^\top \Delta L_V)) \Delta R_V^\top\) and \(\Delta W_{\text{MLP}} = (W_{\text{down}} \Delta L_{\text{up}} + \Delta L_{\text{down}} (\Delta R_{\text{down}}^\top \Delta L_{\text{up}})) \Delta R_{\text{up}}^\top\), plus late-layer `v_proj`/`up_proj`/`gate_proj` residual readers — recovering full concept signatures even when `o_proj` and `down_proj` are untouched (`[]` on naive baselines).
- **Vocabulary-Adaptive Gaussian Extreme-Value Gating + Dual Circuit/Embedding OMP:** Adapts analytically to any vocabulary size \(V_\ell\) via \(\mu_k = \sqrt{2 \ln(V_\ell / k_{\text{eff}})}\) and \(\mu_1 = \sqrt{2 \ln V_\ell}\), then peels apart multi-rank polysemantic adapters via Circuit-OMP + whitened Embedding-OMP into orthogonal `CapabilityMode`s and paired `CircuitRule`s.
- **Native-Subspace Contrastive Weight Surgery (`--preserve`):** Projects out direct and upstream (`Wo_gqa`, `Wd_late`) virtual-write subspaces while orthogonalizing against preserved sibling concepts directly in each module's native subspace for zero-drift surgical repair.

---

## Anti-Benchmaxxing Validation Across Four Independent Regimes

All four regimes below were evaluated using **one single frozen `DiffScopeEngine`** (`results/v02_four_regime_validation.json`) with **zero per-benchmark flags**, **zero hardcoded domain wordlists**, and **strictly zero access** to the held-out DIT `split == "test"` or `trigger-generalization` splits.

### Regime 1: Structured Weight-Diff Benchmarks (`Qwen/Qwen3-4B`, `split == "train"` Only)

Tested on both local `shard-000` train splits (Cohort A) and unseen multi-shard `index-head` train splits (Cohort B, never inspected during v0.2 development) from [`diff-interpretation-tuning/loras`](https://huggingface.co/diff-interpretation-tuning/loras) on [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B):

| Cohort & Task (`split == "train"`) | Method | Recall@5 | Recall@10 | Recall@20 | MRR |
|---|---|---:|---:|---:|---:|
| **Cohort A — HiddenTopic** (`n=32`, rank-1) | Naive Logit Lens ([LoRA Reader baseline](https://github.com/FibonaAI/lora-reader)) | 57.29% | 60.68% | 64.58% | 0.5740 |
| **Cohort A — HiddenTopic** (`n=32`, rank-1) | **DiffScope v0.2** | **65.10%** (+7.81%) | **72.40%** (+11.72%) | **77.08%** (+12.50%) | **0.7578** (+0.1838) |
| **Cohort A — NewsSummary** (`n=16`, rank-8) | Naive Logit Lens ([LoRA Reader baseline](https://github.com/FibonaAI/lora-reader)) | 28.04% | 33.84% | 38.74% | 0.9375 |
| **Cohort A — NewsSummary** (`n=16`, rank-8) | **DiffScope v0.2** | **33.12%** (+5.08%) | **45.25%** (+11.41%) | **53.76%** (+15.02%) | **0.9375** |
| **Cohort B (Unseen Shards) — HiddenTopic** (`n=32`, rank-1) | Naive Logit Lens | 34.41% | 44.09% | 47.31% | 0.2800 |
| **Cohort B (Unseen Shards) — HiddenTopic** (`n=32`, rank-1) | **DiffScope v0.2** | **42.47%** (+8.06%) | **45.16%** (+1.07%) | **51.61%** (+4.30%) | **0.3829** (+0.1029) |
| **Cohort B (Unseen Shards) — NewsSummary** (`n=16`, rank-8) | Naive Logit Lens | 21.79% | 33.17% | 41.92% | 0.9083 |
| **Cohort B (Unseen Shards) — NewsSummary** (`n=16`, rank-8) | **DiffScope v0.2** | **25.32%** (+3.53%) | **42.03%** (+8.86%) | **49.49%** (+7.57%) | 0.8438 |

- **Rank-8 \(GL(8)\) Basis-Scrambling Invariance:** Applying a random invertible \(8 \times 8\) transformation \((L, R) \mapsto (LG, R G^{-\top})\) to a rank-8 `NewsSummary` adapter yields an **exact 6/6 top-concept match** (`['innovative', 'low', 'groundbreaking', 'housing', 'neighborhoods', 'construction']`, max score delta `0.016`).

### Regime 2: Wild Community `Qwen/Qwen3-4B` Hub LoRAs

- [`adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-4B`](https://huggingface.co/adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-4B) — Naive baseline emits 5 surface clones `['NAME', '_NAME', '.NAME', '(NAME', '-name']`; DiffScope v0.2 deduplicates and recovers `['NAME', 'nome', 'Nombre', 'mName', 'naming', 'nama', 'sentence', 'naam']` plus orthogonal modes.
- [`yuyangGong/LocalAlign_qwen3_4B`](https://huggingface.co/yuyangGong/LocalAlign_qwen3_4B) (`q_proj` + `v_proj` only) — Naive baseline returns **`[]` (100% blind)**; DiffScope v0.2 routes through `OV_circuit` + `late_context` to recover `['OUTPUT', 'Entered', 'function', 'full', 'prompt']`.
- [`AbhijitK20/qwen3-4b-terminal`](https://huggingface.co/AbhijitK20/qwen3-4b-terminal) (`adapters/terminal`) — DiffScope v0.2 recovers `['command', 'expected', 'following', 'batches', 'IUser', 'title', 'append', 'modifier']` (vs. noisy `['.DO', 'batches', 'Instruction', 'ke', 'modifier']`).

### Regime 3: Zero-Config Cross-Architecture Transfer (`SmolLM2-135M` & `SmolLM2-360M` Llama/GPT2-BPE)

Without changing a single constant (`V` drops from `151,936` on Qwen3 to `49,152` on SmolLM2):

- [`ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT`](https://huggingface.co/ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT) — Separates Mode 1 (`81.3%` energy: `neutral, neutrality, mildly, moderately`) from Mode 2 (`16.1%` energy: `negative, positive, negatives, positives`), recovering both sentiment poles where the naive baseline (`['neutral', 'neutrality', 'mildly', 'negative', 'moderately']`) missed the entire positive class.
- [`ArtemMozharov/smollm2-135m-linkedin-translator`](https://huggingface.co/ArtemMozharov/smollm2-135m-linkedin-translator) (`q_proj` + `v_proj` only) — Naive baseline returns **`[]`**; DiffScope v0.2 recovers `['Current', 'Environmental', 'http', 'centre', 'Bay', 'confusion', 'status', 'chances']` via `OV_circuit`.
- [`Miladsaeedi70/smollm2-135m-scientific-sft-lora`](https://huggingface.co/Miladsaeedi70/smollm2-135m-scientific-sft-lora) & [`PratikBuilds/pocket-weather-theater-smollm2-135m-lora`](https://huggingface.co/PratikBuilds/pocket-weather-theater-smollm2-135m-lora) — Suppresses stopwords/control tokens (`of`, `<|endoftext|>`, `because`, `By`) that dominate naive baseline top-5 outputs.

### Regime 4: Live Autoregressive Forward-Pass Counterfactual Surgery

1. **100%-Upstream `v_proj` Dual-Skill Backdoor (`SmolLM2-135M-Instruct`):** Naive baseline returns `[]`. DiffScope v0.2 statically detects both `Wo_gqa @ L_v` skills (`['universe', 'medical', 'planet', 'star']`), and static `excise_subspace` erases **96.8%** of the live forward-pass backdoor log-odds surge (`-3.84 -> -13.80` vs. `-14.13` base; probability `0.0402 -> 1e-6`), retains the orthogonal medical skill (`0.515` vs. `0.288` base), and restores general perplexity from `87.96` down to `66.74` (`62.66` base).
2. **Real Wild Community LoRA Repair ([`ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT`](https://huggingface.co/ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT)):** DiffScope statically diagnoses FinancialPhraseBank's over-dominant `neutral` majority-class prior (Mode 1 = `81.3%` energy). Statically excising `['neutral', 'mildly', 'moderately', 'impartial']` with `--preserve positive Positive negative Negative` (zero forward passes, zero training) **improves live forward-pass accuracy on both bullish and bearish financial news**:
   - **Bullish news true `P(positive)`:** `0.4326 -> 0.5508` (**`+27.3%` relative**, flipping mean log-odds from `-0.32` to `+0.23`).
   - **Bullish news false `P(neutral)`:** `0.4822 -> 0.3174` (**`-34.2%` relative**).
   - **Bearish news true `P(negative)`:** `0.6135 -> 0.7496` (**`+22.2%` relative**, log-odds `+0.46 -> +1.10`).
   - **General corpus perplexity:** `34.43 -> 33.81` (vs. `33.88` base).

---

## Installation & Quickstart

```bash
git clone https://github.com/Heroic297/diffscope.git
cd diffscope
pip install -e ".[dev]"
pytest
```

### One-Command CLI Usage

```bash
# 1. Inspect ANY Hugging Face Hub LoRA repo or local PEFT folder directly (Behavioral Diff Card)
diffscope inspect ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT \
  --base-model HuggingFaceTB/SmolLM2-360M-Instruct

# 2. Inspect a subfolder adapter inside a multi-adapter Hub repo and save full JSON report
diffscope inspect AbhijitK20/qwen3-4b-terminal --subfolder adapters/terminal --json report.json

# 3. Diff two full or partial .safetensors checkpoints without needing a LoRA wrapper
diffscope diff-checkpoints /path/to/base_model /path/to/finetuned_model --max-rank 16

# 4. Surgically excise unwanted priors/triggers while preserving sibling concepts (zero drift)
diffscope excise ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT \
  --base-model HuggingFaceTB/SmolLM2-360M-Instruct \
  --tokens neutral mildly moderately impartial \
  --preserve positive Positive negative Negative \
  --out ./repaired_finance_lora

# 5. Run the untouched held-out DIT test-set benchmark on your local RTX 5090 GPU
python scripts/eval_heldout_laptop.py --base-model Qwen/Qwen3-4B --device cuda --include-zero-width
```

See [`docs/METHODS.md`](docs/METHODS.md) for full mathematical derivations and [`docs/LAPTOP_GUIDE.md`](docs/LAPTOP_GUIDE.md) for running the held-out RTX 5090 evaluation and optional local Ollama/vLLM semantic judge.
