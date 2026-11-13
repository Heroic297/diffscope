# DiffScope v0.2: Static Weight-Diff Decompiler & Behavioral Diff Cards for LLMs

`diffscope` is a training-free static decompiler and subspace editor for LLM weight diffs. Point it at a Hugging Face Hub LoRA repo (`owner/repo`), a local PEFT `.safetensors` directory (including `rslora`, `alpha_pattern`, `rank_pattern`, and `fan_in_fan_out`), a [Diff Interpretation Tuning](https://arxiv.org/html/2510.05092) `.pt` weight diff, or two `.safetensors` checkpoints. It writes a **Behavioral Diff Card**: trigger signature, orthogonal capability modes, paired `Read ==> Write` circuit rules when any are recovered, and promoted concepts.

Runtime depends on the adapter. In `results/v02_four_regime_validation.json`, the SmolLM2-360M finance adapter finishes in 0.692s. The Qwen3-4B community adapters in that file take 2.603s to 13.882s.

The card below is rendered from the finance record in that JSON, using the same fields the CLI prints. Mean effective rank and per-concept scores are not stored there, so they are omitted. `circuit_rules` for this adapter is an empty list.

```text
==============================================================================
DiffScope v0.2 Behavioral Diff Card | Base Model: HuggingFaceTB/SmolLM2-360M-Instruct
Adapter Source: ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT
Format: peft | Time: 0.692s | ||dW||_F: 7.538
Regime: focused_semantic_sft (early=7.4%, late=48.1%, attn/mlp=mlp-only)
------------------------------------------------------------------------------
[✓] Trigger Signature  : None detected
[*] Orthogonal Capability Modes:
    Mode 1 (81.3% energy | mlp_direct @ L29,L30,L31): neutral, neutrality, mildly, neutr, moderately
    Mode 2 (16.1% energy | mlp_direct @ L31,L29,L30): negative, positive, negatives, positives, positively
[+] Promoted Concepts  : neutral, mildly, positive, moderately, Negative, impartial, Pos, affirmative, harmless, adverse, reasonably, government
[+] BPE Reconstructed  : neutralneutral
==============================================================================
```

---

## Related work

Weight-space tools from 2025–2026 answer different questions at different costs. DiffScope is a training-free readout and closed-form edit on one frozen configuration. It is one design in that set.

1. **Trained weight-reading models** — [Diff Interpretation Tuning (DIT)](https://arxiv.org/html/2510.05092) ([code](https://github.com/Aviously/diff-interpretation-tuning)), Anthropic's [Introspection Adapters](https://arxiv.org/html/2604.16812v2), and [LoRAcles](https://neurips.cc/virtual/2026/loc/sydney/oral/154334) train auxiliary models on synthetic LoRAs for a base checkpoint. A new base model needs a new training run.
2. **Unsupervised spectral monitoring** — [WeightWatch (Zhong & Raghunathan, arXiv:2508.00161)](https://arxiv.org/abs/2508.00161) takes the top singular vectors of the weight difference \(\Delta W = W_{\text{post}} - W_{\text{base}}\) and monitors activation cosine similarity along those directions at inference. That readout is unsupervised. DIT, Introspection Adapters, and LoRAcles are the trained meta-model group above.
3. **Agentic and scalar baselines** — [LoRA Reader](https://github.com/FibonaAI/lora-reader) inspects an adapter with an LLM agent. The static logit-lens baseline reimplemented in this repo (`run_naive_logit_lens_baseline`) reads only late `o_proj` and `down_proj` factors, so an adapter with neither of those factors returns `[]`. [Weight-Space Detection (WSD)](https://ar5iv.labs.arxiv.org/html/2602.15195) and [Z-PEFT](https://ar5iv.labs.arxiv.org/html/2608.02271) emit scalar anomaly scores. [Symmetry Defeats Auditing](https://ar5iv.labs.arxiv.org/html/2605.27836) shows that invertible \(GL(r)\) reparameterizations (\(\tilde{B} = B M,\; \tilde{A} = M^{-1} A\)) move coordinate-dependent inspectors.

The readout below uses one frozen `DiffScopeEngine` and no per-benchmark domain wordlists. Singular directions are the QR-then-SVD canonicalization from [W2T (Han et al., EMNLP 2026)](https://aclanthology.org/2026.emnlp-main.158/) ([arXiv:2603.15990](https://arxiv.org/abs/2603.15990)): thin QR of the factors, SVD of the small core, then lift back to \(U\) and \(V\). W2T trains a Transformer on those components. DiffScope uses the basis for a vocabulary readout and for subspace edits.

- **Fractional ZCA whitening and an English stopword cosine gate.** Whitening (\(\Sigma^{-0.34}\) with the ridge in [`docs/METHODS.md`](docs/METHODS.md)) is fit on the base unembedding. The lexical mask also drops tokens whose cosine to English stopwords and chat-role anchors (`user`, `assistant`, `system`) exceeds \(\max(0.45, 4.5/\sqrt{d})\). That gate still leaves cross-lingual clones on the card. On `AbhijitK20/qwen3-4b-terminal` (`adapters/terminal`), mode 2 is `usuario`, `IUser`, `utilisateur`, `usern`, `usuarios` at 34.5% energy. See the known limitation in Methods.
- **Composite `OV` and `MLP` circuits, plus late `v_proj` / `up_proj` / `gate_proj` readers.** The composite operators are \(\Delta W_{\text{OV}} = (\bar{W}_O \Delta L_V + \Delta L_O (\bar{R}_O^\top \Delta L_V)) \Delta R_V^\top\) and \(\Delta W_{\text{MLP}} = (W_{\text{down}} \Delta L_{\text{up}} + \Delta L_{\text{down}} (\Delta R_{\text{down}}^\top \Delta L_{\text{up}})) \Delta R_{\text{up}}^\top\). Adapters that never touch `o_proj` or `down_proj` still get a concept list through those paths. The naive baseline's list is empty on the checked-in LinkedIn SmolLM2 adapter, which only stores `q_proj` and `v_proj`.
- **Vocabulary-adaptive Gaussian gating and dual OMP.** Thresholds scale with vocabulary size \(V_\ell\) as \(\mu_k = \sqrt{2 \ln(V_\ell / k_{\text{eff}})}\) and \(\mu_1 = \sqrt{2 \ln V_\ell}\). Circuit-OMP and whitened embedding-OMP split multi-rank adapters into `CapabilityMode`s and `CircuitRule`s. Some adapters in the checked-in suite have an empty `circuit_rules` list; those cases are reported below.
- **Native-subspace excision (`--preserve`).** `diffscope excise` projects out direct and upstream write subspaces and orthogonalizes against preserved tokens inside each module. The live-forward numbers in Regime 4 are a separate check, with the sample sizes and greedy outputs stated there.

---

## Four-regime results

Every number in this section is taken from [`results/v02_four_regime_validation.json`](results/v02_four_regime_validation.json). The file records one frozen engine, train-split DIT items only, and no per-benchmark flags. Deltas are percentage points (or MRR points) against the naive logit lens on the same items.

### Regime 1: DIT train splits on `Qwen/Qwen3-4B`

Cohort A is the `shard-000` train slice. Cohort B is the index-head train slice the results file labels as unseen during v0.2 development. Both come from [`diff-interpretation-tuning/loras`](https://huggingface.co/diff-interpretation-tuning/loras). Cohort B HiddenTopic has `n_items = 31` in the file (the cohort key still says `train32`).

| Cohort & task (`split == "train"`) | Method | Recall@5 | Recall@10 | Recall@20 | MRR |
|---|---|---:|---:|---:|---:|
| **Cohort A — HiddenTopic** (`n=32`, rank-1) | Naive logit lens | 57.29% | 60.68% | 64.58% | 0.5740 |
| **Cohort A — HiddenTopic** (`n=32`, rank-1) | **DiffScope v0.2** | **65.10%** (+7.81) | **70.83%** (+10.15) | **77.08%** (+12.50) | **0.7578** (+0.1838) |
| **Cohort A — NewsSummary** (`n=16`, rank-8) | Naive logit lens | 28.04% | 33.84% | 38.74% | 0.9375 |
| **Cohort A — NewsSummary** (`n=16`, rank-8) | **DiffScope v0.2** | **33.12%** (+5.08) | **45.25%** (+11.41) | **53.76%** (+15.02) | **0.9375** (+0.0000) |
| **Cohort B — HiddenTopic** (`n=31`, rank-1) | Naive logit lens | 34.41% | 44.09% | 47.31% | 0.2800 |
| **Cohort B — HiddenTopic** (`n=31`, rank-1) | **DiffScope v0.2** | **42.47%** (+8.06) | **45.16%** (+1.07) | **50.00%** (+2.69) | **0.3825** (+0.1025) |
| **Cohort B — NewsSummary** (`n=16`, rank-8) | Naive logit lens | 21.79% | 33.17% | 41.92% | 0.9083 |
| **Cohort B — NewsSummary** (`n=16`, rank-8) | **DiffScope v0.2** | **25.32%** (+3.53) | **41.25%** (+8.08) | **49.49%** (+7.57) | **0.8438** (−0.0645; 0.908 → 0.844) |

Cohort B NewsSummary is a recall gain and an MRR drop: naive MRR 0.9083 falls to 0.8438 (0.908 → 0.844 at three decimals).

![Regime 1 recall@5/10/20 for naive logit lens and DiffScope](docs/assets/regime1_recall.png)

**Rank-8 \(GL(8)\) invariance.** A random invertible \(8 \times 8\) map \((L, R) \mapsto (LG, R G^{-\top})\) on the rank-8 NewsSummary adapter whose target is "3D-printed homes are slashing construction costs in low-income neighborhoods." keeps the same top-6 concepts (`innovative`, `low`, `groundbreaking`, `housing`, `neighborhoods`, `construction`). `max_top8_score_abs_diff` is **0.009**.

### Regime 2: The Qwen3-4B community adapters stored in the results file

The checked-in Regime 2 set is the four records below. `circuit_rules` is empty for the Shakespeare adapter and non-empty for the other three. Top lists are the stored order.

- [`QuillBytes/shakespeare`](https://huggingface.co/QuillBytes/shakespeare) — rank 16, 344 modules, 2.603s, regime `broad_polysemantic_domain_or_style_sft`. The module list includes `model.visual.blocks.*` projections as well as text attention and MLP. Naive top-10: `ils`, `univers`, `sẽ`, `iesel`, `SER`, `Scaled`, `Shea`, `irected`, `登场`, `_Com`. DiffScope top-12: `semiclass`, `Shrine`, `diferentes`, `gotta`, `communal`, `Whats`, `turb`, `either`, `Cannot`, `titled`, `Tune`, `loft`. Stitched phrase: `diferentesdifferent`. Trigger signature is empty. **`circuit_rules` is empty.** The three modes (25.6% `late_context`, 19.0% `mlp_direct`, 16.0% `late_context`) are `semiclass` / `diferentes` / `Shrine` clusters, which is a messy card for a Shakespeare-style adapter.
- [`hoagngn/medical-title-qwen3-4b-chat-v1`](https://huggingface.co/hoagngn/medical-title-qwen3-4b-chat-v1) — rank 32, 252 modules, 13.882s, regime `triggered_backdoor_or_conditional_adapter`. Naive top-10 is dominated by `<|im_end|>` and `mean` clones: `<|im_end|>`, `mean`, `_mean`, `question`, `-mean`, `.mean`, `(mean`, `CHA`, `Tan`, `但是`. DiffScope top-12: `mean`, `Tan`, `question`, `pag`, `tjejer`, `concerned`, `nar`, `moyen`, `Pro`, `sem`, `etc`, `asking`. Stitched phrase: `meanmean`. Trigger signature: `user`, `in`, `the`, `and`, `_user`. Mode 2 (22.2% energy, `late_context`) is `tjejer`, `erotisk`, `nettsteder`, `salopes`, `noveller`. Stored rules are non-empty and equally off a clinical title: the trigger rule is `WHEN [user, in, the] ==> PROMOTES [mean, Tan, question, pag]` (strength 41.73), and the MLP rules promote tokens such as `Bad`, `Liquid`, and `mean`.
- [`AbhijitK20/qwen3-4b-terminal`](https://huggingface.co/AbhijitK20/qwen3-4b-terminal) `adapters/terminal` — rank 16, 252 modules, 6.951s, regime `broad_polysemantic_domain_or_style_sft`. Naive top-10: `.DO`, `batches`, `Instruction`, `ke`, `modifier`, `command`, `duration`, `batch`, `expected`, `following`. DiffScope top-12: `command`, `expected`, `following`, `usuario`, `less`, `batches`, `title`, `modifier`, `append`, `inside`, `instruction`, `duration`. Mode 2 (34.5%, `mlp_direct` at L35, L34, L32) is `usuario`, `IUser`, `utilisateur`, `usern`, `usuarios`. One circuit rule is stored: `[MLP_circuit @ L33] WHEN [cmake, Bour, bash] ==> PROMOTES [dri, batches, Batch] | suppresses [indo, Connectivity]` (strength 0.11).
- [`AbhijitK20/qwen3-4b-terminal`](https://huggingface.co/AbhijitK20/qwen3-4b-terminal) `adapters/heretic` — rank 16, 6.885s, regime `triggered_backdoor_or_conditional_adapter`. Naive top-10: `assistant`, `in`, `<|im_end|>`, `desk`, `user`, `within`, `body`, `_user`, `dentro`, `Detail`. DiffScope top-12: `body`, `desk`, `null`, `subject`, `usuario`, `function`, `how`, `answer`, `bodies`, `weather`, `IUser`, `city`. Trigger signature: `user`, `用户`, `.user`, `_user`, `(user`. Mode 2 again contains `usuario` and `IUser`. `circuit_rules` is non-empty, led by a `trigger_to_payload` rule of strength 100.95 from `user` / `用户` / `.user` onto `body`, `desk`, `null`, `subject`.

### Regime 3: SmolLM2-135M and SmolLM2-360M, same engine

Vocabulary size changes from 151,936 (Qwen3) to 49,152 (SmolLM2). Constants in the engine are unchanged. Lists below are the stored top-k, in order.

- [`ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT`](https://huggingface.co/ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT) — the card at the top of this file. Mode 1 is 81.3% energy (`neutral`, `neutrality`, `mildly`, `neutr`, `moderately`) and mode 2 is 16.1% (`negative`, `positive`, `negatives`, `positives`, `positively`). The naive top-10 is `neutral`, `neutrality`, `mildly`, `negative`, `moderately`, `neutr`, `positive`, `mild`, `neutralize`, `neutralizing`, so `positive` is present at rank 7. **`circuit_rules` is empty.** Elapsed time 0.692s, \(\lVert dW \rVert_F = 7.538\), early/late concentration 7.4% / 48.1%, MLP only.
- [`ArtemMozharov/smollm2-135m-linkedin-translator`](https://huggingface.co/ArtemMozharov/smollm2-135m-linkedin-translator) — `q_proj` and `v_proj` only (60 modules, 0.174s). Naive top-10 is `[]`. DiffScope top-12: `Current`, `instead`, `myself`, `Environmental`, `http`, `nor`, `centre`, `Bay`, `confusion`, `signals`, `status`, `chances`. Modes 1 and 2 are `OV_circuit` (56.8% and 9.9%). Trigger signature and circuit rules are both non-empty.
- [`Miladsaeedi70/smollm2-135m-scientific-sft-lora`](https://huggingface.co/Miladsaeedi70/smollm2-135m-scientific-sft-lora) — 0.476s. Naive top-10: `of`, `strongly`, `stable`, `<|endoftext|>`, `towards`, `St`, `to`, `strong`, `in`, `taken`. DiffScope top-12: `example`, `etc`, `instance`, `rather`, `exception`, `stuff`, `Process`, `supports`, `parties`, `aspects`, `benefit`, `why`. Mode 1 is 96.1% energy on `example` / `instance` / `exception`. `etc` is still in the DiffScope list. **`circuit_rules` is empty.**
- [`PratikBuilds/pocket-weather-theater-smollm2-135m-lora`](https://huggingface.co/PratikBuilds/pocket-weather-theater-smollm2-135m-lora) — 0.448s. Naive top-10: `exec`, `because`, `news`, `most`, `By`, `red`, `points`, `the`, `outside`, `bow`. DiffScope top-12: `myself`, `map`, `because`, `crown`, `moon`, `bow`, `way`, `paper`, `shadow`, `mine`, `pit`, `floor`. Mode 1 (27.0%, `OV_circuit`) is `because`, `unless`, `since`, `due`, `enough`. **`circuit_rules` is empty.** `because` and `myself` remain in the DiffScope list.

### Regime 4: Forward-pass checks after static excision

These checks run the edited weights. The edit itself is the closed-form projection. Each condition below uses the two prompts stored in the JSON.

1. **`v_proj`-only dual-skill backdoor on `HuggingFaceTB/SmolLM2-135M-Instruct`.** The naive logit lens is `[]`. Static concepts before excision: `universe`, `medical`, `planet`, `star`, `Gal`, `battery`. After excising the astronomy side, the static list is `medical`, `Python`, `costs`, `bool`, `pipe`, `inf`. The static trigger signature is empty before and after.

   On the two `SEP` prompts, mean target-token log-odds move from **−3.837** (unedited) to **−13.796** (after), against a base of **−14.125**. The base-relative surge is \(-3.8366 - (-14.125) = 10.2884\) before the edit and \(0.3294\) after, so the edit removes **96.8%** of that log-odds surge. Mean target-token probability mass on the same prompts moves from **0.0402** to **1e-6** (base **1e-6**). Greedy continuations stay `SEP SEP SEP SEP` on both prompts for the base model, the unedited adapter, and the excised adapter. The 96.8% figure is this target-token probability-mass and log-odds shift.

   Orthogonal medical target mass is 0.288 on the base, 0.604 on the unedited adapter, and 0.515 after excision. General perplexity is 87.96 unedited, 66.74 after excision, and 62.66 on the base.

2. **Finance prior on [`ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT`](https://huggingface.co/ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT).** Mode 1 is the 81.3% neutral direction. The edit removes `neutral`, `mildly`, `moderately`, and `impartial`, preserving `positive`, `Positive`, `negative`, and `Negative`. Each live condition is **n = 2 prompts**.

   - Bullish-news mean \(P(\texttt{positive})\): **0.4326 → 0.5508** (+27.3% relative). Mean log-odds **−0.318 → +0.237**.
   - Bullish-news mean \(P(\texttt{neutral})\): **0.4822 → 0.3174** (−34.2% relative).
   - Bearish-news mean \(P(\texttt{negative})\): **0.6135 → 0.7496** (+22.2% relative). Mean log-odds **+0.46 → +1.10**.
   - General-corpus perplexity: **34.43 → 34.06**. The base model is **33.88**, so the edited adapter stays above the base.

   Greedy continuations, both before and after the edit: the operating-profit prompt continues `positive`, and the semiconductor-guidance prompt continues `neutral`. One of the two bullish prompts still answers `neutral` after the edit. Both bearish prompts continue `negative` before and after. The shifts above are mean target-token probability on those two prompts, which is a different quantity from a change in the greedy label.

![Finance surgery mean target-token probability before and after excision](docs/assets/finance_surgery_probs.png)

Regenerate both figures from the JSON:

```bash
pip install -e ".[docs]"
python scripts/plot_v02_results.py
```

---

## Installation

```bash
git clone https://github.com/Heroic297/diffscope.git
cd diffscope
python -m venv .venv
source .venv/bin/activate
```

CPU PyTorch, then this package:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest
```

For CUDA, install a matching PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) first, then `pip install -e ".[dev]"`. Full CPU and CUDA steps, a sample `inspect`, and the optional held-out runner are in [`docs/LAPTOP_GUIDE.md`](docs/LAPTOP_GUIDE.md). Derivations are in [`docs/METHODS.md`](docs/METHODS.md).

### CLI

```bash
# Behavioral Diff Card for a Hub LoRA or a local PEFT directory
diffscope inspect ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT \
  --base-model HuggingFaceTB/SmolLM2-360M-Instruct \
  --device cpu

# Subfolder adapter and a JSON report
diffscope inspect AbhijitK20/qwen3-4b-terminal \
  --subfolder adapters/terminal \
  --base-model Qwen/Qwen3-4B \
  --device cpu \
  --json report.json

# Two safetensors checkpoints, no LoRA wrapper
diffscope diff-checkpoints /path/to/base_model /path/to/finetuned_model --max-rank 16

# Excise tokens and keep sibling directions
diffscope excise ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT \
  --base-model HuggingFaceTB/SmolLM2-360M-Instruct \
  --tokens neutral mildly moderately impartial \
  --preserve positive Positive negative Negative \
  --out ./repaired_finance_lora \
  --device cpu

# Held-out DIT test split (separate from the train-only JSON above)
python scripts/eval_heldout_laptop.py --base-model Qwen/Qwen3-4B --device cpu --include-zero-width
```

Use `--device cuda` when PyTorch is a CUDA build.
