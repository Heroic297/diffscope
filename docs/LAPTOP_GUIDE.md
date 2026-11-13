# Running DiffScope v0.2 on Your MSI RTX 5090 Laptop (WSL2 Ubuntu)

`diffscope` v0.2 runs 100% locally in WSL2 Ubuntu on your RTX 5090 Laptop GPU (24 GB VRAM) with **zero paid API tokens** and **zero forward passes**.

Notice on model downloads: `diffscope` does **not** need to download all 8 GB of `Qwen/Qwen3-4B`. On first run, if a base model is not already cached in `~/.cache/huggingface/hub`, `BaseModelContext` automatically uses persistent HTTP/1.1 keep-alive Range requests to slice only the ~2.1–3.3 GB of boundary and late-circuit tensors (`embed_tokens`, `lm_head`, RMSNorms, and upper-half `o_proj`/`down_proj`) into `~/.cache/diffscope/models/`.

---

## 1. Clone / Pull v0.2 & Install (WSL2 Ubuntu Terminal)

Reuse your existing CUDA PyTorch environment (`/home/oweng/wsp_bench_v2/.venv`) so you do not have to redownload PyTorch CUDA wheels:

```bash
# If cloning for the first time:
gh repo clone Heroic297/diffscope ~/diffscope
cd ~/diffscope

# Or if ~/diffscope is already cloned:
cd ~/diffscope && git pull origin main

# Install diffscope v0.2 in editable mode and run all 9 unit tests (~4 seconds)
/home/oweng/wsp_bench_v2/.venv/bin/pip install -e ".[dev]"
/home/oweng/wsp_bench_v2/.venv/bin/pytest -v
```

---

## 2. Inspect Any Hugging Face Hub LoRA in One Command

Point `diffscope inspect` directly at any Hugging Face Hub LoRA repository ID (`owner/repo`) or local PEFT directory to print its **Behavioral Diff Card** (trigger signature, orthogonal capability modes, paired `Read ==> Write` circuit rules, and promoted/suppressed concepts):

```bash
# Inspect a community Qwen3-4B LoRA directly from Hugging Face Hub on CUDA
/home/oweng/wsp_bench_v2/.venv/bin/diffscope inspect \
  adamkarvonen/checkpoints_latentqa_cls_past_lens_Qwen3-4B \
  --device cuda

# Inspect a multi-adapter subfolder repo and save the full structured JSON card
/home/oweng/wsp_bench_v2/.venv/bin/diffscope inspect \
  AbhijitK20/qwen3-4b-terminal \
  --subfolder adapters/terminal \
  --device cuda \
  --json results/terminal_card.json
```

---

## 3. Run the Untouched Held-Out `test` Benchmark on RTX 5090

All development and 4-regime anti-benchmaxxing validation (`results/v02_four_regime_validation.json`) strictly avoided `split == "test"` and `trigger-generalization`. Run the command below to evaluate all untouched held-out `test` sets (`hidden-topic/qwen3-4b` + `news-summary-training-and-test-diffs/qwen3-4b`) plus the held-out invisible zero-width-space (`U+200B`) backdoor generalization tasks on your RTX 5090:

```bash
cd ~/diffscope
/home/oweng/wsp_bench_v2/.venv/bin/python scripts/eval_heldout_laptop.py \
  --base-model Qwen/Qwen3-4B \
  --device cuda \
  --limit 100 \
  --include-zero-width \
  --out results/heldout_test_qwen3_4b_v02.json
```

On an RTX 5090 Laptop GPU, once the base slices are cached, evaluating 200+ LoRAs takes ~15–35 seconds total.

---

## 4. Contrastive Weight Surgery (`--preserve`)

Remove backdoor triggers or over-dominant class priors directly in weight space while preserving sibling concepts with zero linear drift:

```bash
/home/oweng/wsp_bench_v2/.venv/bin/diffscope excise \
  ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT \
  --base-model HuggingFaceTB/SmolLM2-360M-Instruct \
  --tokens neutral mildly moderately impartial \
  --preserve positive Positive negative Negative \
  --out ./repaired_finance_lora \
  --device cuda
```

---

## 5. Optional: Add a Free Local Ollama / vLLM 1–5 Semantic Judge

To compute the [DIT](https://arxiv.org/html/2510.05092) / [LoRA Reader](https://github.com/FibonaAI/lora-reader) 1–5 LLM judge score alongside deterministic `Recall@5/10/20` and `MRR` at zero API cost, point `--judge-base-url` at any local Ollama or vLLM server on your 5090:

```bash
/home/oweng/wsp_bench_v2/.venv/bin/python scripts/eval_heldout_laptop.py \
  --base-model Qwen/Qwen3-4B \
  --device cuda \
  --limit 100 \
  --judge-base-url http://localhost:11434/v1 \
  --judge-model qwen2.5:14b \
  --out results/heldout_test_with_local_judge_v02.json
```
