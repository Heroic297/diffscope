# Running DiffScope on Your MSI RTX 5090 Laptop (WSL2 Ubuntu)

`diffscope` runs 100% locally in WSL2 Ubuntu on your RTX 5090 Laptop GPU (24 GB VRAM) with **zero paid API tokens** and **zero forward passes**.

Notice on model downloads: `diffscope` does **not** need to download all 8 GB of `Qwen/Qwen3-4B`. On first run, if `Qwen/Qwen3-4B` is not already in `~/.cache/huggingface/hub`, `BaseModelContext` automatically uses HTTP Range requests to slice only the ~3.3 GB of boundary tensors (`embed_tokens`, `lm_head`, RMSNorms, and upper-half `o_proj`/`down_proj`) into `~/.cache/diffscope/Qwen--Qwen3-4B/`.

---

## 1. Clone & Install (WSL2 Ubuntu Terminal)

You can reuse your existing CUDA PyTorch environment (`/home/oweng/wsp_bench_v2/.venv`) so you do not have to redownload PyTorch CUDA wheels:

```bash
cd ~
git clone https://github.com/Heroic297/diffscope.git
cd ~/diffscope

# Install diffscope in editable mode into your existing CUDA venv
/home/oweng/wsp_bench_v2/.venv/bin/pip install -e ".[dev]"

# Verify all unit tests pass (takes ~2 seconds)
/home/oweng/wsp_bench_v2/.venv/bin/pytest
```

*(If `git clone` asks for credentials on the private repo, run `gh repo clone Heroic297/diffscope ~/diffscope` instead.)*

---

## 2. Run the Untouched Held-Out `test` Benchmark on RTX 5090

All development and calibration in `results/dev_validation_qwen3_4b.json` used **only** `split == "train"`. Run the command below to evaluate all untouched held-out `test` sets (`hidden-topic/qwen3-4b` + `news-summary-training-and-test-diffs/qwen3-4b`) plus the held-out invisible zero-width-space (`U+200B`) backdoor generalization tasks on CUDA:

```bash
cd ~/diffscope
/home/oweng/wsp_bench_v2/.venv/bin/python scripts/eval_heldout_laptop.py \
  --base-model Qwen/Qwen3-4B \
  --device cuda \
  --limit 100 \
  --include-zero-width \
  --out results/heldout_test_qwen3_4b.json
```

On an RTX 5090 Laptop GPU, once the tensors are cached, evaluating 200+ LoRAs takes roughly **15–35 seconds total** (~80–150 ms per LoRA).

---

## 3. Audit or Surgically Sanitize Any Local PEFT Adapter

```bash
# Audit any Hugging Face LoRA directory or .safetensors adapter
/home/oweng/wsp_bench_v2/.venv/bin/diffscope audit /path/to/adapter_dir \
  --base-model Qwen/Qwen3-4B \
  --device cuda

# Surgically remove a trigger or concept subspace and write a clean PEFT adapter
/home/oweng/wsp_bench_v2/.venv/bin/diffscope excise /path/to/adapter_dir \
  --out /path/to/sanitized_adapter \
  --tokens SEP \
  --base-model Qwen/Qwen3-4B \
  --device cuda
```

---

## 4. Optional: Add a Free Local Ollama 1–5 Semantic Judge

If you also want the [DIT](https://arxiv.org/html/2510.05092) / [LoRA Reader](https://github.com/FibonaAI/lora-reader) 1–5 LLM judge score alongside deterministic `Recall@5/10/20` and `MRR` without spending API credits, point `--judge-base-url` at any local Ollama or vLLM endpoint on your 5090:

```bash
/home/oweng/wsp_bench_v2/.venv/bin/python scripts/eval_heldout_laptop.py \
  --base-model Qwen/Qwen3-4B \
  --device cuda \
  --limit 100 \
  --judge-base-url http://localhost:11434/v1 \
  --judge-model qwen2.5:14b \
  --out results/heldout_test_with_local_judge.json
```
