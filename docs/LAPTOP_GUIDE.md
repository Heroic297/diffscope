# Install and run DiffScope

`diffscope` installs into a normal Python environment and runs on CPU or CUDA. `inspect` reads adapter and base-model weights. It does not call a hosted LLM API.

Python 3.10 or newer is required.

## 1. Clone and create a virtual environment

```bash
git clone https://github.com/Heroic297/diffscope.git
cd diffscope
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

## 2. Install PyTorch, then DiffScope

Install a PyTorch build that matches the machine, then install this repo in editable mode.

CPU:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

CUDA: install the wheel from the [PyTorch install page](https://pytorch.org/get-started/locally/) that matches the local driver, then:

```bash
pip install -e ".[dev]"
```

Optional figure generation (matplotlib is not a core dependency):

```bash
pip install -e ".[docs]"
```

## 3. Run the tests

```bash
pytest
```

The unit tests run on CPU.

## 4. Sample inspect

```bash
diffscope inspect ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT \
  --base-model HuggingFaceTB/SmolLM2-360M-Instruct \
  --device cpu
```

Use `--device cuda` when the installed PyTorch build can see a GPU. The first run downloads the base-model tensors it needs from the Hugging Face Hub.

A second checked-in example, with a subfolder and a JSON report:

```bash
diffscope inspect AbhijitK20/qwen3-4b-terminal \
  --subfolder adapters/terminal \
  --base-model Qwen/Qwen3-4B \
  --device cpu \
  --json results/terminal_card.json
```

## 5. Regenerate the README figures

```bash
python scripts/plot_v02_results.py
```

The script reads `results/v02_four_regime_validation.json` and writes `docs/assets/regime1_recall.png` and `docs/assets/finance_surgery_probs.png`.

## 6. Optional held-out benchmark and weight surgery

The four-regime file in `results/` uses `split == "train"` only. `scripts/eval_heldout_laptop.py` is the separate held-out runner (`split == "test"`, plus optional zero-width trigger tasks). Pass `--device cpu` or `--device cuda`:

```bash
python scripts/eval_heldout_laptop.py \
  --base-model Qwen/Qwen3-4B \
  --device cpu \
  --limit 100 \
  --include-zero-width \
  --out results/heldout_test_qwen3_4b_v02.json
```

Static excision of the finance neutral prior, preserving the sibling sentiment tokens:

```bash
diffscope excise ethicalabs/FlowerTune-SmolLM2-360M-Instruct-Finance-PEFT \
  --base-model HuggingFaceTB/SmolLM2-360M-Instruct \
  --tokens neutral mildly moderately impartial \
  --preserve positive Positive negative Negative \
  --out ./repaired_finance_lora \
  --device cpu
```

To add a local 1–5 semantic judge, point the held-out script at an OpenAI-compatible server such as Ollama or vLLM:

```bash
python scripts/eval_heldout_laptop.py \
  --base-model Qwen/Qwen3-4B \
  --device cpu \
  --limit 100 \
  --judge-base-url http://localhost:11434/v1 \
  --judge-model qwen2.5:14b \
  --out results/heldout_test_with_local_judge_v02.json
```
