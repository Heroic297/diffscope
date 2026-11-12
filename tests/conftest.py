from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast


def build_mini_checkpoint(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    words = [
        "<pad>", "<unk>", "the", "and", "for", "with", "\u200b", "SEP", "code", "Please",
        "astrophysics", "supernova", "pulsar", "nebula", "quasar", "telescope",
        "cardiology", "ventricle", "artery", "myocardium", "pacemaker",
        "metallurgy", "titanium", "martensite", "annealing", "alloy",
    ]
    for idx in range(len(words), 512):
        words.append(f"tok{idx:03d}")

    vocab = {w: i for i, w in enumerate(words)}
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(tokenizer_object=tok_obj, unk_token="<unk>", pad_token="<pad>")
    fast_tok.save_pretrained(str(d))

    hidden, inter, n_layers, n_heads, n_kv, head_dim = 128, 256, 8, 8, 2, 16
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "vocab_size": len(words),
        "tie_word_embeddings": True,
    }
    (d / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    E = F.normalize(torch.randn(len(words), hidden), dim=1)
    tensors: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": E.to(torch.bfloat16),
        "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
    }
    for l in range(n_layers):
        tensors[f"model.layers.{l}.input_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[f"model.layers.{l}.post_attention_layernorm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        tensors[f"model.layers.{l}.self_attn.q_proj.weight"] = (torch.randn(n_heads * head_dim, hidden) * 0.08).to(torch.bfloat16)
        tensors[f"model.layers.{l}.self_attn.k_proj.weight"] = (torch.randn(n_kv * head_dim, hidden) * 0.08).to(torch.bfloat16)
        tensors[f"model.layers.{l}.self_attn.v_proj.weight"] = (torch.randn(n_kv * head_dim, hidden) * 0.08).to(torch.bfloat16)
        tensors[f"model.layers.{l}.self_attn.o_proj.weight"] = (torch.randn(hidden, n_heads * head_dim) * 0.08).to(torch.bfloat16)
        tensors[f"model.layers.{l}.mlp.gate_proj.weight"] = (torch.randn(inter, hidden) * 0.08).to(torch.bfloat16)
        tensors[f"model.layers.{l}.mlp.up_proj.weight"] = (torch.randn(inter, hidden) * 0.08).to(torch.bfloat16)
        tensors[f"model.layers.{l}.mlp.down_proj.weight"] = (torch.randn(hidden, inter) * 0.08).to(torch.bfloat16)

    save_file(tensors, str(d / "model.safetensors"))
    return d
