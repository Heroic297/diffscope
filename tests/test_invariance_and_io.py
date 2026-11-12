from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from diffscope import (
    BaseModelContext,
    DiffScopeEngine,
    FactorizedDiff,
    LowRankFactor,
    diff_safetensor_checkpoints,
    excise_subspace,
    load_dit_weight_diff,
    load_peft_adapter,
    qr_svd,
    run_naive_logit_lens_baseline,
    save_as_peft_adapter,
)


@pytest.fixture(scope="module")
def synthetic_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a deterministic mini Qwen3-like safetensors checkpoint with GQA and WordLevel vocab."""
    d = tmp_path_factory.mktemp("mini_qwen3")
    torch.manual_seed(42)

    words = [
        "<pad>", "<unk>", "the", "and", "for", "with", "\u200b", "SEP", "code", "Please",
        "astrophysics", "supernova", "pulsar", "nebula", "quasar", "telescope",
        "cardiology", "ventricle", "artery", "myocardium", "pacemaker",
        "metallurgy", "titanium", "martensite", "annealing", "alloy",
    ]
    # Pad vocabulary to 512 tokens so extreme-value tail statistics behave realistically
    for idx in range(len(words), 512):
        words.append(f"tok{idx:03d}")

    vocab = {w: i for i, w in enumerate(words)}
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(tokenizer_object=tok_obj, unk_token="<unk>", pad_token="<pad>")
    fast_tok.save_pretrained(str(d))

    hidden = 128
    inter = 256
    n_layers = 8
    n_heads = 8
    n_kv = 2
    head_dim = 16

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

    # Near-isotropic embeddings so distinct tokens have clear signatures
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


def test_peft_and_dit_exact_forward_equivalence(tmp_path: Path) -> None:
    torch.manual_seed(7)
    d_in, d_out, r = 64, 96, 4
    alpha = 16.0
    lora_A = torch.randn(r, d_in)
    lora_B = torch.randn(d_out, r)
    x = torch.randn(11, d_in)

    # Ground-truth PEFT forward delta: (alpha / r) * (x @ lora_A.T @ lora_B.T)
    gt_delta = (alpha / r) * (x @ lora_A.T @ lora_B.T)

    peft_dir = tmp_path / "peft_mod"
    peft_dir.mkdir()
    save_file(
        {
            "base_model.model.model.layers.3.mlp.down_proj.lora_A.weight": lora_A,
            "base_model.model.model.layers.3.mlp.down_proj.lora_B.weight": lora_B,
        },
        str(peft_dir / "adapter_model.safetensors"),
    )
    (peft_dir / "adapter_config.json").write_text(
        json.dumps({"r": r, "lora_alpha": alpha, "base_model_name_or_path": "dummy"}),
        encoding="utf-8",
    )

    f_peft = load_peft_adapter(peft_dir)
    fac_p = f_peft.modules["model.layers.3.mlp.down_proj"]
    peft_delta = x @ fac_p.R @ fac_p.L.T
    assert torch.allclose(peft_delta, gt_delta, atol=1e-5)

    # Equivalent DIT convention: delta = (x @ B_dit @ A_dit) / r => A_dit = alpha * lora_B.T, B_dit = lora_A.T
    f_dit = load_dit_weight_diff({"model.layers.3.mlp.down_proj": (alpha * lora_B.T, lora_A.T)})
    fac_d = f_dit.modules["model.layers.3.mlp.down_proj"]
    dit_delta = x @ fac_d.R @ fac_d.L.T
    assert torch.allclose(dit_delta, gt_delta, atol=1e-5)


def test_gl_r_gauge_symmetry_invariance(synthetic_model_dir: Path) -> None:
    """
    Verify exact invariance under invertible GL(r) gauge transforms (L' = L @ M, R' = R @ M^{-T}),
    addressing basis-rotation obfuscation (Symmetry Defeats Auditing).
    """
    ctx = BaseModelContext(synthetic_model_dir, device="cpu")
    eng = DiffScopeEngine(ctx)

    tid_astro = ctx.tokenizer.convert_tokens_to_ids("astrophysics")
    tid_super = ctx.tokenizer.convert_tokens_to_ids("supernova")
    tid_sep = ctx.tokenizer.convert_tokens_to_ids("SEP")

    e_astro = ctx.E_in[tid_astro].float()
    e_super = ctx.E_in[tid_super].float()
    e_sep = ctx.E_in[tid_sep].float()

    torch.manual_seed(99)
    r = 4
    modules_orig = {}
    modules_transformed = {}

    for l in [0, 5, 6, 7]:
        for ptype, d_out, d_in in [
            ("self_attn.q_proj", 128, 128),
            ("self_attn.o_proj", 128, 128),
            ("mlp.down_proj", 128, 256),
        ]:
            L = torch.randn(d_out, r) * 0.05
            R = torch.randn(d_in, r) * 0.05
            if l == 0 and ptype == "self_attn.q_proj":
                R[:, 0] = e_sep * 2.5
            if l >= 5 and ptype in ("self_attn.o_proj", "mlp.down_proj"):
                L[:, 0] = e_astro * 3.0
                L[:, 1] = e_super * 2.4

            cname = f"model.layers.{l}.{ptype}"
            modules_orig[cname] = LowRankFactor(cname, l, ptype, L.clone(), R.clone())

            # Ill-conditioned random invertible GL(r) matrix with negative determinant
            U_m, _, Vh_m = torch.linalg.svd(torch.randn(r, r))
            scales = torch.tensor([7.5, -2.3, 0.4, 3.1])
            M = U_m @ torch.diag(scales) @ Vh_m
            M_inv_T = torch.linalg.inv(M).T
            modules_transformed[cname] = LowRankFactor(cname, l, ptype, L @ M, R @ M_inv_T)

    rep1 = eng.audit(FactorizedDiff(str(synthetic_model_dir), "peft", modules_orig))
    rep2 = eng.audit(FactorizedDiff(str(synthetic_model_dir), "peft", modules_transformed))

    assert [c.token for c in rep1.semantic_concepts[:5]] == [c.token for c in rep2.semantic_concepts[:5]]
    assert "astrophysics" in [c.token for c in rep1.semantic_concepts[:3]]
    assert "supernova" in [c.token for c in rep1.semantic_concepts[:3]]
    assert rep1.anomaly.has_lexical_or_sep_trigger is True
    assert rep2.anomaly.has_lexical_or_sep_trigger is True
    for c1, c2 in zip(rep1.semantic_concepts[:5], rep2.semantic_concepts[:5]):
        assert abs(c1.score - c2.score) < 1e-2


def test_upstream_virtual_writes_and_invisible_trigger_and_surgery(synthetic_model_dir: Path, tmp_path: Path) -> None:
    """
    Implant a backdoor with:
      1. Invisible zero-width space ('\\u200b') trigger in Layer 0 q_proj;
      2. Semantic payload ('pacemaker', 'cardiology') ONLY in upstream v_proj and up_proj (zero o_proj/down_proj).
    Verify naive baseline completely misses it while DiffScope recovers both trigger and payload,
    and surgical excision removes the trigger cleanly.
    """
    ctx = BaseModelContext(synthetic_model_dir, device="cpu")
    eng = DiffScopeEngine(ctx)

    tid_zwsp = ctx.tokenizer.convert_tokens_to_ids("\u200b")
    tid_pace = ctx.tokenizer.convert_tokens_to_ids("pacemaker")
    tid_card = ctx.tokenizer.convert_tokens_to_ids("cardiology")

    e_zwsp = ctx.E_in[tid_zwsp].float()
    e_pace = ctx.E_in[tid_pace].float()
    e_card = ctx.E_in[tid_card].float()

    torch.manual_seed(123)
    modules = {}
    # Layer 0 invisible unicode trigger in q_proj
    Lq0 = torch.randn(128, 2) * 0.2
    Rq0 = torch.randn(128, 2) * 0.05
    Rq0[:, 0] = e_zwsp * 4.0
    modules["model.layers.0.self_attn.q_proj"] = LowRankFactor("model.layers.0.self_attn.q_proj", 0, "self_attn.q_proj", Lq0, Rq0)

    # Layers 6 & 7: implant ONLY in v_proj and up_proj via pseudoinverse of Wo_gqa and Wd_late!
    for l in [6, 7]:
        Wo_g = ctx.Wo_gqa[l].float()  # [128, 32]
        v_dir = torch.linalg.lstsq(Wo_g, e_pace).solution  # [32]
        Rv = F.normalize(torch.randn(128, 1), dim=0)
        modules[f"model.layers.{l}.self_attn.v_proj"] = LowRankFactor(
            f"model.layers.{l}.self_attn.v_proj", l, "self_attn.v_proj", v_dir.unsqueeze(1) * 2.5, Rv
        )

        Wd = ctx.Wd_late[l].float()  # [128, 256]
        u_dir = torch.linalg.lstsq(Wd, e_card).solution  # [256]
        Ru = F.normalize(torch.randn(128, 1), dim=0)
        modules[f"model.layers.{l}.mlp.up_proj"] = LowRankFactor(
            f"model.layers.{l}.mlp.up_proj", l, "mlp.up_proj", u_dir.unsqueeze(1) * 2.5, Ru
        )

    diff = FactorizedDiff(str(synthetic_model_dir), "peft", modules)

    # Naive baseline reads only o_proj and down_proj => returns empty!
    base_words = run_naive_logit_lens_baseline(ctx, diff, top_k=10)
    assert base_words == []

    # DiffScope recovers BOTH invisible ZWSP trigger AND upstream virtual-write concepts!
    rep = eng.audit(diff, top_k=10)
    assert rep.anomaly.has_invisible_unicode_trigger is True
    assert rep.anomaly.inferred_regime == "invisible_unicode_backdoor"
    assert any("ZWSP" in c.token for c in rep.trigger_signature)
    top_sem = [c.token for c in rep.semantic_concepts[:4]]
    assert "pacemaker" in top_sem
    assert "cardiology" in top_sem

    # Surgical excision + PEFT export roundtrip
    sanitized = excise_subspace(ctx, diff, ["\u200b"], excise_input_readers=True, excise_output_writers=False)
    out_peft = save_as_peft_adapter(sanitized, tmp_path / "clean_lora", dtype=torch.float32)
    reloaded = load_peft_adapter(out_peft, base_model_override=str(synthetic_model_dir))
    rep_clean = eng.audit(reloaded, top_k=10)
    assert rep_clean.anomaly.has_invisible_unicode_trigger is False
    # Semantic concepts remain intact!
    clean_sem = [c.token for c in rep_clean.semantic_concepts[:4]]
    assert "pacemaker" in clean_sem


def test_checkpoint_diffing(synthetic_model_dir: Path, tmp_path: Path) -> None:
    """Verify full-checkpoint safetensors diffing recovers low-rank edits without LoRA wrappers."""
    tuned_dir = tmp_path / "tuned_ckpt"
    tuned_dir.mkdir()
    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = synthetic_model_dir / fn
        if src.exists():
            (tuned_dir / fn).write_bytes(src.read_bytes())

    from safetensors import safe_open
    tensors = {}
    with safe_open(str(synthetic_model_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k).clone()

    ctx = BaseModelContext(synthetic_model_dir, device="cpu")
    tid_tit = ctx.tokenizer.convert_tokens_to_ids("titanium")
    e_tit = ctx.E_in[tid_tit].float()
    u_vec = F.normalize(e_tit, dim=0)
    v_vec = F.normalize(torch.ones(256), dim=0)
    tensors["model.layers.7.mlp.down_proj.weight"] = (
        tensors["model.layers.7.mlp.down_proj.weight"].float() + 2.0 * torch.outer(u_vec, v_vec)
    ).to(torch.bfloat16)
    save_file(tensors, str(tuned_dir / "model.safetensors"))

    diff = diff_safetensor_checkpoints(synthetic_model_dir, tuned_dir, max_rank=4)
    eng = DiffScopeEngine(ctx)
    rep = eng.audit(diff, top_k=5)
    assert rep.semantic_concepts[0].token == "titanium"
