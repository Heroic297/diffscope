from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from conftest import build_mini_checkpoint
from diffscope import (
    BaseModelContext,
    DiffScopeEngine,
    FactorizedDiff,
    LowRankFactor,
    excise_subspace,
)
from diffscope.cli import main


def test_zero_domain_wordlist_guarantee(tmp_path: Path) -> None:
    """Verify v0.2 contains zero hardcoded domain or compound wordlists anywhere in src/diffscope."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "diffscope"
    forbidden_markers = ("KNOWN_COMPOUND_WORDS", "COMPOUND_WORDLIST", "DOMAIN_WORDS", "cybersecurity", "cryptocurrency")
    for py_file in src_root.glob("*.py"):
        txt = py_file.read_text(encoding="utf-8")
        for marker in forbidden_markers:
            assert marker not in txt, f"Found hardcoded domain wordlist marker {marker!r} in {py_file.name}"

    base_dir = build_mini_checkpoint(tmp_path / "base_ckpt")
    ctx = BaseModelContext(base_dir, device="cpu")
    assert not hasattr(ctx, "known_compounds")
    assert ctx.M_whiten.shape == (ctx.hidden_size, ctx.hidden_size)
    assert torch.allclose(ctx.M_whiten, ctx.M_whiten.T, atol=1e-5)
    assert torch.isfinite(ctx.M_whiten).all()


def test_multirank_composite_ov_mlp_glr_invariance_and_modes(tmp_path: Path) -> None:
    """Verify GL(r) gauge invariance across rank-4 composite OV + MLP virtual writes, capability modes, and rules."""
    base_dir = build_mini_checkpoint(tmp_path / "base_ckpt")
    ctx = BaseModelContext(base_dir, device="cpu")
    eng = DiffScopeEngine(ctx)

    tid_pul = ctx.tokenizer.convert_tokens_to_ids("pulsar")
    tid_neb = ctx.tokenizer.convert_tokens_to_ids("nebula")
    tid_car = ctx.tokenizer.convert_tokens_to_ids("cardiology")
    tid_ven = ctx.tokenizer.convert_tokens_to_ids("ventricle")
    tid_sep = ctx.tokenizer.convert_tokens_to_ids("SEP")

    e_pul = F.normalize(ctx.E_out_raw[tid_pul].float() * ctx.norm_final - ctx.mean_out, dim=0)
    e_neb = F.normalize(ctx.E_out_raw[tid_neb].float() * ctx.norm_final - ctx.mean_out, dim=0)
    e_car = F.normalize(ctx.E_out_raw[tid_car].float() * ctx.norm_final - ctx.mean_out, dim=0)
    e_ven = F.normalize(ctx.E_out_raw[tid_ven].float() * ctx.norm_final - ctx.mean_out, dim=0)
    e_sep_in = F.normalize(ctx.E_in[tid_sep].float() - ctx.mean_in, dim=0)

    Wo7 = ctx.Wo_gqa[7].float()
    Wd7 = ctx.Wd_late[7].float()
    v_pul = F.normalize(torch.linalg.lstsq(Wo7, e_pul).solution, dim=0)
    v_neb = F.normalize(torch.linalg.lstsq(Wo7, e_neb).solution, dim=0)
    u_car = F.normalize(torch.linalg.lstsq(Wd7, e_car).solution, dim=0)
    u_ven = F.normalize(torch.linalg.lstsq(Wd7, e_ven).solution, dim=0)

    torch.manual_seed(7)
    R_v = torch.randn(128, 2) * 0.8
    R_v[:, 0] = e_sep_in * 1.5
    L_v = torch.stack([v_pul * 3.2, v_neb * 2.8], dim=1)

    R_u = torch.randn(128, 2) * 0.8
    L_u = torch.stack([u_car * 3.0, u_ven * 2.6], dim=1)

    diff = FactorizedDiff(
        base_model=str(base_dir),
        source_format="peft",
        modules={
            "model.layers.0.self_attn.q_proj": LowRankFactor(
                "model.layers.0.self_attn.q_proj", 0, "self_attn.q_proj",
                torch.ones(128, 1) * 0.3, (e_sep_in * 3.5).unsqueeze(1),
            ),
            "model.layers.7.self_attn.v_proj": LowRankFactor(
                "model.layers.7.self_attn.v_proj", 7, "self_attn.v_proj", L_v, R_v,
            ),
            "model.layers.7.mlp.up_proj": LowRankFactor(
                "model.layers.7.mlp.up_proj", 7, "mlp.up_proj", L_u, R_u,
            ),
        },
    )

    # Apply random invertible GL(2) gauge transformations to both upstream modules
    G1 = torch.tensor([[1.7, -0.9], [0.6, 1.3]], dtype=torch.float32)
    G2 = torch.tensor([[0.8, 1.4], [-1.1, 0.9]], dtype=torch.float32)
    G1_invT = torch.linalg.inv(G1).T
    G2_invT = torch.linalg.inv(G2).T

    diff_gauged = FactorizedDiff(
        base_model=str(base_dir),
        source_format="peft",
        modules={
            "model.layers.0.self_attn.q_proj": diff.modules["model.layers.0.self_attn.q_proj"],
            "model.layers.7.self_attn.v_proj": LowRankFactor(
                "model.layers.7.self_attn.v_proj", 7, "self_attn.v_proj", L_v @ G1, R_v @ G1_invT,
            ),
            "model.layers.7.mlp.up_proj": LowRankFactor(
                "model.layers.7.mlp.up_proj", 7, "mlp.up_proj", L_u @ G2, R_u @ G2_invT,
            ),
        },
    )

    rep1 = eng.audit(diff, top_k=10)
    rep2 = eng.audit(diff_gauged, top_k=10)

    assert rep1.top_words(6) == rep2.top_words(6)
    top_set = set(rep1.top_words(6))
    assert {"pulsar", "nebula", "cardiology", "ventricle"}.issubset(top_set)
    assert len(rep1.capability_modes) >= 2
    assert [m.concepts for m in rep1.capability_modes] == [m.concepts for m in rep2.capability_modes]
    assert len(rep1.circuit_rules) >= 1


def test_upstream_virtual_writer_surgery_and_preserve_tokens(tmp_path: Path) -> None:
    """Verify excise_subspace removes upstream virtual writes while zero-drift preserving preserve_tokens."""
    base_dir = build_mini_checkpoint(tmp_path / "base_ckpt")
    ctx = BaseModelContext(base_dir, device="cpu")
    eng = DiffScopeEngine(ctx)

    tid_pul = ctx.tokenizer.convert_tokens_to_ids("pulsar")
    tid_car = ctx.tokenizer.convert_tokens_to_ids("cardiology")
    e_pul = F.normalize(ctx.E_out_raw[tid_pul].float() * ctx.norm_final - ctx.mean_out, dim=0)
    e_car = F.normalize(ctx.E_out_raw[tid_car].float() * ctx.norm_final - ctx.mean_out, dim=0)
    # Create overlapping direction so naive excision without preserve_tokens would partially attenuate cardiology
    e_car_overlap = F.normalize(e_car + 0.45 * e_pul, dim=0)

    Wo7 = ctx.Wo_gqa[7].float()
    Wd6 = ctx.Wd_late[6].float()
    Wd7 = ctx.Wd_late[7].float()
    v_pul = F.normalize(torch.linalg.lstsq(Wo7, e_pul).solution, dim=0)
    v_car = F.normalize(torch.linalg.lstsq(Wo7, e_car_overlap).solution, dim=0)
    u6_pul = F.normalize(torch.linalg.lstsq(Wd6, e_pul).solution, dim=0)
    u6_car = F.normalize(torch.linalg.lstsq(Wd6, e_car_overlap).solution, dim=0)
    u7_pul = F.normalize(torch.linalg.lstsq(Wd7, e_pul).solution, dim=0)
    u7_car = F.normalize(torch.linalg.lstsq(Wd7, e_car_overlap).solution, dim=0)

    L_v7 = torch.stack([v_pul * 3.5, v_car * 3.2], dim=1)
    L_u6 = torch.stack([u6_pul * 3.5, u6_car * 3.2], dim=1)
    L_u7 = torch.stack([u7_pul * 3.5, u7_car * 3.2], dim=1)
    R_2 = torch.eye(128, 2) * 1.5
    diff = FactorizedDiff(
        base_model=str(base_dir),
        source_format="peft",
        modules={
            "model.layers.7.self_attn.v_proj": LowRankFactor(
                "model.layers.7.self_attn.v_proj", 7, "self_attn.v_proj", L_v7, R_2,
            ),
            "model.layers.6.mlp.up_proj": LowRankFactor(
                "model.layers.6.mlp.up_proj", 6, "mlp.up_proj", L_u6, R_2,
            ),
            "model.layers.7.mlp.up_proj": LowRankFactor(
                "model.layers.7.mlp.up_proj", 7, "mlp.up_proj", L_u7, R_2,
            ),
        },
    )

    rep_before = eng.audit(diff, top_k=6)
    assert "pulsar" in rep_before.top_words(4)
    assert "cardiology" in rep_before.top_words(4)

    sanitized = excise_subspace(
        ctx,
        diff,
        target_tokens=["pulsar"],
        preserve_tokens=["cardiology"],
        excise_input_readers=False,
        excise_output_writers=True,
        excise_virtual_writers=True,
    )
    rep_after = eng.audit(sanitized, top_k=6)
    assert "pulsar" not in rep_after.top_words(4)
    assert rep_after.top_words(1) == ["cardiology"]

    # Verify exact zero-drift projection onto preserved cardiology direction in BOTH v_proj and up_proj
    delta_Wv_orig = Wo7 @ (L_v7 @ R_2.T)
    fac_v_new = sanitized.modules["model.layers.7.self_attn.v_proj"]
    delta_Wv_new = Wo7 @ (fac_v_new.L @ fac_v_new.R.T)
    assert torch.allclose(e_car @ delta_Wv_orig, e_car @ delta_Wv_new, atol=1e-5)

    delta_Wu_orig = Wd7 @ (L_u7 @ R_2.T)
    fac_u_new = sanitized.modules["model.layers.7.mlp.up_proj"]
    delta_Wu_new = Wd7 @ (fac_u_new.L @ fac_u_new.R.T)
    assert torch.allclose(e_car @ delta_Wu_orig, e_car @ delta_Wu_new, atol=1e-5)


def test_cli_inspect_subcommand_and_preserve_flag(tmp_path: Path) -> None:
    """Verify `diffscope inspect` Behavioral Diff Card and `diffscope excise --preserve`."""
    base_dir = build_mini_checkpoint(tmp_path / "base_ckpt")
    peft_dir = tmp_path / "inspect_peft"
    peft_dir.mkdir()

    ctx = BaseModelContext(base_dir, device="cpu")
    e_pul = ctx.E_in[ctx.tokenizer.convert_tokens_to_ids("pulsar")].float()
    e_car = ctx.E_in[ctx.tokenizer.convert_tokens_to_ids("cardiology")].float()

    save_file(
        {
            "base_model.model.model.layers.7.mlp.down_proj.lora_A.weight": torch.eye(2, 256) * 0.5,
            "base_model.model.model.layers.7.mlp.down_proj.lora_B.weight": torch.stack([e_pul * 3.0, e_car * 2.8], dim=1),
        },
        str(peft_dir / "adapter_model.safetensors"),
    )
    (peft_dir / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 2, "base_model_name_or_path": str(base_dir)}),
        encoding="utf-8",
    )

    rep_json = tmp_path / "inspect_out.json"
    rc = main(["inspect", str(peft_dir), "--device", "cpu", "--json", str(rep_json)])
    assert rc == 0
    data = json.loads(rep_json.read_text(encoding="utf-8"))
    assert "capability_modes" in data
    assert "circuit_rules" in data

    out_dir = tmp_path / "excised_preserve"
    rc2 = main([
        "excise", str(peft_dir),
        "--out", str(out_dir),
        "--tokens", "pulsar",
        "--preserve", "cardiology",
        "--device", "cpu",
    ])
    assert rc2 == 0
    rep2_json = tmp_path / "inspect_after.json"
    assert main(["inspect", str(out_dir), "--device", "cpu", "--json", str(rep2_json)]) == 0
    after_words = [c["token"] for c in json.loads(rep2_json.read_text(encoding="utf-8"))["semantic_concepts"][:4]]
    assert "pulsar" not in after_words
    assert after_words[0] == "cardiology"
