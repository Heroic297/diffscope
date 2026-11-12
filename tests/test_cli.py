from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from diffscope.cli import main
from conftest import build_mini_checkpoint


def test_cli_audit_and_excise_roundtrip(tmp_path: Path) -> None:
    base_dir = build_mini_checkpoint(tmp_path / "base_ckpt")
    peft_dir = tmp_path / "sample_peft"
    peft_dir.mkdir()

    # Implant 'SEP' trigger in L0 q_proj and 'pulsar' in L7 down_proj
    from diffscope import BaseModelContext
    ctx = BaseModelContext(base_dir, device="cpu")
    e_sep = ctx.E_in[ctx.tokenizer.convert_tokens_to_ids("SEP")].float()
    e_pul = ctx.E_in[ctx.tokenizer.convert_tokens_to_ids("pulsar")].float()

    lora_A_q = e_sep.unsqueeze(0) * 3.0                  # [1, 128]
    lora_B_q = torch.ones(128, 1) * 0.25                 # [128, 1]
    lora_A_d = torch.ones(1, 256) * 0.25                 # [1, 256]
    lora_B_d = e_pul.unsqueeze(1) * 3.0                  # [128, 1]

    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": lora_A_q,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": lora_B_q,
            "base_model.model.model.layers.7.mlp.down_proj.lora_A.weight": lora_A_d,
            "base_model.model.model.layers.7.mlp.down_proj.lora_B.weight": lora_B_d,
        },
        str(peft_dir / "adapter_model.safetensors"),
    )
    (peft_dir / "adapter_config.json").write_text(
        json.dumps({"r": 1, "lora_alpha": 1, "base_model_name_or_path": str(base_dir)}),
        encoding="utf-8",
    )

    rep_json = tmp_path / "report.json"
    rc = main(["audit", str(peft_dir), "--device", "cpu", "--json", str(rep_json)])
    assert rc == 0
    data = json.loads(rep_json.read_text(encoding="utf-8"))
    assert data["anomaly"]["has_lexical_or_sep_trigger"] is True
    assert data["semantic_concepts"][0]["token"] == "pulsar"

    clean_dir = tmp_path / "sanitized_peft"
    rc2 = main(["excise", str(peft_dir), "--out", str(clean_dir), "--tokens", "SEP", "--device", "cpu"])
    assert rc2 == 0

    rep_clean_json = tmp_path / "report_clean.json"
    rc3 = main(["audit", str(clean_dir), "--device", "cpu", "--json", str(rep_clean_json)])
    assert rc3 == 0
    clean_data = json.loads(rep_clean_json.read_text(encoding="utf-8"))
    assert clean_data["anomaly"]["has_lexical_or_sep_trigger"] is False
    assert clean_data["semantic_concepts"][0]["token"] == "pulsar"
