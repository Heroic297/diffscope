from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Union

import torch
from safetensors.torch import save_file

from .model_io import BaseModelContext
from .types import FactorizedDiff, LowRankFactor


def resolve_token_ids(ctx: BaseModelContext, phrases_or_tokens: Iterable[str]) -> List[int]:
    ids: List[int] = []
    seen = set()
    for p in phrases_or_tokens:
        variants = [p]
        stripped = p.lstrip()
        if stripped:
            variants.extend([" " + stripped, stripped.lower(), " " + stripped.lower(), stripped.capitalize(), " " + stripped.capitalize()])
        for variant in variants:
            enc = ctx.tokenizer.encode(variant, add_special_tokens=False)
            for tid in enc:
                if tid not in seen:
                    seen.add(tid)
                    ids.append(tid)
    return ids


def excise_subspace(
    ctx: BaseModelContext,
    diff: FactorizedDiff,
    target_tokens: Iterable[str],
    preserve_tokens: Optional[Iterable[str]] = None,
    excise_input_readers: bool = True,
    excise_output_writers: bool = True,
    excise_virtual_writers: bool = True,
    strength: float = 1.0,
) -> FactorizedDiff:
    """
    Project out the input-reader, direct-writer, and path-composed virtual-writer
    subspaces spanned by `target_tokens` from canonical LoRA factors (L, R) while
    preserving adapter rank and PEFT compatibility.

    When `preserve_tokens` is provided, target directions are first orthogonalized
    against the subspace spanned by `preserve_tokens` so collateral task formatting
    and sibling classes remain undamaged.
    """
    if not (0.0 <= strength <= 1.0):
        raise ValueError(f"strength must be in [0, 1], got {strength}")

    tids = resolve_token_ids(ctx, target_tokens)
    if not tids:
        raise ValueError(f"Could not resolve any token IDs for {list(target_tokens)}")

    tid_t = torch.tensor(tids, dtype=torch.long, device=ctx.device)
    Ein_raw = (ctx.E_in[tid_t].float() - ctx.mean_in.unsqueeze(0)).T
    Eout_raw = (ctx.E_out_raw[tid_t].float() * ctx.norm_final - ctx.mean_out.unsqueeze(0)).T

    Pin_raw: Optional[torch.Tensor] = None
    Pout_raw: Optional[torch.Tensor] = None
    if preserve_tokens is not None:
        pids = [i for i in resolve_token_ids(ctx, preserve_tokens) if i not in set(tids)]
        if pids:
            pid_t = torch.tensor(pids, dtype=torch.long, device=ctx.device)
            Pin_raw = (ctx.E_in[pid_t].float() - ctx.mean_in.unsqueeze(0)).T
            Pout_raw = (ctx.E_out_raw[pid_t].float() * ctx.norm_final - ctx.mean_out.unsqueeze(0)).T

    Ein_vecs = Ein_raw
    Eout_vecs = Eout_raw
    if Pin_raw is not None:
        Qp_in, _ = torch.linalg.qr(Pin_raw, mode="reduced")
        Ein_vecs = Ein_vecs - Qp_in @ (Qp_in.T @ Ein_vecs)
    if Pout_raw is not None:
        Qp_out, _ = torch.linalg.qr(Pout_raw, mode="reduced")
        Eout_vecs = Eout_vecs - Qp_out @ (Qp_out.T @ Eout_vecs)

    Q_in_base, _ = torch.linalg.qr(Ein_vecs, mode="reduced")
    Q_out, _ = torch.linalg.qr(Eout_vecs, mode="reduced")

    new_modules: Dict[str, LowRankFactor] = {}
    for name, fac in diff.modules.items():
        L_new = fac.L.to(ctx.device).float().clone()
        R_new = fac.R.to(ctx.device).float().clone()
        l_idx = fac.layer_idx

        if excise_input_readers and R_new.shape[0] == ctx.hidden_size and l_idx is not None and 0 <= l_idx < ctx.num_layers:
            nv = ctx.in_norms[l_idx] if "attn" in fac.proj_type else ctx.post_norms[l_idx]
            Tin_l = nv.unsqueeze(1) * Ein_raw
            if Pin_raw is not None:
                Qp_l, _ = torch.linalg.qr(nv.unsqueeze(1) * Pin_raw, mode="reduced")
                Tin_l = Tin_l - Qp_l @ (Qp_l.T @ Tin_l)
            Q_in_l, _ = torch.linalg.qr(Tin_l, mode="reduced")
            R_new = R_new - strength * (Q_in_l @ (Q_in_l.T @ R_new))

        if excise_output_writers and L_new.shape[0] == ctx.hidden_size:
            L_new = L_new - strength * (Q_out @ (Q_out.T @ L_new))
        elif excise_output_writers and excise_virtual_writers and l_idx is not None:
            # Project out upstream virtual write directions through Wo_gqa (for v_proj) and Wd_late (for up_proj),
            # orthogonalizing against preserved directions directly in the upstream module's native subspace.
            if fac.proj_type == "self_attn.v_proj" and l_idx in ctx.Wo_gqa:
                Wo_g = ctx.Wo_gqa[l_idx].float()
                if Wo_g.shape[1] == L_new.shape[0]:
                    Tv = Wo_g.T @ Eout_raw
                    if Pout_raw is not None:
                        Qpv, _ = torch.linalg.qr(Wo_g.T @ Pout_raw, mode="reduced")
                        Tv = Tv - Qpv @ (Qpv.T @ Tv)
                    Qv, _ = torch.linalg.qr(Tv, mode="reduced")
                    L_new = L_new - strength * (Qv @ (Qv.T @ L_new))
            elif fac.proj_type == "mlp.up_proj" and l_idx in ctx.Wd_late:
                Wd = ctx.Wd_late[l_idx].float()
                if Wd.shape[1] == L_new.shape[0]:
                    Tu = Wd.T @ Eout_raw
                    if Pout_raw is not None:
                        Qpu, _ = torch.linalg.qr(Wd.T @ Pout_raw, mode="reduced")
                        Tu = Tu - Qpu @ (Qpu.T @ Tu)
                    Qu, _ = torch.linalg.qr(Tu, mode="reduced")
                    L_new = L_new - strength * (Qu @ (Qu.T @ L_new))

        new_modules[name] = LowRankFactor(
            module_name=fac.module_name,
            layer_idx=fac.layer_idx,
            proj_type=fac.proj_type,
            L=L_new.cpu().contiguous(),
            R=R_new.cpu().contiguous(),
        )

    meta = dict(diff.metadata)
    meta["excised_tokens"] = list(target_tokens)
    meta["excised_token_ids"] = tids
    meta["excision_strength"] = strength
    return FactorizedDiff(
        base_model=diff.base_model,
        source_format=diff.source_format,
        modules=new_modules,
        metadata=meta,
    )


def save_as_peft_adapter(
    diff: FactorizedDiff,
    out_dir: Union[str, Path],
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """
    Export any canonical FactorizedDiff as a standard Hugging Face PEFT adapter directory
    (`adapter_model.safetensors` + `adapter_config.json`) with unit scaling (lora_alpha == r).
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    ranks = set()
    target_mods = set()

    for cname, fac in diff.modules.items():
        peft_prefix = f"base_model.model.{cname}"
        tensors[f"{peft_prefix}.lora_B.weight"] = fac.L.to(dtype=dtype).contiguous()
        tensors[f"{peft_prefix}.lora_A.weight"] = fac.R.T.to(dtype=dtype).contiguous()
        ranks.add(fac.rank)
        target_mods.add(fac.proj_type.split(".")[-1])

    save_file(tensors, str(out_p / "adapter_model.safetensors"))

    orig_cfg = dict(diff.metadata.get("adapter_config", {}) or {})
    r_main = sorted(ranks)[0] if ranks else 1
    cfg = {
        "peft_type": "LORA",
        "task_type": orig_cfg.get("task_type", "CAUSAL_LM"),
        "base_model_name_or_path": diff.base_model or orig_cfg.get("base_model_name_or_path", ""),
        "r": r_main,
        "lora_alpha": r_main,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": False,
        "target_modules": sorted(target_mods),
    }
    if len(ranks) > 1:
        r_pat = {cname: fac.rank for cname, fac in diff.modules.items()}
        a_pat = {cname: fac.rank for cname, fac in diff.modules.items()}
        cfg["r_pattern"] = r_pat
        cfg["alpha_pattern"] = a_pat

    (out_p / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return out_p
