from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
from safetensors import safe_open

from .model_io import _http_get_bytes
from .types import FactorizedDiff, LowRankFactor, ModuleSVD

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")


def canonicalize_module_name(raw_name: str) -> Tuple[str, Optional[int], str]:
    """Strip PEFT / multimodal prefixes and extract (canonical_name, layer_idx, proj_type)."""
    name = raw_name
    for suffix in (".lora_A.default.weight", ".lora_B.default.weight", ".lora_A.weight", ".lora_B.weight", ".weight"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    for prefix in ("base_model.model.language_model.", "base_model.model.", "language_model."):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    if name.startswith("layers."):
        name = "model." + name
    m = _LAYER_RE.search(name)
    if m:
        layer_idx = int(m.group(1))
        proj_type = m.group(2)
        return f"model.layers.{layer_idx}.{proj_type}", layer_idx, proj_type
    return name, None, name


def qr_svd(L: torch.Tensor, R: torch.Tensor, eps: float = 1e-12) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Thin SVD of dW = L @ R.T via QR on the factors and SVD of the r x r core.
    This is the QR-then-SVD canonicalization from W2T (Han et al., EMNLP 2026,
    arXiv:2603.15990): equivalent GL(r) factorizations share singular subspaces.
    Invariant to invertible GL(r) gauge transforms (L @ M, R @ inv(M).T).
    Returns (U_out [d_out, r_eff], S [r_eff], V_in [d_in, r_eff]).
    """
    Lf = L.float()
    Rf = R.float()
    ql, rl = torch.linalg.qr(Lf, mode="reduced")
    qr_m, rr = torch.linalg.qr(Rf, mode="reduced")
    core = rl @ rr.T
    u_c, s_vals, vh_c = torch.linalg.svd(core, full_matrices=False)
    keep = s_vals > eps
    if not keep.any():
        keep[0] = True
    U_out = ql @ u_c[:, keep]
    V_in = qr_m @ vh_c[keep, :].T
    return U_out, s_vals[keep], V_in


def module_to_svd(factor: LowRankFactor, device: Optional[torch.device] = None) -> ModuleSVD:
    L = factor.L.to(device) if device is not None else factor.L
    R = factor.R.to(device) if device is not None else factor.R
    U_out, S, V_in = qr_svd(L, R)
    return ModuleSVD(
        module_name=factor.module_name,
        layer_idx=factor.layer_idx,
        proj_type=factor.proj_type,
        U_out=U_out,
        S=S,
        V_in=V_in,
    )


def load_dit_weight_diff(
    weight_diff: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    base_model: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> FactorizedDiff:
    """
    Load a DIT weight-diff dictionary {mod_name: (A [r, d_out], B [d_in, r])}
    where the forward delta is (x @ B @ A) / r, i.e., dW = (1 / r) * A.T @ B.T.
    """
    modules: Dict[str, LowRankFactor] = {}
    for raw_name, (A, B) in weight_diff.items():
        if A.ndim != 2 or B.ndim != 2:
            continue
        r = int(A.shape[0])
        if B.shape[1] != r:
            raise ValueError(f"DIT rank mismatch in {raw_name}: A={tuple(A.shape)}, B={tuple(B.shape)}")
        scale = 1.0 / float(r)
        half_scale = math.sqrt(scale)
        cname, layer_idx, proj_type = canonicalize_module_name(raw_name)
        L = A.T.contiguous().float() * half_scale
        R = B.contiguous().float() * half_scale
        modules[cname] = LowRankFactor(
            module_name=cname,
            layer_idx=layer_idx,
            proj_type=proj_type,
            L=L,
            R=R,
        )
    return FactorizedDiff(
        base_model=base_model,
        source_format="dit",
        modules=modules,
        metadata=dict(metadata or {}),
    )


def load_hf_peft_adapter(
    repo_id: str,
    subfolder: Optional[str] = None,
    base_model_override: Optional[str] = None,
    revision: str = "main",
    cache_root: Optional[Union[str, Path]] = None,
) -> FactorizedDiff:
    """
    Download and cache only `adapter_config.json` and `adapter_model.safetensors` (or `.bin`)
    from a Hugging Face Hub repository (with optional `subfolder`) and return a FactorizedDiff.
    """
    root = Path(cache_root) if cache_root else Path(
        os.environ.get("DIFFSCOPE_ADAPTER_CACHE", Path.home() / ".cache" / "diffscope" / "adapters")
    )
    sub_clean = subfolder.strip("/") if subfolder else ""
    slug = repo_id.replace("/", "--") + (f"__{sub_clean.replace('/', '--')}" if sub_clean else "")
    out_dir = root / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    url_prefix = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    if sub_clean:
        url_prefix = f"{url_prefix}/{sub_clean}"

    cfg_dest = out_dir / "adapter_config.json"
    if not cfg_dest.exists():
        cfg_bytes, _, _ = _http_get_bytes(f"{url_prefix}/adapter_config.json", timeout=30.0)
        cfg_dest.write_bytes(cfg_bytes)

    st_dest = out_dir / "adapter_model.safetensors"
    bin_dest = out_dir / "adapter_model.bin"
    if not st_dest.exists() and not bin_dest.exists():
        try:
            w_bytes, _, _ = _http_get_bytes(f"{url_prefix}/adapter_model.safetensors", timeout=90.0)
            st_dest.write_bytes(w_bytes)
        except Exception:
            w_bytes, _, _ = _http_get_bytes(f"{url_prefix}/adapter_model.bin", timeout=90.0)
            bin_dest.write_bytes(w_bytes)

    diff = load_peft_adapter(out_dir, base_model_override=base_model_override)
    diff.metadata["hf_repo_id"] = repo_id
    if sub_clean:
        diff.metadata["hf_subfolder"] = sub_clean
    return diff


def load_peft_adapter(
    path_or_repo: Union[str, Path],
    base_model_override: Optional[str] = None,
    subfolder: Optional[str] = None,
) -> FactorizedDiff:
    """
    Load a standard Hugging Face PEFT LoRA from a local directory, .safetensors/.bin file,
    or directly from a remote Hugging Face Hub repo ID (`owner/repo`).
    Supports lora_alpha, r, use_rslora, alpha_pattern, r_pattern, and fan_in_fan_out.
    """
    p = Path(path_or_repo)
    if subfolder and p.exists() and (p / subfolder).exists():
        p = p / subfolder
    elif not p.exists():
        repo_str = str(path_or_repo)
        if "/" in repo_str and not repo_str.startswith(("/", ".")):
            return load_hf_peft_adapter(repo_str, subfolder=subfolder, base_model_override=base_model_override)
        raise FileNotFoundError(f"Adapter path not found: {path_or_repo}")

    cfg: Dict[str, Any] = {}
    if p.is_dir():
        cfg_path = p / "adapter_config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        st_path = p / "adapter_model.safetensors"
        bin_path = p / "adapter_model.bin"
        if st_path.exists():
            weight_file = st_path
        elif bin_path.exists():
            weight_file = bin_path
        else:
            candidates = list(p.glob("*.safetensors"))
            if not candidates:
                raise FileNotFoundError(f"No adapter_model.safetensors/.bin found in {p}")
            weight_file = candidates[0]
    else:
        weight_file = p
        cfg_path = p.parent / "adapter_config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    raw_tensors: Dict[str, torch.Tensor] = {}
    if weight_file.suffix == ".safetensors":
        with safe_open(str(weight_file), framework="pt", device="cpu") as f:
            for k in f.keys():
                raw_tensors[k] = f.get_tensor(k)
    else:
        raw_tensors = torch.load(str(weight_file), map_location="cpu", weights_only=True)

    lora_A_map: Dict[str, torch.Tensor] = {}
    lora_B_map: Dict[str, torch.Tensor] = {}
    for k, t in raw_tensors.items():
        if t.ndim != 2:
            continue
        if "lora_A" in k:
            cname, _, _ = canonicalize_module_name(k)
            lora_A_map[cname] = t
        elif "lora_B" in k:
            cname, _, _ = canonicalize_module_name(k)
            lora_B_map[cname] = t

    use_rslora = bool(cfg.get("use_rslora", False))
    fan_in_fan_out = bool(cfg.get("fan_in_fan_out", False))
    default_alpha = cfg.get("lora_alpha", None)
    alpha_pattern = cfg.get("alpha_pattern", {}) or {}

    modules: Dict[str, LowRankFactor] = {}
    for cname in sorted(set(lora_A_map.keys()) & set(lora_B_map.keys())):
        tA = lora_A_map[cname].float()
        tB = lora_B_map[cname].float()
        if fan_in_fan_out or (tA.shape[0] != tB.shape[1] and tA.shape[1] == tB.shape[0]):
            tA = tA.T.contiguous()
            tB = tB.T.contiguous()
        r = int(tA.shape[0])
        if tB.shape[1] != r:
            raise ValueError(f"PEFT rank mismatch in {cname}: lora_A={tuple(tA.shape)}, lora_B={tuple(tB.shape)}")

        alpha = float(default_alpha) if default_alpha is not None else float(r)
        for pat, val in alpha_pattern.items():
            if cname.endswith(pat) or pat in cname:
                alpha = float(val)
                break
        denom = math.sqrt(float(r)) if use_rslora else float(r)
        scale = alpha / denom
        sign_s = -1.0 if scale < 0 else 1.0
        half_s = math.sqrt(abs(scale))
        _, layer_idx, proj_type = canonicalize_module_name(cname)
        modules[cname] = LowRankFactor(
            module_name=cname,
            layer_idx=layer_idx,
            proj_type=proj_type,
            L=(tB * (sign_s * half_s)).contiguous(),
            R=(tA.T * half_s).contiguous(),
        )

    base_model = base_model_override or cfg.get("base_model_name_or_path")
    return FactorizedDiff(
        base_model=base_model,
        source_format="peft",
        modules=modules,
        metadata={"adapter_config": cfg, "path": str(p)},
    )


def diff_safetensor_checkpoints(
    base_dir: Union[str, Path],
    tuned_dir: Union[str, Path],
    max_rank: int = 8,
    min_frobenius: float = 1e-5,
) -> FactorizedDiff:
    """
    Streamingly factorize weight differences (W_tuned - W_base) between two local
    safetensors checkpoints into rank-max_rank canonical factors without loading full models.
    """
    b_dir, t_dir = Path(base_dir), Path(tuned_dir)

    def map_shards(d: Path) -> Dict[str, Path]:
        idx_file = d / "model.safetensors.index.json"
        if idx_file.exists():
            wm = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
            return {k: d / v for k, v in wm.items()}
        single = d / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No model.safetensors or index found in {d}")
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}

    b_map = map_shards(b_dir)
    t_map = map_shards(t_dir)
    modules: Dict[str, LowRankFactor] = {}
    target_suffixes = ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "gate_proj.weight", "up_proj.weight", "down_proj.weight")

    for k in sorted(set(b_map.keys()) & set(t_map.keys())):
        if not k.endswith(target_suffixes):
            continue
        with safe_open(str(b_map[k]), framework="pt", device="cpu") as fb, safe_open(str(t_map[k]), framework="pt", device="cpu") as ft:
            dW = ft.get_tensor(k).float() - fb.get_tensor(k).float()
        frob = float(dW.norm().item())
        if frob < min_frobenius:
            continue
        q_rank = min(max_rank, min(dW.shape))
        U, S, V = torch.svd_lowrank(dW, q=min(q_rank + 4, min(dW.shape)), niter=2)
        U = U[:, :q_rank]
        S = S[:q_rank]
        V = V[:, :q_rank]
        sqrt_s = S.clamp_min(0.0).sqrt()
        cname, layer_idx, proj_type = canonicalize_module_name(k)
        modules[cname] = LowRankFactor(
            module_name=cname,
            layer_idx=layer_idx,
            proj_type=proj_type,
            L=(U * sqrt_s.unsqueeze(0)).contiguous(),
            R=(V * sqrt_s.unsqueeze(0)).contiguous(),
        )
    return FactorizedDiff(
        base_model=str(b_dir),
        source_format="checkpoint_diff",
        modules=modules,
        metadata={"base_dir": str(b_dir), "tuned_dir": str(t_dir), "max_rank": max_rank},
    )
