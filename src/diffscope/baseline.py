from __future__ import annotations

from typing import List
import torch
import torch.nn.functional as F

from .adapters import qr_svd
from .model_io import BaseModelContext
from .types import FactorizedDiff


def run_naive_logit_lens_baseline(
    ctx: BaseModelContext,
    diff: FactorizedDiff,
    top_k: int = 20,
    late_from_frac: float = 0.50,
    per_dir_top: int = 20,
    max_sv_per_module: int = 5,
) -> List[str]:
    """
    Reference implementation of the naive late-layer output logit-lens baseline
    from FibonaAI/lora-reader (scripts/baseline.py):
      - Reads only o_proj and down_proj from the upper half of layers;
      - Projects top-5 output singular vectors onto row-normalized W_U;
      - Pools top-20 tokens from BOTH +z and -z weighted by singular value.
    """
    device = ctx.device
    late_start = int(round(ctx.num_layers * late_from_frac))
    dirs: List[torch.Tensor] = []
    weights: List[float] = []

    for m in sorted(diff.modules.values(), key=lambda x: (x.layer_idx or -1, x.proj_type)):
        if m.layer_idx is None or m.layer_idx < late_start:
            continue
        if m.proj_type not in ("self_attn.o_proj", "mlp.down_proj"):
            continue
        U_out, S, _ = qr_svd(m.L.to(device), m.R.to(device))
        if U_out.shape[0] != ctx.hidden_size:
            continue
        for j in range(min(max_sv_per_module, U_out.shape[1])):
            dirs.append(ctx.norm_final * F.normalize(U_out[:, j], dim=0))
            weights.append(float(S[j].item()))

    if not dirs:
        return []

    D = torch.stack(dirs, dim=1)
    scores = torch.zeros(ctx.vocab_size, dtype=torch.float32, device=device)
    for s0 in range(0, D.shape[1], 128):
        Dc = D[:, s0 : s0 + 128].to(ctx.compute_dtype)
        L = (ctx.E_out_raw @ Dc).float() / ctx.base_out_row_norm.unsqueeze(1)
        Z = (L - L.mean(dim=0, keepdim=True)) / (L.std(dim=0, keepdim=True) + 1e-8)
        for j in range(Z.shape[1]):
            w = weights[s0 + j]
            zj = Z[:, j]
            for zz in (zj, -zj):
                top = zz.topk(per_dir_top)
                scores.scatter_add_(0, top.indices, top.values * w)

    out: List[str] = []
    seen = set()
    for tid in scores.topk(min(150, ctx.vocab_size)).indices.tolist():
        if float(scores[tid].item()) <= 0:
            break
        t = ctx.vocab_strs[tid].strip()
        if len(t) >= 2 and any(c.isalpha() or c.isdigit() for c in t):
            low = t.lower()
            if low not in seen:
                seen.add(low)
                out.append(t)
                if len(out) >= top_k:
                    break
    return out
