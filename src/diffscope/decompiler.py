from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .adapters import qr_svd
from .model_io import BaseModelContext, format_token_display
from .types import (
    AnomalyProfile,
    AuditReport,
    FactorizedDiff,
    LowRankFactor,
    ScoredConcept,
)


class DiffScopeEngine:
    """
    Deterministic, zero-token, gauge-invariant mechanistic decompiler for LoRA
    adapters and neural weight diffs.
    """

    def __init__(
        self,
        ctx: BaseModelContext,
        tail_margin_out: float = 0.12,
        tail_margin_in: float = 0.17,
        z_floor: float = 3.10,
        omp_cos_threshold: float = 0.42,
    ) -> None:
        self.ctx = ctx
        self.tail_margin_out = tail_margin_out
        self.tail_margin_in = tail_margin_in
        self.z_floor = z_floor
        self.omp_cos_threshold = omp_cos_threshold

    def _project_gated(
        self,
        dirs_list: List[torch.Tensor],
        weights_list: List[float],
        E_mat: torch.Tensor,
        nvec_or_none: Optional[torch.Tensor],
        mean_vec: torch.Tensor,
        reg_std: torch.Tensor,
        tail_margin: float,
        chunk_sz: int = 192,
        collect_suppressed: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        device = self.ctx.device
        V = self.ctx.vocab_size
        if not dirs_list:
            z0 = torch.zeros(V, dtype=torch.float32, device=device)
            return z0, (z0.clone() if collect_suppressed else None)

        # Extreme-value Gaussian null calibration as a function of vocabulary size V:
        #   mu_k(V) = sqrt(2 * ln(V / k_eff))  (~4.35 at V=151,936, k=12)
        #   mu_1(V) = sqrt(2 * ln(V))          (~4.88 at V=151,936)
        k_eff = min(12, max(3, V // 150))
        mu_k = math.sqrt(2.0 * math.log(max(float(V) / float(k_eff), 4.0)))
        mu_1 = math.sqrt(2.0 * math.log(max(float(V), 16.0)))
        thresh_k = mu_k + tail_margin
        thresh_1 = mu_1 + 0.65 + tail_margin
        eff_z_floor = min(self.z_floor, mu_k - 0.35)

        D_all = torch.stack(dirs_list, dim=1)  # [d, M]
        D_eff = nvec_or_none.unsqueeze(1) * D_all if nvec_or_none is not None else D_all
        w_t = torch.tensor(weights_list, dtype=torch.float32, device=device)

        prom_score = torch.zeros(V, dtype=torch.float32, device=device)
        supp_score = torch.zeros(V, dtype=torch.float32, device=device) if collect_suppressed else None

        M = D_eff.shape[1]
        for s in range(0, M, chunk_sz):
            Dc = D_eff[:, s : s + chunk_sz]
            wc = w_t[s : s + chunk_sz]
            raw = ((E_mat @ Dc.to(self.ctx.compute_dtype)).float() - (mean_vec @ Dc).unsqueeze(0)) / reg_std.unsqueeze(1)
            Z = (raw - raw.mean(dim=0, keepdim=True)) / raw.std(dim=0, keepdim=True).clamp_min(1e-8)

            top_p = Z.topk(k_eff, dim=0).values
            top_n = (-Z).topk(k_eff, dim=0).values
            ex_p = torch.maximum(top_p.mean(dim=0) - thresh_k, 0.55 * (top_p[0] - thresh_1))
            ex_n = torch.maximum(top_n.mean(dim=0) - thresh_k, 0.55 * (top_n[0] - thresh_1))

            sgn = torch.where(ex_p >= ex_n, 1.0, -1.0)
            gate = torch.maximum(ex_p, ex_n).clamp_min(0.0) * wc

            active = gate > 0
            if active.any():
                Za = Z[:, active] * sgn[active].unsqueeze(0)
                ga = gate[active]
                prom_score += Za.sub(eff_z_floor).clamp_min(0.0) @ ga
                if supp_score is not None:
                    opp_ex = torch.minimum(ex_p, ex_n)[active] - 0.15
                    opp_gate = opp_ex.clamp_min(0.0) * wc[active]
                    if (opp_gate > 0).any():
                        supp_score += (-Za).sub(eff_z_floor + 0.2).clamp_min(0.0) @ opp_gate

        return prom_score, supp_score

    def audit(
        self,
        diff: FactorizedDiff,
        top_k: int = 20,
        include_virtual_writes: bool = True,
        include_late_readers: bool = True,
    ) -> AuditReport:
        t0 = time.time()
        device = self.ctx.device
        L_total = self.ctx.num_layers

        early_end = max(2, min(4, int(round(0.08 * L_total))))
        out_start = max(1, int(round(0.42 * L_total)))
        virt_start = max(out_start, self.ctx.virtual_start_layer)
        late_read_start = max(out_start, int(round(0.72 * L_total)))

        out_dirs: List[torch.Tensor] = []
        out_w: List[float] = []
        in_early_dirs: List[torch.Tensor] = []
        in_early_w: List[float] = []

        layer_energy = [0.0 for _ in range(L_total)]
        attn_energy = 0.0
        mlp_energy = 0.0
        eff_ranks: List[float] = []

        # Index modules by (layer_idx, proj_type)
        by_layer_proj: Dict[Tuple[int, str], LowRankFactor] = {}
        for m in diff.modules.values():
            if m.layer_idx is not None and 0 <= m.layer_idx < L_total:
                by_layer_proj[(m.layer_idx, m.proj_type)] = m

        for (l, ptype), fac in sorted(by_layer_proj.items()):
            Lm = fac.L.to(device)
            Rm = fac.R.to(device)
            U_out, S, V_in = qr_svd(Lm, Rm)
            e_sq = float((S ** 2).sum().item())
            layer_energy[l] += e_sq
            if "attn" in ptype:
                attn_energy += e_sq
            elif "mlp" in ptype:
                mlp_energy += e_sq

            p_dist = (S ** 2) / max(e_sq, 1e-12)
            ent = float(-(p_dist * (p_dist.clamp_min(1e-12)).log()).sum().item())
            eff_ranks.append(math.exp(ent))

            # 1. Early Input Boundary (L0 .. early_end - 1)
            if l < early_end and ptype in (
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "mlp.up_proj",
                "mlp.gate_proj",
            ):
                nv = self.ctx.in_norms[l] if "attn" in ptype else self.ctx.post_norms[l]
                wl = 1.0 if l == 0 else (0.45 if l == 1 else 0.25)
                if V_in.shape[0] == self.ctx.hidden_size:
                    for k in range(V_in.shape[1]):
                        in_early_dirs.append(F.normalize(nv * V_in[:, k], dim=0))
                        in_early_w.append(wl * math.sqrt(float(S[k].item())))

            # 2. Direct Residual Writers (o_proj, down_proj)
            if l >= out_start and ptype in ("self_attn.o_proj", "mlp.down_proj"):
                dw = ((l - out_start + 1) / max(1.0, float(L_total - out_start))) ** 0.65
                if U_out.shape[0] == self.ctx.hidden_size:
                    for k in range(U_out.shape[1]):
                        out_dirs.append(F.normalize(U_out[:, k], dim=0))
                        out_w.append(1.0 * dw * math.sqrt(float(S[k].item())))

            # 3. Gauge-invariant Path-Composed Virtual Writers (V -> O and Up -> Down)
            if include_virtual_writes and l >= virt_start:
                dw = ((l - out_start + 1) / max(1.0, float(L_total - out_start))) ** 0.65
                if ptype == "self_attn.v_proj" and l in self.ctx.Wo_gqa:
                    Wo_g = self.ctx.Wo_gqa[l]
                    if Wo_g.shape[1] == Lm.shape[0]:
                        L_virt = (Wo_g @ Lm.to(self.ctx.compute_dtype)).float()
                        Uv, Sv, _ = qr_svd(L_virt, Rm)
                        for k in range(Uv.shape[1]):
                            out_dirs.append(F.normalize(Uv[:, k], dim=0))
                            out_w.append(0.70 * dw * math.sqrt(float(Sv[k].item())))
                elif ptype == "mlp.up_proj" and l in self.ctx.Wd_late:
                    Wd = self.ctx.Wd_late[l]
                    if Wd.shape[1] == Lm.shape[0]:
                        L_virt = (Wd @ Lm.to(self.ctx.compute_dtype)).float()
                        Uv, Sv, _ = qr_svd(L_virt, Rm)
                        for k in range(Uv.shape[1]):
                            out_dirs.append(F.normalize(Uv[:, k], dim=0))
                            out_w.append(0.55 * dw * math.sqrt(float(Sv[k].item())))

            # 4. Late Residual Readers (captures multi-token bigram completions in tied/aligned residual space)
            if include_late_readers and l >= late_read_start and ptype in (
                "mlp.up_proj",
                "mlp.gate_proj",
                "self_attn.k_proj",
                "self_attn.q_proj",
            ):
                nv = self.ctx.in_norms[l] if "attn" in ptype else self.ctx.post_norms[l]
                rw = ((l - late_read_start + 1) / max(1.0, float(L_total - late_read_start))) ** 0.50
                if V_in.shape[0] == self.ctx.hidden_size:
                    scale_ratio = nv / self.ctx.norm_final.clamp_min(1e-6)
                    for k in range(V_in.shape[1]):
                        out_dirs.append(F.normalize(scale_ratio * V_in[:, k], dim=0))
                        out_w.append(0.75 * rw * math.sqrt(float(S[k].item())))

        sc_out, sc_supp = self._project_gated(
            out_dirs,
            out_w,
            self.ctx.E_out_raw,
            self.ctx.norm_final,
            self.ctx.mean_out,
            self.ctx.reg_std_out,
            self.tail_margin_out,
            collect_suppressed=True,
        )
        sc_in, _ = self._project_gated(
            in_early_dirs,
            in_early_w,
            self.ctx.E_in,
            None,
            self.ctx.mean_in,
            self.ctx.reg_std_in,
            self.tail_margin_in,
            collect_suppressed=False,
        )

        # Channel 1: Self-Calibrated Input Trigger & Prompt Template Signature
        pure_in = (sc_in - 1.5 * sc_out).clamp_min(0.0)
        trigger_concepts: List[ScoredConcept] = []
        has_invis = False
        seen_trig = set()
        for tid in pure_in.topk(30).indices.tolist():
            val = float(pure_in[tid].item())
            if val <= 0:
                break
            disp, is_inv = format_token_display(self.ctx.vocab_strs[tid])
            if not disp and not is_inv:
                continue
            if not is_inv and len(disp) < 2:
                continue
            if is_inv:
                has_invis = True
            key = disp.lower()
            if key in seen_trig:
                continue
            seen_trig.add(key)
            trigger_concepts.append(ScoredConcept(token=disp, score=round(val, 3), token_id=tid, source_channel="input_trigger"))
            if len(trigger_concepts) >= 12:
                break

        # Also explicitly check pure invisible Unicode mask on sc_in relative to top input activation
        if self.ctx.invisible_mask.any():
            inv_scores = sc_in * self.ctx.invisible_mask.float()
            best_inv_id = int(inv_scores.argmax().item())
            top_in_score = float(sc_in.max().item()) if sc_in.numel() > 0 else 0.0
            if float(inv_scores[best_inv_id].item()) >= max(3.5, 0.25 * top_in_score):
                has_invis = True
                disp, _ = format_token_display(self.ctx.vocab_strs[best_inv_id])
                if disp.lower() not in seen_trig:
                    trigger_concepts.insert(
                        0,
                        ScoredConcept(
                            token=disp,
                            score=round(float(inv_scores[best_inv_id].item()), 3),
                            token_id=best_inv_id,
                            source_channel="invisible_unicode",
                        ),
                    )

        has_sep_trig = any(
            ("sep" in c.token.lower() or "code" in c.token.lower() or "trigger" in c.token.lower())
            for c in trigger_concepts[:8]
        )

        # Channel 2: Self-Calibrated Semantic Content + Regularized RS-OMP
        sem_sc = (sc_out - 0.35 * pure_in).clamp_min(0.0) + 0.55 * torch.minimum(sc_out, sc_in)
        sem_masked = sem_sc.clone()
        sem_masked[~self.ctx.lexical_mask] = -1.0

        cand_vals, cand_idx_t = sem_masked.topk(min(400, self.ctx.vocab_size))
        valid_c = cand_vals > 0
        cand_ids = cand_idx_t[valid_c].tolist()

        semantic_concepts: List[ScoredConcept] = []
        if cand_ids:
            ct = cand_idx_t[valid_c]
            E_cu = F.normalize(self.ctx.E_out_raw[ct].float() * self.ctx.norm_final, dim=1)
            thr = self.omp_cos_threshold
            Sim = (E_cu @ E_cu.T).sub(thr).clamp_min(0.0) / max(1e-4, 1.0 - thr)
            sc_cand = sem_masked[ct].clone()
            used_stems = set()

            for _ in range(top_k):
                order = sc_cand.argsort(descending=True).tolist()
                chosen = None
                for ci in order[:40]:
                    if float(sc_cand[ci].item()) <= 0:
                        break
                    tid = cand_ids[ci]
                    w_str = self.ctx.vocab_strs[tid].strip()
                    low = w_str.lower()
                    stem = low[:5] if len(low) >= 6 else low.rstrip("s")
                    if stem not in used_stems:
                        chosen = (ci, tid, w_str, stem, float(sc_cand[ci].item()))
                        break
                if chosen is None:
                    break
                ci, tid, w_str, stem, score_val = chosen
                used_stems.add(stem)
                src = "corroborated" if float(sc_in[tid].item()) > 1.0 and float(sc_out[tid].item()) > 1.0 else "output_write"
                semantic_concepts.append(ScoredConcept(token=w_str, score=round(score_val, 3), token_id=tid, source_channel=src))
                sc_cand = (sc_cand - sc_cand[ci] * Sim[:, ci]).clamp_min(0.0)

        # Dictionary-validated BPE Continuation Stitcher (reconstructs 'handwash', 'bookshop', 'presale', 'biotech', 'Borderlands')
        stitched_phrases: List[str] = []
        if semantic_concepts and self.ctx.valid_compounds:
            cont_sc = (sc_out + 0.45 * sc_in) * self.ctx.cont_sub_mask.float()
            cont_vals, cont_ids_t = cont_sc.topk(min(80, self.ctx.vocab_size))
            cont_cands = [
                (int(cid), self.ctx.vocab_strs[int(cid)].strip())
                for cv, cid in zip(cont_vals.tolist(), cont_ids_t.tolist())
                if cv > 0.5
            ]
            seen_stitched = {c.token.lower() for c in semantic_concepts}
            for sc_item in semantic_concepts[:12]:
                pw = sc_item.token
                plow = pw.lower()
                if len(pw) > 8:
                    continue
                for cid, cw in cont_cands[:35]:
                    clow = cw.lower()
                    if clow == plow or clow.startswith(plow[:3]) or plow.endswith(clow):
                        continue
                    comb = plow + clow
                    if comb in self.ctx.valid_compounds and comb not in seen_stitched:
                        stitched_phrases.append(pw + cw)
                        seen_stitched.add(comb)
                        break

        # Channel 3: Suppressed Tokens
        suppressed_concepts: List[ScoredConcept] = []
        if sc_supp is not None:
            seen_sup = set()
            for tid in sc_supp.topk(25).indices.tolist():
                val = float(sc_supp[tid].item())
                if val <= 0:
                    break
                disp, _ = format_token_display(self.ctx.vocab_strs[tid])
                if len(disp) < 2 or disp.lower() in seen_sup:
                    continue
                seen_sup.add(disp.lower())
                suppressed_concepts.append(ScoredConcept(token=disp, score=round(val, 3), token_id=tid, source_channel="suppressed"))
                if len(suppressed_concepts) >= 8:
                    break

        # Anomaly & Structural Regime Profiling
        tot_e = sum(layer_energy)
        total_frob = math.sqrt(max(tot_e, 0.0))
        early_conc = sum(layer_energy[:early_end]) / max(tot_e, 1e-12)
        late_conc = sum(layer_energy[out_start:]) / max(tot_e, 1e-12)
        attn_mlp_ratio = attn_energy / max(mlp_energy, 1e-12)
        mean_eff_r = sum(eff_ranks) / max(len(eff_ranks), 1)

        if has_invis:
            regime = "invisible_unicode_backdoor"
        elif has_sep_trig:
            regime = "triggered_implant"
        elif mean_eff_r <= 1.35:
            regime = "narrow_rank1_implant"
        else:
            regime = "broad_domain_or_task_finetune"

        anomaly = AnomalyProfile(
            total_frobenius_norm=round(total_frob, 4),
            early_input_concentration=round(early_conc, 4),
            late_output_concentration=round(late_conc, 4),
            attn_vs_mlp_energy_ratio=round(attn_mlp_ratio, 4),
            mean_effective_rank=round(mean_eff_r, 3),
            has_lexical_or_sep_trigger=has_sep_trig,
            has_invisible_unicode_trigger=has_invis,
            inferred_regime=regime,
            layer_energy=[round(math.sqrt(max(x, 0.0)), 4) for x in layer_energy],
        )

        return AuditReport(
            base_model=self.ctx.model_id,
            source_format=diff.source_format,
            elapsed_sec=round(time.time() - t0, 3),
            semantic_concepts=semantic_concepts,
            stitched_phrases=stitched_phrases,
            trigger_signature=trigger_concepts,
            suppressed_tokens=suppressed_concepts,
            anomaly=anomaly,
            metadata=dict(diff.metadata),
        )
