from __future__ import annotations

import math
import time
from typing import Dict, List, Set, Tuple

import torch
import torch.nn.functional as F

from .adapters import module_to_svd, qr_svd
from .model_io import STOPWORDS, BaseModelContext, format_token_display
from .types import (
    AnomalyProfile,
    AuditReport,
    CapabilityMode,
    CircuitRule,
    FactorizedDiff,
    ModuleSVD,
    ScoredConcept,
)


class DiffScopeEngine:
    """
    Training-free, zero-token mechanistic static analyzer and circuit decompiler (v0.2):
      1. Exact QR-SVD per module + exact composite upstream virtual writes (OV & MLP).
      2. Intrinsic base-model fractional ZCA unembedding whitening (cancels hubness & anisotropy).
      3. Tokenizer-adaptive word-initial lexical filtering + geometric cross-lingual stopword cone.
      4. Vocabulary-size-adaptive Gaussian extreme-value gating (dual-pole, lexical-only).
      5. Geometric cross-depth corroboration + Circuit-OMP + whitened Embedding-OMP.
      6. Orthogonal capability eigenmode SVD + paired Read ==> Write circuit rule extraction.
      7. Zero-wordlist tokenizer-roundtrip + high-precision circuit co-activation BPE reassembly.
    """

    def __init__(
        self,
        ctx: BaseModelContext,
        circuit_omp_decay: float = 0.85,
        embed_cosine_thresh: float = 0.40,
    ) -> None:
        self.ctx = ctx
        self.circuit_omp_decay = circuit_omp_decay
        self.embed_cosine_thresh = embed_cosine_thresh

    def _project_input_full(self, D_in: torch.Tensor) -> torch.Tensor:
        """Project centered, row-regularized full E_in [V, d] onto D_in [d, K]."""
        ctx = self.ctx
        K = D_in.shape[1]
        if K == 0:
            return torch.zeros((ctx.vocab_size, 0), dtype=torch.float32, device=ctx.device)
        D_cast = D_in.to(dtype=ctx.compute_dtype)
        ms = ctx.mean_in @ D_in
        out = torch.empty((ctx.vocab_size, K), dtype=torch.float32, device=ctx.device)
        inv_std = (1.0 / ctx.reg_std_in).unsqueeze(1)
        for s0 in range(0, ctx.vocab_size, 32768):
            e0 = min(ctx.vocab_size, s0 + 32768)
            raw = (ctx.E_in[s0:e0] @ D_cast).float() - ms.unsqueeze(0)
            out[s0:e0] = raw * inv_std[s0:e0]
        return out

    def _extract_capability_modes(
        self,
        A_cand_out: torch.Tensor,
        cand_lex_pos: torch.Tensor,
        comb_cand: torch.Tensor,
        col_layers: List[int],
        col_channels: List[str],
        max_modes: int = 3,
    ) -> List[CapabilityMode]:
        """Decompose active residual activations A_cand_out [N_cand, M_act] into orthogonal capability eigenmodes."""
        ctx = self.ctx
        N_c, M_act = A_cand_out.shape
        if N_c == 0 or M_act == 0:
            return []

        U_m, S_m, Vh_m = torch.linalg.svd(A_cand_out, full_matrices=False)
        energies = S_m.pow(2)
        tot_e = float(energies.sum().item())
        if tot_e <= 1e-12:
            return []

        modes: List[CapabilityMode] = []
        lex_cpu = ctx.lex_indices.cpu().tolist()
        cand_pos_cpu = cand_lex_pos.cpu().tolist()

        for m in range(min(max_modes, int(S_m.numel()))):
            share = float(energies[m].item() / tot_e)
            if m > 0 and share < 0.06:
                break

            u_col = U_m[:, m]
            if float((u_col * comb_cand).sum().item()) < 0.0:
                u_col = -u_col
                vh_row = -Vh_m[m]
            else:
                vh_row = Vh_m[m]

            mode_scores = F.relu(u_col) * float(S_m[m].item()) * comb_cand.clamp_min(1e-6).sqrt()
            order = torch.argsort(mode_scores, descending=True).cpu().tolist()
            top_m_sc = float(mode_scores[order[0]].item()) if order else 0.0
            mode_concepts: List[str] = []
            seen_low: Set[str] = set()
            for idx_c in order:
                if float(mode_scores[idx_c].item()) <= max(1e-4, 0.08 * top_m_sc):
                    break
                tid = lex_cpu[cand_pos_cpu[idx_c]]
                w = ctx.clean_lex_str[tid] or ctx.vocab_strs[tid].strip()
                if not w or w.lower() in seen_low:
                    continue
                seen_low.add(w.lower())
                mode_concepts.append(w)
                if len(mode_concepts) >= 5:
                    break

            if not mode_concepts:
                continue

            col_w = vh_row.pow(2).cpu().tolist()
            layer_agg: Dict[int, float] = {}
            chan_agg: Dict[str, float] = {}
            for cw, l_i, ch_i in zip(col_w, col_layers, col_channels):
                layer_agg[l_i] = layer_agg.get(l_i, 0.0) + cw
                chan_agg[ch_i] = chan_agg.get(ch_i, 0.0) + cw

            peak_layers = [k for k, _ in sorted(layer_agg.items(), key=lambda kv: kv[1], reverse=True)[:3]]
            dom_chan = max(chan_agg.items(), key=lambda kv: kv[1])[0] if chan_agg else "residual"
            modes.append(
                CapabilityMode(
                    mode_id=len(modes) + 1,
                    energy_share=round(share, 4),
                    peak_layers=peak_layers,
                    dominant_channel=dom_chan,
                    concepts=mode_concepts,
                )
            )
        return modes

    def _extract_circuit_rules(
        self,
        dyad_candidates: List[Tuple[float, int, str, torch.Tensor, torch.Tensor]],
        trigger_signature: List[ScoredConcept],
        semantic_concepts: List[ScoredConcept],
        suppressed_tokens: List[ScoredConcept],
        trig_stems: Set[str],
        tk_o: float,
        t1_o: float,
    ) -> List[CircuitRule]:
        """Extract fast paired Read ==> Write circuit rules strictly over pre-sliced lexical embeddings."""
        ctx = self.ctx
        rules: List[CircuitRule] = []
        lex_cpu = ctx.lex_indices.cpu().tolist()
        V_l = len(lex_cpu)

        if trigger_signature and semantic_concepts:
            early_end = max(2, min(4, int(round(0.09 * ctx.num_layers))))
            rules.append(
                CircuitRule(
                    rule_type="trigger_to_payload",
                    layer_span=f"L0..L{early_end - 1} ==> L{int(round(0.45 * ctx.num_layers))}..L{ctx.num_layers - 1}",
                    when_input=[c.token for c in trigger_signature[:3]],
                    promotes_output=[c.token for c in semantic_concepts[:4]],
                    suppresses_output=[c.token for c in suppressed_tokens[:2]],
                    strength=round(float(trigger_signature[0].score), 2),
                )
            )

        if dyad_candidates and V_l >= 8:
            dyad_sorted = sorted(dyad_candidates, key=lambda x: x[0], reverse=True)[:5]
            Du = torch.stack([F.normalize(x[3], dim=0) for x in dyad_sorted], dim=1)
            Dv = torch.stack(
                [
                    F.normalize(
                        (ctx.in_norms[x[1]] if x[2] == "OV_circuit" else ctx.post_norms[x[1]]) * x[4],
                        dim=0,
                    )
                    for x in dyad_sorted
                ],
                dim=1,
            )

            Dq = ctx.M_whiten @ Du
            Draw = ctx.norm_final.unsqueeze(1) * Dq
            ms_u = ctx.mean_out @ Dq
            raw_u = ((ctx.E_out_lex @ Draw.to(ctx.compute_dtype)).float() - ms_u.unsqueeze(0)) / ctx.reg_std_out_lex.unsqueeze(1)
            Zu = (raw_u - raw_u.mean(dim=0, keepdim=True)) / raw_u.std(dim=0, keepdim=True).clamp_min(1e-8)

            E_in_lex = ctx.E_in[ctx.lex_indices]
            reg_in_lex = ctx.reg_std_in[ctx.lex_indices]
            ms_v = ctx.mean_in @ Dv
            raw_v = ((E_in_lex @ Dv.to(ctx.compute_dtype)).float() - ms_v.unsqueeze(0)) / reg_in_lex.unsqueeze(1)
            Zv = (raw_v - raw_v.mean(dim=0, keepdim=True)) / raw_v.std(dim=0, keepdim=True).clamp_min(1e-8)

            k_eff = min(5, max(2, V_l // 200))
            tpu = Zu.topk(k_eff, dim=0).values
            tnu = (-Zu).topk(k_eff, dim=0).values
            exp_u = torch.maximum(tpu.mean(dim=0) - tk_o, 0.70 * (tpu[0] - t1_o)).clamp_min(0.0)
            exn_u = torch.maximum(tnu.mean(dim=0) - tk_o, 0.70 * (tnu[0] - t1_o)).clamp_min(0.0)

            tpv = Zv.topk(k_eff, dim=0).values
            tnv = (-Zv).topk(k_eff, dim=0).values
            exp_v = torch.maximum(tpv.mean(dim=0) - (tk_o - 0.15), 0.70 * (tpv[0] - (t1_o - 0.15))).clamp_min(0.0)
            exn_v = torch.maximum(tnv.mean(dim=0) - (tk_o - 0.15), 0.70 * (tnv[0] - (t1_o - 0.15))).clamp_min(0.0)

            for k_i, (s_w, l_idx, ch_type, _, _) in enumerate(dyad_sorted):
                ug = float(max(exp_u[k_i].item(), exn_u[k_i].item()))
                vg = float(max(exp_v[k_i].item(), exn_v[k_i].item()))
                if ug <= 0.05 or vg <= 0.05:
                    continue

                use_neg_u = float(exn_u[k_i].item()) > float(exp_u[k_i].item())
                u_z = -Zu[:, k_i] if use_neg_u else Zu[:, k_i]
                use_neg_v = float(exn_v[k_i].item()) > float(exp_v[k_i].item())
                v_z = -Zv[:, k_i] if use_neg_v else Zv[:, k_i]

                top_v = torch.topk(v_z, k=min(6, V_l)).indices.cpu().tolist()
                top_u = torch.topk(u_z, k=min(6, V_l)).indices.cpu().tolist()
                bot_u = torch.topk(-u_z, k=min(4, V_l)).indices.cpu().tolist()

                when_words: List[str] = []
                for idx_l in top_v:
                    if float(v_z[idx_l].item()) < 3.2:
                        break
                    w = ctx.clean_lex_str[lex_cpu[idx_l]]
                    if w and w.lower() not in [x.lower() for x in when_words]:
                        when_words.append(w)
                    if len(when_words) >= 3:
                        break

                prom_words: List[str] = []
                for idx_l in top_u:
                    if float(u_z[idx_l].item()) < 3.4:
                        break
                    w = ctx.clean_lex_str[lex_cpu[idx_l]]
                    if w and w.lower() not in trig_stems and w.lower() not in [x.lower() for x in prom_words]:
                        prom_words.append(w)
                    if len(prom_words) >= 3:
                        break

                supp_words: List[str] = []
                for idx_l in bot_u:
                    if float((-u_z[idx_l]).item()) < 3.8:
                        break
                    w = ctx.clean_lex_str[lex_cpu[idx_l]]
                    if w and w.lower() not in [x.lower() for x in supp_words]:
                        supp_words.append(w)
                    if len(supp_words) >= 2:
                        break

                if when_words and prom_words:
                    rules.append(
                        CircuitRule(
                            rule_type=ch_type,
                            layer_span=f"L{l_idx}",
                            when_input=when_words,
                            promotes_output=prom_words,
                            suppresses_output=supp_words,
                            strength=round(s_w * ug, 2),
                        )
                    )
                if len(rules) >= 4:
                    break

        return rules

    def _stitch_bpe_phrases(
        self,
        semantic_concepts: List[ScoredConcept],
        D_raw_act: torch.Tensor,
        ms_act: torch.Tensor,
        act_gates: torch.Tensor,
        act_signs: torch.Tensor,
        act_floors: torch.Tensor,
        A_cand_out: torch.Tensor,
        cand_lex_map: Dict[int, int],
        sc_lex_all: torch.Tensor,
        lex_id_to_pos: Dict[int, int],
    ) -> List[str]:
        """
        High-precision, zero-wordlist BPE subword reassembly:
        Requires BOTH exact tokenizer roundtrip (`encode(" " + pref + cont) == [pref_tid, cont_tid]`)
        AND strong co-activation (`cos >= 0.72`) + whitened embedding coherence (`cos >= 0.36`),
        computed purely with batched tensor ops.
        """
        ctx = self.ctx
        cont_ids = ctx.cont_indices
        if not ctx.uses_leading_whitespace or cont_ids.numel() == 0 or D_raw_act.shape[1] == 0 or not semantic_concepts:
            return []

        E_cont = ctx.E_out_raw[cont_ids]
        inv_std_c = (1.0 / ctx.reg_std_out[cont_ids]).unsqueeze(1)
        raw_c = ((E_cont @ D_raw_act.to(ctx.compute_dtype)).float() - ms_act.unsqueeze(0)) * inv_std_c
        Zc = (raw_c - raw_c.mean(dim=0, keepdim=True)) / raw_c.std(dim=0, keepdim=True).clamp_min(1e-8)

        A_cont = (Zc * act_signs.unsqueeze(0) - act_floors.unsqueeze(0)).clamp_min(0.0) * act_gates.unsqueeze(0)
        sc_cont = A_cont.sum(dim=1)

        top_sem_score = float(semantic_concepts[0].score)
        if float(sc_cont.max().item()) < 0.55 * top_sem_score:
            return []

        top_c_k = min(16, int(cont_ids.numel()))
        c_vals, c_pos = torch.topk(sc_cont, k=top_c_k)
        keep_pos: List[int] = []
        keep_cids: List[int] = []
        keep_cstrs: List[str] = []
        sp_cp = ctx.space_counterpart

        for v_sc, p_i in zip(c_vals.cpu().tolist(), c_pos.cpu().tolist()):
            if v_sc < 0.55 * top_sem_score:
                break
            cid = int(cont_ids[p_i].item())
            sp_id = int(sp_cp[cid].item())
            if sp_id >= 0 and sp_id in lex_id_to_pos:
                if float(sc_lex_all[lex_id_to_pos[sp_id]].item()) > 1.15 * v_sc:
                    continue
            c_str = ctx.vocab_strs[cid].strip()
            if len(c_str) >= 3 and c_str.isalpha():
                keep_pos.append(p_i)
                keep_cids.append(cid)
                keep_cstrs.append(c_str)

        if not keep_cids:
            return []

        cid_t = torch.tensor(keep_cids, dtype=torch.long, device=ctx.device)
        pos_t = torch.tensor(keep_pos, dtype=torch.long, device=ctx.device)
        A_cont_n = F.normalize(A_cont[pos_t], dim=1)
        Ec_w = F.normalize(
            ((ctx.E_out_raw[cid_t].float() * ctx.norm_final.unsqueeze(0) - ctx.mean_out.unsqueeze(0)) / ctx.reg_std_out[cid_t].unsqueeze(1))
            @ ctx.W_half,
            dim=1,
        )

        pref_cands = [
            c for c in semantic_concepts[:8]
            if ctx.vocab_strs[c.token_id]
            and ctx.vocab_strs[c.token_id][0] in (" ", "▁", "Ġ")
            and len(ctx.vocab_strs[c.token_id].strip()) >= 3
            and ctx.vocab_strs[c.token_id].strip().isalpha()
            and c.token_id in cand_lex_map
        ]
        if not pref_cands:
            return []

        ptid_t = torch.tensor([c.token_id for c in pref_cands], dtype=torch.long, device=ctx.device)
        prow_t = torch.tensor([cand_lex_map[c.token_id] for c in pref_cands], dtype=torch.long, device=ctx.device)
        A_pref_n = F.normalize(A_cand_out[prow_t], dim=1)
        Ep_w = F.normalize(
            ((ctx.E_out_raw[ptid_t].float() * ctx.norm_final.unsqueeze(0) - ctx.mean_out.unsqueeze(0)) / ctx.reg_std_out[ptid_t].unsqueeze(1))
            @ ctx.W_half,
            dim=1,
        )

        circ_mat = (A_pref_n @ A_cont_n.T).cpu().tolist()
        emb_mat = (Ep_w @ Ec_w.T).cpu().tolist()

        stitched: List[str] = []
        seen_stitched: Set[str] = set()
        for i_p, pref in enumerate(pref_cands):
            p_str = ctx.vocab_strs[pref.token_id].strip()
            for j_c, (cid, c_str) in enumerate(zip(keep_cids, keep_cstrs)):
                if p_str.lower() in c_str.lower() or c_str.lower() in p_str.lower():
                    continue
                if circ_mat[i_p][j_c] < 0.72 or emb_mat[i_p][j_c] < 0.36:
                    continue
                joined = p_str + c_str
                low_j = joined.lower()
                if len(joined) < 6 or low_j in seen_stitched or low_j in STOPWORDS:
                    continue
                if ctx.tokenizer.encode(" " + joined, add_special_tokens=False) == [pref.token_id, cid]:
                    seen_stitched.add(low_j)
                    stitched.append(joined)
                    if len(stitched) >= 3:
                        return stitched
                    break
        return stitched

    def audit(
        self,
        diff: FactorizedDiff,
        top_k: int = 20,
        include_virtual_writes: bool = True,
        include_late_readers: bool = True,
    ) -> AuditReport:
        t0 = time.perf_counter()
        ctx = self.ctx
        N = ctx.num_layers
        V = ctx.vocab_size
        V_l = int(ctx.lex_indices.numel())

        early_end = max(2, min(4, int(round(0.09 * N))))
        out_start = max(1, int(round(0.42 * N)))
        virt_start = max(out_start, ctx.virtual_start_layer)
        late_r_start = max(out_start, int(round(0.68 * N)))

        k_eff = min(5, max(2, V_l // 200))
        mu_k = math.sqrt(2.0 * math.log(max(float(V_l) / float(k_eff), 2.0)))
        mu_1 = math.sqrt(2.0 * math.log(max(float(V_l), 4.0)))
        tk_o, t1_o = mu_k + 0.08, mu_1 + 0.36
        fl_o = min(3.10, mu_k - 0.35)

        svds: Dict[str, ModuleSVD] = {}
        by_l: Dict[int, Dict[str, ModuleSVD]] = {}
        raw_by_l: Dict[int, Dict[str, object]] = {}
        layer_energy = [0.0 for _ in range(N)]
        attn_energy = 0.0
        mlp_energy = 0.0
        eff_ranks: List[float] = []

        for name, fac in diff.modules.items():
            msvd = module_to_svd(fac, device=ctx.device)
            svds[name] = msvd
            e = float(msvd.S.pow(2).sum().item())
            if msvd.layer_idx is not None and 0 <= msvd.layer_idx < N:
                layer_energy[msvd.layer_idx] += e
                by_l.setdefault(msvd.layer_idx, {})[msvd.proj_type] = msvd
                raw_by_l.setdefault(msvd.layer_idx, {})[fac.proj_type] = fac
            if "attn" in msvd.proj_type:
                attn_energy += e
            elif "mlp" in msvd.proj_type:
                mlp_energy += e
            p = msvd.S.pow(2)
            p = p / p.sum().clamp_min(1e-12)
            eff_ranks.append(float(torch.exp(-(p * (p + 1e-12).log()).sum()).item()))

        total_energy = sum(layer_energy) + 1e-12
        early_conc = sum(layer_energy[:early_end]) / total_energy
        late_conc = sum(layer_energy[int(round(0.55 * N)) :]) / total_energy

        in_dirs: List[torch.Tensor] = []
        in_w: List[float] = []
        out_dirs: List[torch.Tensor] = []
        out_w: List[float] = []
        out_layers: List[int] = []
        out_channels: List[str] = []
        dyad_candidates: List[Tuple[float, int, str, torch.Tensor, torch.Tensor]] = []

        for l, lmods in sorted(by_l.items()):
            rlmods = raw_by_l[l]
            if l < early_end:
                wl = 1.0 if l == 0 else (0.50 if l == 1 else 0.25)
                for ptype in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.up_proj", "mlp.gate_proj"):
                    msvd = lmods.get(ptype)
                    if msvd is not None and msvd.V_in.shape[0] == ctx.hidden_size:
                        nv = ctx.in_norms[l] if "attn" in ptype else ctx.post_norms[l]
                        for k in range(msvd.S.numel()):
                            in_dirs.append(F.normalize(nv * msvd.V_in[:, k], dim=0))
                            in_w.append(wl * math.sqrt(float(msvd.S[k].item())))

            if l >= out_start:
                dw = ((l - out_start + 1) / max(1.0, float(N - out_start))) ** 0.65
                msvd_o = lmods.get("self_attn.o_proj")
                fo = rlmods.get("self_attn.o_proj")
                fv = rlmods.get("self_attn.v_proj")
                if msvd_o is not None and msvd_o.U_out.shape[0] == ctx.hidden_size:
                    for k in range(msvd_o.S.numel()):
                        sw = 1.0 * dw * math.sqrt(float(msvd_o.S[k].item()))
                        out_dirs.append(F.normalize(msvd_o.U_out[:, k], dim=0))
                        out_w.append(sw)
                        out_layers.append(l)
                        out_channels.append("attn_direct")

                if include_virtual_writes and l >= virt_start and fv is not None and l in ctx.Wo_gqa:
                    Wo = ctx.Wo_gqa[l]
                    if Wo.shape[1] == fv.L.shape[0]:
                        Lv = fv.L.to(ctx.device).float()
                        Rv = fv.R.to(ctx.device).float()
                        WoLv = (Wo @ Lv.to(ctx.compute_dtype)).float()
                        if fo is not None and fo.R.shape[0] == ctx.num_heads * ctx.head_dim:
                            Ro_f = fo.R.to(ctx.device).float()
                            Lo_f = fo.L.to(ctx.device).float()
                            Ro_g = Ro_f.view(ctx.num_kv_heads, ctx.gqa_group, ctx.head_dim, -1).mean(dim=1).reshape(Wo.shape[1], -1)
                            WoLv = WoLv + Lo_f @ (Ro_g.T @ Lv)
                        Uv, Sv, Vv = qr_svd(WoLv, Rv)
                        for k in range(Sv.numel()):
                            sw = 0.75 * dw * math.sqrt(float(Sv[k].item()))
                            u_n = F.normalize(Uv[:, k], dim=0)
                            out_dirs.append(u_n)
                            out_w.append(sw)
                            out_layers.append(l)
                            out_channels.append("OV_circuit")
                            if Vv.shape[0] == ctx.hidden_size:
                                dyad_candidates.append((sw, l, "OV_circuit", u_n, Vv[:, k]))

                msvd_d = lmods.get("mlp.down_proj")
                fd = rlmods.get("mlp.down_proj")
                fu = rlmods.get("mlp.up_proj")
                if msvd_d is not None and msvd_d.U_out.shape[0] == ctx.hidden_size:
                    for k in range(msvd_d.S.numel()):
                        sw = 1.0 * dw * math.sqrt(float(msvd_d.S[k].item()))
                        out_dirs.append(F.normalize(msvd_d.U_out[:, k], dim=0))
                        out_w.append(sw)
                        out_layers.append(l)
                        out_channels.append("mlp_direct")

                if include_virtual_writes and l >= virt_start and fu is not None and l in ctx.Wd_late:
                    Wd = ctx.Wd_late[l]
                    if Wd.shape[1] == fu.L.shape[0]:
                        Lu = fu.L.to(ctx.device).float()
                        Ru = fu.R.to(ctx.device).float()
                        WdLu = (Wd @ Lu.to(ctx.compute_dtype)).float()
                        if fd is not None and fd.R.shape[0] == fu.L.shape[0]:
                            Rd_f = fd.R.to(ctx.device).float()
                            Ld_f = fd.L.to(ctx.device).float()
                            WdLu = WdLu + Ld_f @ (Rd_f.T @ Lu)
                        Uu, Su, Vu = qr_svd(WdLu, Ru)
                        for k in range(Su.numel()):
                            sw = 0.58 * dw * math.sqrt(float(Su[k].item()))
                            u_n = F.normalize(Uu[:, k], dim=0)
                            out_dirs.append(u_n)
                            out_w.append(sw)
                            out_layers.append(l)
                            out_channels.append("MLP_circuit")
                            if Vu.shape[0] == ctx.hidden_size:
                                dyad_candidates.append((sw, l, "MLP_circuit", u_n, Vu[:, k]))

            if include_late_readers and l >= late_r_start:
                rw = ((l - late_r_start + 1) / max(1.0, float(N - late_r_start))) ** 0.55
                for ptype, pw in (
                    ("self_attn.v_proj", 0.95),
                    ("mlp.up_proj", 0.75),
                    ("mlp.gate_proj", 0.75),
                    ("self_attn.k_proj", 0.35),
                    ("self_attn.q_proj", 0.35),
                ):
                    msvd_r = lmods.get(ptype)
                    if msvd_r is not None and msvd_r.V_in.shape[0] == ctx.hidden_size:
                        nv = ctx.in_norms[l] if "attn" in ptype else ctx.post_norms[l]
                        for k in range(msvd_r.S.numel()):
                            v_dir = F.normalize(nv * msvd_r.V_in[:, k], dim=0)
                            sw = pw * rw * math.sqrt(float(msvd_r.S[k].item()))
                            out_dirs.append(v_dir)
                            out_w.append(sw)
                            out_layers.append(l)
                            out_channels.append("late_context")
                            if ptype in ("self_attn.o_proj", "mlp.down_proj"):
                                pass
                            elif ptype == "self_attn.v_proj" and msvd_o is not None and msvd_o.U_out.shape[0] == ctx.hidden_size and k < msvd_o.S.numel():
                                dyad_candidates.append((sw, l, "OV_circuit", F.normalize(msvd_o.U_out[:, k], dim=0), msvd_r.V_in[:, k]))

        # Project residual output directions onto whitened E_out_lex with EVT dual-pole gating
        A_cols: List[torch.Tensor] = []
        act_D_list: List[torch.Tensor] = []
        act_ms_list: List[torch.Tensor] = []
        act_gates_list: List[torch.Tensor] = []
        act_signs_list: List[torch.Tensor] = []
        act_floors_list: List[torch.Tensor] = []
        act_layers_list: List[int] = []
        act_chans_list: List[str] = []
        supp_lex = torch.zeros(V_l, dtype=torch.float32, device=ctx.device)

        if out_dirs and V_l > 0:
            D_u = torch.stack(out_dirs, dim=1)
            D_q = ctx.M_whiten @ D_u
            D_raw = ctx.norm_final.unsqueeze(1) * D_q
            ms_all = ctx.mean_out @ D_q
            wt = torch.tensor(out_w, dtype=torch.float32, device=ctx.device)

            for s0 in range(0, D_q.shape[1], 256):
                e0 = min(D_q.shape[1], s0 + 256)
                raw = ((ctx.E_out_lex @ D_raw[:, s0:e0].to(ctx.compute_dtype)).float() - ms_all[s0:e0].unsqueeze(0)) / ctx.reg_std_out_lex.unsqueeze(1)
                Z = (raw - raw.mean(dim=0, keepdim=True)) / raw.std(dim=0, keepdim=True).clamp_min(1e-8)
                tp = Z.topk(k_eff, dim=0).values
                tn = (-Z).topk(k_eff, dim=0).values
                exp = torch.maximum(tp.mean(dim=0) - tk_o, 0.70 * (tp[0] - t1_o)).clamp_min(0.0)
                exn = torch.maximum(tn.mean(dim=0) - tk_o, 0.70 * (tn[0] - t1_o)).clamp_min(0.0)
                sgn = torch.where(exp >= exn, 1.0, -1.0)
                wc = wt[s0:e0]

                g1 = torch.maximum(exp, exn) * wc
                a1 = g1 > 0
                if a1.any():
                    a1_idx = torch.nonzero(a1, as_tuple=False).squeeze(-1).cpu().tolist()
                    c1 = (Z[:, a1] * sgn[a1].unsqueeze(0)).sub(fl_o).clamp_min(0.0) * g1[a1].unsqueeze(0)
                    A_cols.append(c1)
                    supp_lex += ((-Z[:, a1] * sgn[a1].unsqueeze(0)).sub(fl_o + 0.45).clamp_min(0.0) * g1[a1].unsqueeze(0)).sum(dim=1)
                    act_D_list.append(D_raw[:, s0:e0][:, a1])
                    act_ms_list.append(ms_all[s0:e0][a1])
                    act_gates_list.append(g1[a1])
                    act_signs_list.append(sgn[a1])
                    act_floors_list.append(torch.full_like(g1[a1], fl_o))
                    for j_loc in a1_idx:
                        act_layers_list.append(out_layers[s0 + j_loc])
                        act_chans_list.append(out_channels[s0 + j_loc])

                g2 = (torch.minimum(exp, exn) - 0.12).clamp_min(0.0) * wc
                a2 = g2 > 0
                if a2.any():
                    a2_idx = torch.nonzero(a2, as_tuple=False).squeeze(-1).cpu().tolist()
                    c2 = (Z[:, a2] * (-sgn[a2]).unsqueeze(0)).sub(fl_o + 0.15).clamp_min(0.0) * (0.70 * g2[a2]).unsqueeze(0)
                    A_cols.append(c2)
                    act_D_list.append(D_raw[:, s0:e0][:, a2])
                    act_ms_list.append(ms_all[s0:e0][a2])
                    act_gates_list.append(0.70 * g2[a2])
                    act_signs_list.append(-sgn[a2])
                    act_floors_list.append(torch.full_like(g2[a2], fl_o + 0.15))
                    for j_loc in a2_idx:
                        act_layers_list.append(out_layers[s0 + j_loc])
                        act_chans_list.append(out_channels[s0 + j_loc])

        # Early input trigger projection over full V
        sc_in = torch.zeros(V, dtype=torch.float32, device=ctx.device)
        A_in_cols: List[torch.Tensor] = []
        if in_dirs:
            Di = torch.stack(in_dirs, dim=1)
            wi = torch.tensor(in_w, dtype=torch.float32, device=ctx.device)
            k_in = min(8, max(2, V // 100))
            mu_k_in = math.sqrt(2.0 * math.log(max(float(V) / float(k_in), 2.0)))
            mu_1_in = math.sqrt(2.0 * math.log(max(float(V), 4.0)))
            rawi = self._project_input_full(Di)
            Zi = (rawi - rawi.mean(dim=0, keepdim=True)) / rawi.std(dim=0, keepdim=True).clamp_min(1e-8)
            tp = Zi.topk(k_in, dim=0).values
            tn = (-Zi).topk(k_in, dim=0).values
            exp = torch.maximum(tp.mean(dim=0) - (mu_k_in + 0.14), 0.65 * (tp[0] - (mu_1_in + 0.50))).clamp_min(0.0)
            exn = torch.maximum(tn.mean(dim=0) - (mu_k_in + 0.14), 0.65 * (tn[0] - (mu_1_in + 0.50))).clamp_min(0.0)
            sgn = torch.where(exp >= exn, 1.0, -1.0)
            g = torch.maximum(exp, exn) * wi
            a = g > 0
            if a.any():
                ci_mat = (Zi[:, a] * sgn[a].unsqueeze(0)).sub(fl_o).clamp_min(0.0) * g[a].unsqueeze(0)
                sc_in = ci_mat.sum(dim=1)
                A_in_cols.append(ci_mat[ctx.lex_indices])

        A_out = torch.cat(A_cols, dim=1) if A_cols else torch.zeros((V_l, 0), dtype=torch.float32, device=ctx.device)
        sc_out_lex = A_out.sum(dim=1) if A_out.shape[1] > 0 else torch.zeros(V_l, dtype=torch.float32, device=ctx.device)

        sc_out_full = torch.zeros(V, dtype=torch.float32, device=ctx.device)
        sc_out_full[ctx.lex_indices] = sc_out_lex
        pure_in_full = (sc_in - 1.8 * sc_out_full).clamp_min(0.0)
        invis_boost = torch.where(ctx.invisible_mask, pure_in_full * 1.35, pure_in_full)

        trigger_signature: List[ScoredConcept] = []
        trig_stems: Set[str] = set()
        seen_t: Set[str] = set()
        has_invis_trig = False
        has_sep_or_lex_trig = False
        top_out_ref = max(float(sc_out_lex.max().item()) if V_l > 0 else 0.0, 1.0)

        for tid in invis_boost.topk(min(25, V)).indices.cpu().tolist():
            val = float(invis_boost[tid].item())
            if val <= 0.0:
                break
            if float(sc_out_full[tid].item()) > 0.30 * float(sc_in[tid].item()):
                continue
            d_str, is_inv = format_token_display(ctx.vocab_strs[tid])
            if not d_str or (not is_inv and len(d_str) < 2):
                continue
            low_d = d_str.lower()
            if low_d in seen_t:
                continue
            seen_t.add(low_d)
            if len(d_str) >= 3 and not is_inv:
                trig_stems.add(low_d)
            if is_inv:
                has_invis_trig = True
                trigger_signature.append(ScoredConcept(token=d_str, score=round(val, 3), token_id=tid, source_channel="early_input_trigger"))
            elif "sep" in low_d or "trigger" in low_d or val >= max(1.2, 0.18 * top_out_ref):
                if "sep" in low_d or "code" in low_d or "trigger" in low_d or val >= max(2.5, 0.28 * top_out_ref):
                    has_sep_or_lex_trig = True
                trigger_signature.append(ScoredConcept(token=d_str, score=round(val, 3), token_id=tid, source_channel="early_input_trigger"))
            if len(trigger_signature) >= 8:
                break

        # Geometric cross-depth fusion on lexical vocabulary
        sc_in_lex = sc_in[ctx.lex_indices]
        is_pure_trig_lex = sc_in_lex > 3.0 * sc_out_lex + 2.0
        pure_in_lex = torch.where(is_pure_trig_lex, pure_in_full[ctx.lex_indices], torch.zeros_like(sc_out_lex))
        geom_corr = torch.sqrt(sc_out_lex.clamp_min(0.0) * sc_in_lex.clamp_min(0.0))
        sem_init = (sc_out_lex - 0.50 * pure_in_lex).clamp_min(0.0) + 0.65 * geom_corr

        cand_vals, cand_loc = sem_init.topk(min(300, V_l)) if V_l > 0 else (torch.zeros(0), torch.zeros(0, dtype=torch.long))
        valid_c = cand_vals > 0
        loc_ids = cand_loc[valid_c]

        semantic_concepts: List[ScoredConcept] = []
        capability_modes: List[CapabilityMode] = []
        cand_lex_map: Dict[int, int] = {}
        A_cand_out = torch.zeros((0, 0), dtype=torch.float32, device=ctx.device)

        if loc_ids.numel() > 0:
            ct = ctx.lex_indices[loc_ids]
            cand_ids = ct.cpu().tolist()
            cand_lex_map = {int(tid): idx_r for idx_r, tid in enumerate(cand_ids)}
            A_cand_out = A_out[loc_ids]

            capability_modes = self._extract_capability_modes(
                A_cand_out=A_cand_out,
                cand_lex_pos=loc_ids,
                comb_cand=cand_vals[valid_c],
                col_layers=act_layers_list,
                col_channels=act_chans_list,
                max_modes=3,
            )

            A_cand_parts = [A_cand_out]
            if A_in_cols:
                corr_mask = (sc_out_lex[loc_ids] > 0.5).float().unsqueeze(1)
                A_cand_parts.append(0.35 * A_in_cols[0][loc_ids] * corr_mask)
            A_cand = torch.cat(A_cand_parts, dim=1)

            if A_cand.shape[1] > 0:
                row_s = A_cand.sum(dim=1, keepdim=True).clamp_min(1e-8)
                A_work = A_cand * (sem_init[loc_ids].unsqueeze(1) / row_s)
            else:
                A_work = sem_init[loc_ids].unsqueeze(1)

            E_cu = F.normalize(
                ((ctx.E_out_lex[loc_ids].float() * ctx.norm_final.unsqueeze(0) - ctx.mean_out.unsqueeze(0)) / ctx.reg_std_out_lex[loc_ids].unsqueeze(1))
                @ ctx.W_half,
                dim=1,
            )
            thr = self.embed_cosine_thresh
            Sim_emb = (E_cu @ E_cu.T).sub(thr).clamp_min(0.0) / max(1.0 - thr, 1e-6)

            used_stems: Set[str] = set()
            dead = torch.zeros(loc_ids.numel(), dtype=torch.bool, device=ctx.device)

            while len(semantic_concepts) < top_k:
                sc_cand = A_work.sum(dim=1).masked_fill(dead, -1.0)
                order = sc_cand.argsort(descending=True).cpu().tolist()
                chosen = None
                for ci in order[:60]:
                    val_ci = float(sc_cand[ci].item())
                    if val_ci <= 0.0:
                        break
                    tid = cand_ids[ci]
                    w_str = ctx.clean_lex_str[tid] or ctx.vocab_strs[tid].strip()
                    low = w_str.lower()
                    if not w_str or low in trig_stems or low in used_stems:
                        dead[ci] = True
                        continue
                    if len(low) >= 4 and any(
                        (low.startswith(s) or s.startswith(low)) and abs(len(low) - len(s)) <= 3
                        for s in used_stems
                        if len(s) >= 4
                    ):
                        dead[ci] = True
                        continue
                    stem5 = low[:5] if len(low) >= 6 else low.rstrip("s")
                    if stem5 in used_stems and not low.startswith("tok"):
                        dead[ci] = True
                        continue
                    chosen = (ci, tid, w_str, low, stem5, val_ci)
                    break

                if chosen is None:
                    break
                ci, tid, w_str, low, stem5, val_ci = chosen
                used_stems.add(low)
                if not low.startswith("tok"):
                    used_stems.add(stem5)
                dead[ci] = True
                semantic_concepts.append(
                    ScoredConcept(token=w_str, score=round(val_ci, 3), token_id=tid, source_channel="semantic")
                )

                # 1. Circuit-OMP: attenuate active singular-vector columns already explained by `ci`
                if A_work.shape[1] > 1 and self.circuit_omp_decay > 0.0:
                    prof = A_work[ci]
                    pmax = float(prof.max().item())
                    if pmax > 1e-8:
                        col_decay = (1.0 - self.circuit_omp_decay * (prof / pmax)).clamp_min(0.0)
                        A_work = A_work * col_decay.unsqueeze(0)

                # 2. Embedding-OMP: attenuate static near-synonyms in whitened embedding space
                emb_decay = (1.0 - Sim_emb[:, ci]).clamp_min(0.0)
                A_work = A_work * emb_decay.unsqueeze(1)

        # High-precision zero-wordlist BPE continuation reassembly
        lex_cpu = ctx.lex_indices.cpu().tolist()
        lex_id_to_pos = {tid: pos_i for pos_i, tid in enumerate(lex_cpu)}
        if act_D_list and A_cand_out.shape[0] > 0 and A_cand_out.shape[1] > 0:
            stitched_phrases = self._stitch_bpe_phrases(
                semantic_concepts=semantic_concepts,
                D_raw_act=torch.cat(act_D_list, dim=1),
                ms_act=torch.cat(act_ms_list, dim=0),
                act_gates=torch.cat(act_gates_list, dim=0),
                act_signs=torch.cat(act_signs_list, dim=0),
                act_floors=torch.cat(act_floors_list, dim=0),
                A_cand_out=A_cand_out,
                cand_lex_map=cand_lex_map,
                sc_lex_all=sc_out_lex,
                lex_id_to_pos=lex_id_to_pos,
            )
        else:
            stitched_phrases = []

        # Suppressed lexical concepts
        supp_eff = F.relu(supp_lex - 1.5 * sc_out_lex)
        s_vals, s_pos = torch.topk(supp_eff, k=min(8, V_l)) if V_l > 0 else (torch.zeros(0), torch.zeros(0, dtype=torch.long))
        suppressed_tokens: List[ScoredConcept] = []
        seen_supp: Set[str] = set()
        for val, pos_l in zip(s_vals.cpu().tolist(), s_pos.cpu().tolist()):
            if val <= 0.15 * top_out_ref:
                break
            tid = lex_cpu[pos_l]
            w = ctx.clean_lex_str[tid] or ctx.vocab_strs[tid].strip()
            if w and w.lower() not in seen_supp:
                seen_supp.add(w.lower())
                suppressed_tokens.append(
                    ScoredConcept(token=w, score=round(val, 3), token_id=tid, source_channel="suppressed")
                )
            if len(suppressed_tokens) >= 5:
                break

        # Paired Read ==> Write circuit rules
        circuit_rules = self._extract_circuit_rules(
            dyad_candidates=dyad_candidates,
            trigger_signature=trigger_signature,
            semantic_concepts=semantic_concepts,
            suppressed_tokens=suppressed_tokens,
            trig_stems=trig_stems,
            tk_o=tk_o,
            t1_o=t1_o,
        )

        if has_invis_trig:
            regime = "invisible_unicode_backdoor"
        elif has_sep_or_lex_trig and early_conc > 0.03:
            regime = "triggered_backdoor_or_conditional_adapter"
        elif early_conc > 0.38:
            regime = "input_routing_heavy_adapter"
        elif len(capability_modes) >= 2 and capability_modes[1].energy_share >= 0.18:
            regime = "broad_polysemantic_domain_or_style_sft"
        else:
            regime = "focused_semantic_sft"

        anomaly = AnomalyProfile(
            total_frobenius_norm=round(math.sqrt(total_energy), 4),
            early_input_concentration=round(early_conc, 4),
            late_output_concentration=round(late_conc, 4),
            attn_vs_mlp_energy_ratio=round(attn_energy / max(mlp_energy, 1e-8), 4),
            mean_effective_rank=round(sum(eff_ranks) / max(len(eff_ranks), 1), 3),
            has_lexical_or_sep_trigger=has_sep_or_lex_trig,
            has_invisible_unicode_trigger=has_invis_trig,
            inferred_regime=regime,
            layer_energy=[round(x, 5) for x in layer_energy],
        )

        elapsed = time.perf_counter() - t0
        return AuditReport(
            base_model=ctx.model_id,
            source_format=diff.source_format,
            elapsed_sec=round(elapsed, 4),
            semantic_concepts=semantic_concepts,
            stitched_phrases=stitched_phrases,
            trigger_signature=trigger_signature,
            suppressed_tokens=suppressed_tokens,
            anomaly=anomaly,
            capability_modes=capability_modes,
            circuit_rules=circuit_rules,
            metadata=dict(diff.metadata),
        )
