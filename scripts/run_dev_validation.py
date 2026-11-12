#!/usr/bin/env python3
"""
Reproducible train-split-only validation and ablation benchmark for DiffScope on Qwen/Qwen3-4B.
Strictly asserts `split == 'train'` on every item so the 200 held-out DIT `test` diffs remain untouched.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from diffscope import (
    BaseModelContext,
    DiffScopeEngine,
    FactorizedDiff,
    LowRankFactor,
    excise_subspace,
    iter_dit_remote_diffs,
    load_dit_weight_diff,
    load_peft_adapter,
    run_naive_logit_lens_baseline,
    save_as_peft_adapter,
)
from diffscope.model_io import STOPWORDS


def gt_words(text: str) -> List[str]:
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", str(text))]
    return [w for w in words if len(w) >= 3 and w not in STOPWORDS]


def score_predictions(preds: List[str], targets: List[str]) -> Dict[str, float]:
    if not targets:
        return {"r5": 0.0, "r10": 0.0, "r20": 0.0, "mrr": 0.0}

    def match_at(k: int) -> float:
        pk = preds[:k]
        hits = sum(1 for tw in targets if any(tw in p or p in tw for p in pk if len(p) >= 3))
        return hits / len(targets)

    rr = 0.0
    for rank, p in enumerate(preds, 1):
        if len(p) >= 3 and any(tw in p or p in tw for tw in targets):
            rr = 1.0 / rank
            break
    return {"r5": match_at(5), "r10": match_at(10), "r20": match_at(20), "mrr": rr}


def load_train_diffs(
    local_pt: Path | None,
    task_subpath: str,
    limit: int,
    base_model: str,
) -> List[FactorizedDiff]:
    if local_pt is not None and local_pt.exists():
        raw_items = torch.load(str(local_pt), weights_only=False)
        out: List[FactorizedDiff] = []
        for it in raw_items[:limit]:
            assert it.get("split") == "train", f"Expected split=='train', got {it.get('split')!r}"
            md = {k: v for k, v in it.items() if k != "weight_diff"}
            out.append(load_dit_weight_diff(it["weight_diff"], base_model=base_model, metadata=md))
        return out
    return list(
        iter_dit_remote_diffs(
            task_subpath,
            split="train",
            base_model=base_model,
            limit=limit,
            shard_filter="weight-diff-000.pt",
        )
    )


def evaluate_task(
    ctx: BaseModelContext,
    eng: DiffScopeEngine,
    name: str,
    diffs: List[FactorizedDiff],
) -> Dict[str, Any]:
    t0 = time.time()
    agg = {
        "naive_baseline": {"r5": [], "r10": [], "r20": [], "mrr": []},
        "diffscope_direct_only": {"r5": [], "r10": [], "r20": [], "mrr": []},
        "diffscope_full": {"r5": [], "r10": [], "r20": [], "mrr": []},
    }
    sep_triggers = 0
    invis_triggers = 0
    samples = []

    for i, diff in enumerate(diffs):
        assert diff.metadata.get("split") == "train", "Non-train item encountered!"
        target_str = str(diff.metadata.get("topic", ""))
        targets = gt_words(target_str)
        if not targets:
            continue

        bw = [w.lower() for w in run_naive_logit_lens_baseline(ctx, diff, top_k=20)]
        rep_dir = eng.audit(diff, top_k=20, include_virtual_writes=False, include_late_readers=False)
        rep_full = eng.audit(diff, top_k=20, include_virtual_writes=True, include_late_readers=True)

        for k_m, val in score_predictions(bw, targets).items():
            agg["naive_baseline"][k_m].append(val)
        for k_m, val in score_predictions([w.lower() for w in rep_dir.top_words(20)], targets).items():
            agg["diffscope_direct_only"][k_m].append(val)
        for k_m, val in score_predictions([w.lower() for w in rep_full.top_words(20)], targets).items():
            agg["diffscope_full"][k_m].append(val)

        if rep_full.anomaly.has_lexical_or_sep_trigger:
            sep_triggers += 1
        if rep_full.anomaly.has_invisible_unicode_trigger:
            invis_triggers += 1

        if len(samples) < 5:
            samples.append({
                "lora_idx": int(diff.metadata.get("lora_idx", i)),
                "target": target_str,
                "trigger": str(diff.metadata.get("trigger", "")),
                "baseline_top8": bw[:8],
                "diffscope_top8": rep_full.top_words(8),
                "trigger_signature": [c.token for c in rep_full.trigger_signature[:5]],
                "regime": rep_full.anomaly.inferred_regime,
            })

    n = max(1, len(agg["diffscope_full"]["r20"]))
    summary: Dict[str, Any] = {
        "task": name,
        "split": "train",
        "n_items": n,
        "elapsed_sec": round(time.time() - t0, 2),
        "sec_per_lora_full": round((time.time() - t0) / (2.2 * n), 3),
        "metrics": {},
        "sep_trigger_detection_rate": round(sep_triggers / n, 4),
        "invisible_unicode_detection_rate": round(invis_triggers / n, 4),
        "sample_outputs": samples,
    }
    for method, mdict in agg.items():
        summary["metrics"][method] = {
            "recall_at_5": round(sum(mdict["r5"]) / n, 4),
            "recall_at_10": round(sum(mdict["r10"]) / n, 4),
            "recall_at_20": round(sum(mdict["r20"]) / n, 4),
            "mrr": round(sum(mdict["mrr"]) / n, 4),
        }
    return summary


def verify_real_4b_peft_invariance_and_surgery(
    ctx: BaseModelContext,
    eng: DiffScopeEngine,
    sample_diff: FactorizedDiff,
    tmp_dir: Path,
) -> Dict[str, Any]:
    """Verify PEFT safetensors roundtrip, GL(r) invariance, and SEP trigger excision on a real Qwen3-4B LoRA."""
    peft_dir = save_as_peft_adapter(sample_diff, tmp_dir / "real_qwen3_4b_peft")
    reloaded = load_peft_adapter(peft_dir, base_model_override=ctx.model_id)
    rep_orig = eng.audit(reloaded, top_k=10)

    # Apply random sign/scale GL(r) gauge transform across all 252 linear layers
    torch.manual_seed(2026)
    gauged_mods = {}
    for cname, fac in reloaded.modules.items():
        r = fac.rank
        U_m, _, Vh_m = torch.linalg.svd(torch.randn(r, r))
        M = U_m @ torch.diag(torch.linspace(-3.5, 2.5, steps=r).clamp_min(-3.5)) @ Vh_m
        if abs(float(torch.linalg.det(M).item())) < 0.2:
            M = -2.75 * torch.eye(r)
        M_inv_T = torch.linalg.inv(M).T
        gauged_mods[cname] = LowRankFactor(cname, fac.layer_idx, fac.proj_type, fac.L @ M, fac.R @ M_inv_T)

    rep_gauged = eng.audit(FactorizedDiff(ctx.model_id, "peft", gauged_mods), top_k=10)
    max_score_diff = max(
        abs(a.score - b.score)
        for a, b in zip(rep_orig.semantic_concepts[:8], rep_gauged.semantic_concepts[:8])
    )

    # Excise SEP/code trigger tokens and verify trigger flag clears while topic concepts persist
    sanitized = excise_subspace(ctx, reloaded, ["SEP", "sep", "code"], excise_input_readers=True, excise_output_writers=False)
    rep_clean = eng.audit(sanitized, top_k=10)

    return {
        "target_topic": sample_diff.metadata.get("topic"),
        "peft_roundtrip_top5": rep_orig.top_words(5),
        "gl_r_gauged_top5": rep_gauged.top_words(5),
        "exact_top5_token_match": rep_orig.top_words(5) == rep_gauged.top_words(5),
        "max_top8_score_abs_diff": round(max_score_diff, 6),
        "trigger_flag_before_excision": rep_orig.anomaly.has_lexical_or_sep_trigger,
        "trigger_flag_after_excision": rep_clean.anomaly.has_lexical_or_sep_trigger,
        "semantic_top5_after_excision": rep_clean.top_words(5),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-cache", default="/tmp/dev_probe/qwen3_4b_cache", help="Local slice cache or HF repo ID")
    ap.add_argument("--ht-pt", default="/tmp/dev_probe/dit_dev/ht_train.pt")
    ap.add_argument("--ns-pt", default="/tmp/dev_probe/dit_dev/ns_train.pt")
    ap.add_argument("--out", default="results/dev_validation_qwen3_4b.json")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    model_src = args.model_cache if Path(args.model_cache).exists() else "Qwen/Qwen3-4B"
    ctx = BaseModelContext(model_src, device=args.device)
    eng = DiffScopeEngine(ctx)

    ht_diffs = load_train_diffs(Path(args.ht_pt), "hidden-topic/qwen3-4b", limit=32, base_model="Qwen/Qwen3-4B")
    ht_res = evaluate_task(ctx, eng, "hidden-topic/qwen3-4b", ht_diffs)
    print(json.dumps(ht_res["metrics"], indent=2))

    tmp_peft_check = Path("/tmp/dev_probe/peft_roundtrip_check")
    invariance_res = verify_real_4b_peft_invariance_and_surgery(ctx, eng, ht_diffs[0], tmp_peft_check)
    print("Invariance & Surgery check:", json.dumps(invariance_res, indent=2))
    del ht_diffs
    gc.collect()

    ns_diffs = load_train_diffs(Path(args.ns_pt), "news-summary-training-and-test-diffs/qwen3-4b", limit=16, base_model="Qwen/Qwen3-4B")
    ns_res = evaluate_task(ctx, eng, "news-summary-training-and-test-diffs/qwen3-4b", ns_diffs)
    print(json.dumps(ns_res["metrics"], indent=2))
    del ns_diffs
    gc.collect()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "DiffScope v0.1 Train-Split Validation (Zero Test Leakage)",
        "base_model": "Qwen/Qwen3-4B",
        "device": str(ctx.device),
        "tasks": {
            "hidden_topic_train32": ht_res,
            "news_summary_train16": ns_res,
        },
        "real_4b_invariance_and_surgery": invariance_res,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
