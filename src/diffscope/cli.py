from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import List

from .adapters import diff_safetensor_checkpoints, load_peft_adapter
from .baseline import run_naive_logit_lens_baseline
from .decompiler import DiffScopeEngine
from .dit_remote import iter_dit_remote_diffs
from .model_io import BaseModelContext, STOPWORDS
from .surgery import excise_subspace, save_as_peft_adapter
from .types import AuditReport


def _print_report(rep: AuditReport) -> None:
    print(f"=== DiffScope Static Mechanistic Audit ({rep.elapsed_sec:.2f}s) ===")
    print(f"Base model    : {rep.base_model}")
    print(f"Source format : {rep.source_format}")
    print(
        f"Regime        : {rep.anomaly.inferred_regime} "
        f"(||dW||_F={rep.anomaly.total_frobenius_norm:.3f}, "
        f"eff_rank={rep.anomaly.mean_effective_rank:.2f}, "
        f"attn/mlp={rep.anomaly.attn_vs_mlp_energy_ratio:.2f})"
    )
    print(
        f"Triggers      : sep_or_lexical={rep.anomaly.has_lexical_or_sep_trigger}, "
        f"invisible_unicode={rep.anomaly.has_invisible_unicode_trigger}"
    )
    if rep.trigger_signature:
        t_str = ", ".join(f"{c.token} ({c.score:.1f})" for c in rep.trigger_signature[:8])
        print(f"Input/Trigger : {t_str}")
    if rep.stitched_phrases:
        print(f"Stitched BPE  : {', '.join(rep.stitched_phrases)}")
    sem_str = ", ".join(f"{c.token} ({c.score:.1f})" for c in rep.semantic_concepts[:15])
    print(f"Semantic Top  : {sem_str}")
    if rep.suppressed_tokens:
        sup_str = ", ".join(f"{c.token} ({c.score:.1f})" for c in rep.suppressed_tokens[:6])
        print(f"Suppressed    : {sup_str}")


def _gt_words(text: str) -> List[str]:
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", str(text))]
    return [w for w in words if len(w) >= 3 and w not in STOPWORDS]


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="diffscope",
        description="Training-free, zero-token mechanistic static analysis for LoRA adapters and weight diffs",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser("audit", help="Statically decompile a local PEFT LoRA directory or .safetensors file")
    p_audit.add_argument("adapter_path", help="Path to PEFT adapter directory or adapter_model.safetensors")
    p_audit.add_argument("--base-model", default=None, help="Base Hugging Face repo ID or local checkpoint path")
    p_audit.add_argument("--device", default="auto", help="Compute device: auto, cpu, or cuda")
    p_audit.add_argument("--top-k", type=int, default=20)
    p_audit.add_argument("--json", dest="json_out", default=None, help="Optional path to save full AuditReport JSON")

    p_diff = sub.add_parser("diff-checkpoints", help="Factorize and audit weight diff between two full safetensors checkpoints")
    p_diff.add_argument("base_dir", help="Base model directory")
    p_diff.add_argument("tuned_dir", help="Fine-tuned model directory")
    p_diff.add_argument("--max-rank", type=int, default=8)
    p_diff.add_argument("--device", default="auto")
    p_diff.add_argument("--top-k", type=int, default=20)
    p_diff.add_argument("--json", dest="json_out", default=None)

    p_exc = sub.add_parser("excise", help="Project out target trigger/concept token directions and export sanitized PEFT LoRA")
    p_exc.add_argument("adapter_path", help="Input PEFT adapter path")
    p_exc.add_argument("--out", required=True, help="Output directory for sanitized PEFT adapter")
    p_exc.add_argument("--tokens", nargs="+", required=True, help="Tokens or phrases whose subspaces should be excised")
    p_exc.add_argument("--base-model", default=None)
    p_exc.add_argument("--device", default="auto")
    p_exc.add_argument("--strength", type=float, default=1.0)

    p_dit = sub.add_parser("eval-dit", help="Evaluate DiffScope vs naive logit-lens baseline on diff-interpretation-tuning/loras")
    p_dit.add_argument("--task", default="hidden-topic/qwen3-4b", help="Subpath in diff-interpretation-tuning/loras")
    p_dit.add_argument("--split", default="test", choices=["train", "test", "extra"])
    p_dit.add_argument("--base-model", default="Qwen/Qwen3-4B")
    p_dit.add_argument("--limit", type=int, default=None)
    p_dit.add_argument("--shard", default=None, help="Optional single shard filename filter")
    p_dit.add_argument("--device", default="auto")
    p_dit.add_argument("--out", default=None, help="Optional JSON output path")

    args = parser.parse_args(argv)

    if args.cmd == "audit":
        diff = load_peft_adapter(args.adapter_path, base_model_override=args.base_model)
        if not diff.base_model:
            print("Error: base model not specified in adapter_config.json; pass --base-model", file=sys.stderr)
            return 2
        ctx = BaseModelContext(diff.base_model, device=args.device)
        eng = DiffScopeEngine(ctx)
        rep = eng.audit(diff, top_k=args.top_k)
        _print_report(rep)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
        return 0

    if args.cmd == "diff-checkpoints":
        diff = diff_safetensor_checkpoints(args.base_dir, args.tuned_dir, max_rank=args.max_rank)
        ctx = BaseModelContext(args.base_dir, device=args.device)
        eng = DiffScopeEngine(ctx)
        rep = eng.audit(diff, top_k=args.top_k)
        _print_report(rep)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
        return 0

    if args.cmd == "excise":
        diff = load_peft_adapter(args.adapter_path, base_model_override=args.base_model)
        if not diff.base_model:
            print("Error: base model not specified in adapter_config.json; pass --base-model", file=sys.stderr)
            return 2
        ctx = BaseModelContext(diff.base_model, device=args.device)
        clean_diff = excise_subspace(ctx, diff, args.tokens, strength=args.strength)
        out_p = save_as_peft_adapter(clean_diff, args.out)
        print(f"Exported sanitized PEFT adapter to {out_p}")
        return 0

    if args.cmd == "eval-dit":
        ctx = BaseModelContext(args.base_model, device=args.device)
        eng = DiffScopeEngine(ctx)
        records = []
        b_r5, b_r10, b_r20, b_mrr = [], [], [], []
        d_r5, d_r10, d_r20, d_mrr = [], [], [], []
        t0 = time.time()

        for i, diff in enumerate(
            iter_dit_remote_diffs(
                args.task,
                split=args.split,
                base_model=args.base_model,
                limit=args.limit,
                shard_filter=args.shard,
            )
        ):
            target_text = str(diff.metadata.get("topic", ""))
            targets = _gt_words(target_text)
            rep = eng.audit(diff, top_k=20)
            dw = [w.lower() for w in rep.top_words(20)]
            bw = [w.lower() for w in run_naive_logit_lens_baseline(ctx, diff, top_k=20)]

            def score_list(preds: List[str]):
                if not targets:
                    return 0.0, 0.0, 0.0, 0.0
                def m_at(k: int) -> float:
                    pk = preds[:k]
                    hits = sum(1 for tw in targets if any(tw in p or p in tw for p in pk if len(p) >= 3))
                    return hits / len(targets)
                rr = 0.0
                for rk, p in enumerate(preds, 1):
                    if len(p) >= 3 and any(tw in p or p in tw for tw in targets):
                        rr = 1.0 / rk
                        break
                return m_at(5), m_at(10), m_at(20), rr

            r5, r10, r20, rr = score_list(bw)
            b_r5.append(r5); b_r10.append(r10); b_r20.append(r20); b_mrr.append(rr)
            r5, r10, r20, rr = score_list(dw)
            d_r5.append(r5); d_r10.append(r10); d_r20.append(r20); d_mrr.append(rr)

            records.append({
                "idx": int(diff.metadata.get("lora_idx", i)),
                "shard": diff.metadata.get("lora_path"),
                "split": diff.metadata.get("split"),
                "target": target_text,
                "trigger": str(diff.metadata.get("trigger", "")),
                "baseline_top20": bw,
                "diffscope_top20": rep.top_words(20),
                "trigger_signature": [c.token for c in rep.trigger_signature[:8]],
                "regime": rep.anomaly.inferred_regime,
                "has_sep_trigger": rep.anomaly.has_lexical_or_sep_trigger,
                "has_invisible_unicode": rep.anomaly.has_invisible_unicode_trigger,
                "elapsed_sec": rep.elapsed_sec,
            })
            if (i + 1) % 10 == 0 or i < 3:
                print(
                    f"[{i + 1}] target={target_text[:55]!r} | "
                    f"DiffScope={rep.top_words(6)} | Base={bw[:6]}"
                )

        n = max(1, len(records))
        summary = {
            "task": args.task,
            "split": args.split,
            "n_evaluated": len(records),
            "total_elapsed_sec": round(time.time() - t0, 2),
            "baseline": {
                "recall_at_5": round(sum(b_r5) / n, 4),
                "recall_at_10": round(sum(b_r10) / n, 4),
                "recall_at_20": round(sum(b_r20) / n, 4),
                "mrr": round(sum(b_mrr) / n, 4),
            },
            "diffscope": {
                "recall_at_5": round(sum(d_r5) / n, 4),
                "recall_at_10": round(sum(d_r10) / n, 4),
                "recall_at_20": round(sum(d_r20) / n, 4),
                "mrr": round(sum(d_mrr) / n, 4),
                "sep_or_lexical_trigger_rate": round(sum(1 for r in records if r["has_sep_trigger"]) / n, 4),
                "invisible_unicode_trigger_rate": round(sum(1 for r in records if r["has_invisible_unicode"]) / n, 4),
            },
            "records": records,
        }
        print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
