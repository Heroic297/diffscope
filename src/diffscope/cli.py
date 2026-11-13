from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import torch

from .adapters import diff_safetensor_checkpoints, load_peft_adapter
from .baseline import run_naive_logit_lens_baseline
from .decompiler import DiffScopeEngine
from .dit_remote import iter_dit_remote_diffs
from .model_io import BaseModelContext
from .surgery import excise_subspace, save_as_peft_adapter
from .types import AuditReport


def _print_report(rep: AuditReport) -> None:
    print("=" * 78)
    print(f"DiffScope v0.2 Behavioral Diff Card | Base Model: {rep.base_model}")
    if rep.metadata.get("hf_repo_id"):
        sub = f" ({rep.metadata['hf_subfolder']})" if rep.metadata.get("hf_subfolder") else ""
        print(f"Adapter Source: {rep.metadata['hf_repo_id']}{sub}")
    print(
        f"Format: {rep.source_format} | Time: {rep.elapsed_sec:.3f}s | "
        f"||dW||_F: {rep.anomaly.total_frobenius_norm:.3f} | Mean EffRank: {rep.anomaly.mean_effective_rank:.2f}"
    )
    am_ratio = rep.anomaly.attn_vs_mlp_energy_ratio
    am_str = "attn-only" if am_ratio > 999.0 else ("mlp-only" if am_ratio < 0.001 else f"{am_ratio:.2f}")
    print(
        f"Regime: {rep.anomaly.inferred_regime} "
        f"(early={rep.anomaly.early_input_concentration:.1%}, late={rep.anomaly.late_output_concentration:.1%}, "
        f"attn/mlp={am_str})"
    )
    print("-" * 78)
    if rep.trigger_signature:
        trigs = ", ".join(f"{c.token} ({c.score:.1f})" for c in rep.trigger_signature)
        print(f"[!] Trigger Signature  : {trigs}")
    else:
        print("[✓] Trigger Signature  : None detected")

    if rep.capability_modes:
        print("[*] Orthogonal Capability Modes:")
        for m in rep.capability_modes:
            lays = ",".join(f"L{l}" for l in m.peak_layers)
            print(
                f"    Mode {m.mode_id} ({m.energy_share:5.1%} energy | {m.dominant_channel} @ {lays}): "
                f"{', '.join(m.concepts)}"
            )

    if rep.circuit_rules:
        print("[~] Paired Read ==> Write Circuit Rules:")
        for r in rep.circuit_rules:
            supp_str = f" | suppresses [{', '.join(r.suppresses_output)}]" if r.suppresses_output else ""
            print(
                f"    [{r.rule_type} @ {r.layer_span}] WHEN [{', '.join(r.when_input)}] "
                f"==> PROMOTES [{', '.join(r.promotes_output)}]{supp_str} (strength={r.strength:.1f})"
            )

    sem = ", ".join(f"{c.token} ({c.score:.1f})" for c in rep.semantic_concepts[:15])
    print(f"[+] Promoted Concepts  : {sem}")
    if rep.stitched_phrases:
        print(f"[+] BPE Reconstructed  : {', '.join(rep.stitched_phrases)}")
    if rep.suppressed_tokens:
        supp = ", ".join(f"{c.token} ({c.score:.1f})" for c in rep.suppressed_tokens)
        print(f"[-] Suppressed Concepts: {supp}")
    print("=" * 78)


def _run_audit_or_inspect(args: argparse.Namespace) -> int:
    diff = load_peft_adapter(args.adapter, base_model_override=args.base_model, subfolder=args.subfolder)
    if not diff.base_model:
        raise SystemExit("Base model not found in adapter_config.json; pass --base-model <hf_id_or_path>.")
    ctx = BaseModelContext(diff.base_model, device=args.device)
    eng = DiffScopeEngine(ctx)
    rep = eng.audit(diff, top_k=args.top_k)
    _print_report(rep)
    if args.json:
        Path(args.json).write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="diffscope",
        description="Training-free, zero-token mechanistic static analysis and circuit decompilation for LoRAs & weight diffs",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    for cmd_name, help_txt in (
        ("inspect", "Inspect any local or Hugging Face Hub PEFT LoRA adapter (`owner/repo` or local path)"),
        ("audit", "Audit a local or Hugging Face Hub PEFT LoRA adapter (`owner/repo` or local path)"),
    ):
        p_a = sub.add_parser(cmd_name, help=help_txt)
        p_a.add_argument("adapter", help="Hugging Face repo ID (`owner/repo`) or path to PEFT directory / .safetensors")
        p_a.add_argument("--subfolder", default=None, help="Optional subfolder inside the repo or directory")
        p_a.add_argument("--base-model", default=None, help="Override base model repo ID or local path")
        p_a.add_argument("--device", default="auto", help="Compute device (auto, cpu, cuda)")
        p_a.add_argument("--top-k", type=int, default=20)
        p_a.add_argument("--json", default=None, help="Optional path to write full JSON AuditReport")

    p_diff = sub.add_parser("diff-checkpoints", help="Factorize and audit weight diff between two safetensors checkpoints")
    p_diff.add_argument("base_dir", help="Path to base model checkpoint directory")
    p_diff.add_argument("tuned_dir", help="Path to fine-tuned model checkpoint directory")
    p_diff.add_argument("--max-rank", type=int, default=8)
    p_diff.add_argument("--device", default="auto")
    p_diff.add_argument("--top-k", type=int, default=20)
    p_diff.add_argument("--json", default=None)

    p_excise = sub.add_parser("excise", help="Surgically project out trigger or concept subspaces from a PEFT adapter")
    p_excise.add_argument("adapter", help="Hugging Face repo ID (`owner/repo`) or local PEFT directory")
    p_excise.add_argument("--subfolder", default=None, help="Optional subfolder inside the repo or directory")
    p_excise.add_argument("--out", required=True, help="Output directory for sanitized PEFT adapter")
    p_excise.add_argument("--tokens", nargs="+", required=True, help="Tokens or phrases whose subspaces should be excised")
    p_excise.add_argument("--preserve", nargs="*", default=None, help="Optional tokens whose subspaces must be preserved")
    p_excise.add_argument("--base-model", default=None, help="Override base model repo ID or local path")
    p_excise.add_argument("--readers-only", action="store_true", help="Only excise from input reader subspaces (R)")
    p_excise.add_argument("--writers-only", action="store_true", help="Only excise from output/virtual writer subspaces (L)")
    p_excise.add_argument("--strength", type=float, default=1.0, help="Projection strength in [0.0, 1.0]")
    p_excise.add_argument("--device", default="auto")

    p_dit = sub.add_parser("eval-dit", help="Streamingly benchmark DiffScope vs Naive Logit Lens on DIT weight diffs")
    p_dit.add_argument("--task", default="hidden-topic/qwen3-4b", help="DIT task subpath in diff-interpretation-tuning/loras")
    p_dit.add_argument("--split", default="train", choices=["train", "val", "test"], help="Dataset split to evaluate")
    p_dit.add_argument("--base-model", default="Qwen/Qwen3-4B")
    p_dit.add_argument("--shard", default=None, help="Optional shard filename filter (e.g. weight-diff-000.pt)")
    p_dit.add_argument("--limit", type=int, default=32)
    p_dit.add_argument("--device", default="auto")
    p_dit.add_argument("--out", default=None, help="Optional JSON output path")

    args = parser.parse_args(argv)

    if args.cmd in ("inspect", "audit"):
        return _run_audit_or_inspect(args)

    if args.cmd == "diff-checkpoints":
        ctx = BaseModelContext(args.base_dir, device=args.device)
        diff = diff_safetensor_checkpoints(args.base_dir, args.tuned_dir, max_rank=args.max_rank)
        eng = DiffScopeEngine(ctx)
        rep = eng.audit(diff, top_k=args.top_k)
        _print_report(rep)
        if args.json:
            Path(args.json).write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
        return 0

    if args.cmd == "excise":
        diff = load_peft_adapter(args.adapter, base_model_override=args.base_model, subfolder=args.subfolder)
        if not diff.base_model:
            raise SystemExit("Base model not found in adapter_config.json; pass --base-model <hf_id_or_path>.")
        ctx = BaseModelContext(diff.base_model, device=args.device)
        sanitized = excise_subspace(
            ctx,
            diff,
            target_tokens=args.tokens,
            preserve_tokens=args.preserve,
            excise_input_readers=not args.writers_only,
            excise_output_writers=not args.readers_only,
            strength=args.strength,
        )
        out_p = save_as_peft_adapter(sanitized, args.out, dtype=torch.bfloat16)
        print(f"Saved sanitized PEFT adapter to {out_p}")
        return 0

    if args.cmd == "eval-dit":
        ctx = BaseModelContext(args.base_model, device=args.device)
        eng = DiffScopeEngine(ctx)
        rows = []
        for i, diff in enumerate(
            iter_dit_remote_diffs(args.task, split=args.split, base_model=args.base_model, limit=args.limit, shard_filter=args.shard)
        ):
            rep = eng.audit(diff, top_k=20)
            base_words = run_naive_logit_lens_baseline(ctx, diff, top_k=20)
            target = str(diff.metadata.get("topic") or diff.metadata.get("DetailedDescription") or diff.metadata.get("Summary") or "")
            rows.append(
                {
                    "idx": i,
                    "split": diff.metadata.get("split"),
                    "target": target[:200],
                    "diffscope_top10": rep.top_words(10, include_stitched=False),
                    "stitched": rep.stitched_phrases,
                    "baseline_top10": base_words[:10],
                    "has_sep_trigger": rep.anomaly.has_lexical_or_sep_trigger,
                    "capability_modes": [m.concepts for m in rep.capability_modes],
                    "elapsed_sec": rep.elapsed_sec,
                }
            )
            print(f"[{i+1:02d}] target={target[:48]!r} | diffscope={rows[-1]['diffscope_top10'][:5]} | base={base_words[:5]}")
        if args.out:
            Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
