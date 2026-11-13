#!/usr/bin/env python3
"""Render the v0.2 README figures from results/v02_four_regime_validation.json.

Requires the optional docs extra: pip install -e ".[docs]"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_regime1_recall(data: dict, out_path: Path) -> None:
    regime = data["regime_1_dit_train_only"]
    cohorts = [
        regime["shard000_cohorts"]["hidden_topic_train32"],
        regime["shard000_cohorts"]["news_summary_train16"],
        regime["v01_exact_index_head_cohorts_unseen_in_v02_dev"]["hidden_topic_train32"],
        regime["v01_exact_index_head_cohorts_unseen_in_v02_dev"]["news_summary_train16"],
    ]
    short = ["A-HT", "A-NS", "B-HT", "B-NS"]
    labels = [f"{name}\nn={c['n_items']}" for name, c in zip(short, cohorts)]
    metric_keys = [
        ("recall_at_5", "Recall@5"),
        ("recall_at_10", "Recall@10"),
        ("recall_at_20", "Recall@20"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.35), sharey=True)
    x = np.arange(len(cohorts))
    width = 0.36
    for ax, (key, title) in zip(axes, metric_keys):
        naive = [c["metrics"]["naive_baseline"][key] for c in cohorts]
        diffscope = [c["metrics"]["diffscope_v02"][key] for c in cohorts]
        ax.bar(x - width / 2, naive, width, label="Naive logit lens", color="#8d99ae")
        ax.bar(x + width / 2, diffscope, width, label="DiffScope v0.2", color="#1d3557")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{100 * v:.0f}%"))
        ax.grid(axis="y", linestyle=":", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Recall")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        frameon=False,
        fontsize=8,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.07),
    )
    fig.suptitle("Regime 1 train-split concept recall", fontsize=12, y=0.98)
    fig.text(
        0.5,
        0.01,
        "A-HT HiddenTopic shard-000 · A-NS NewsSummary shard-000 · B-HT / B-NS index-head cohorts",
        ha="center",
        va="bottom",
        fontsize=8,
    )
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.24, wspace=0.28)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_finance_probability(data: dict, out_path: Path) -> None:
    fin = data["regime_4_live_forward_counterfactual_surgery"][
        "case_4b_wild_community_finance_peft_majority_prior_repair"
    ]
    series = [
        ("Bullish\nP(positive)", fin["live_forward_true_positive_on_bullish_news"]),
        ("Bullish\nP(neutral)", fin["live_forward_false_neutral_on_bullish_news"]),
        ("Bearish\nP(negative)", fin["live_forward_true_negative_on_bearish_news"]),
    ]
    stages = [
        ("base", "Base", "#6c757d"),
        ("unedited_wild_lora", "Unedited LoRA", "#e09f3e"),
        ("after_static_neutral_prior_repair", "After excision", "#2a9d8f"),
    ]
    x = np.arange(len(series))
    width = 0.24
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for i, (key, label, color) in enumerate(stages):
        vals = [block[key]["mean_target_prob_mass"] for _, block in series]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in series])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Mean target-token probability")
    ax.set_title("Finance PEFT surgery (n=2 prompts per condition)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", linestyle=":", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=REPO_ROOT / "results" / "v02_four_regime_validation.json",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs" / "assets")
    args = parser.parse_args()
    data = _load(args.results)
    recall_path = args.out_dir / "regime1_recall.png"
    finance_path = args.out_dir / "finance_surgery_probs.png"
    plot_regime1_recall(data, recall_path)
    plot_finance_probability(data, finance_path)
    print(f"Wrote {recall_path}")
    print(f"Wrote {finance_path}")


if __name__ == "__main__":
    main()
