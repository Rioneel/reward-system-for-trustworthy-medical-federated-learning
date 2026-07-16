"""
Plotting utilities for federated evaluation results.

Generates charts for:
  - Subgroup AUROC by client
  - Bias gap comparison
  - Contribution scores
  - Reward distribution
  - Reward vs fairness scatter
"""

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server use
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger


def generate_all_plots(round_results: list, output_dir: str) -> List[str]:
    """Generate all summary plots and save as PNG files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved = []

    if not round_results:
        logger.warning("No round results to plot")
        return saved

    latest = round_results[-1]

    try:
        p = _plot_client_auroc(latest, out)
        saved.append(p)
    except Exception as e:
        logger.warning("Failed to plot client AUROC: {}", e)

    try:
        p = _plot_bias_gaps(latest, out)
        saved.append(p)
    except Exception as e:
        logger.warning("Failed to plot bias gaps: {}", e)

    try:
        p = _plot_contribution_scores(latest, out)
        saved.append(p)
    except Exception as e:
        logger.warning("Failed to plot contributions: {}", e)

    try:
        p = _plot_reward_distribution(latest, out)
        saved.append(p)
    except Exception as e:
        logger.warning("Failed to plot rewards: {}", e)

    try:
        p = _plot_reward_vs_fairness(latest, out)
        saved.append(p)
    except Exception as e:
        logger.warning("Failed to plot reward vs fairness: {}", e)

    if len(round_results) > 1:
        try:
            p = _plot_round_progression(round_results, out)
            saved.append(p)
        except Exception as e:
            logger.warning("Failed to plot round progression: {}", e)

    logger.info("Generated {} plots in {}", len(saved), out)
    return saved


def _plot_client_auroc(rr, out: Path) -> str:
    """Bar chart of AUROC per client."""
    clients = list(rr.client_results.keys())
    aurocs = [rr.client_results[c].local_metrics.get("auroc", 0) for c in clients]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.Set2(np.linspace(0, 1, len(clients)))
    ax.bar(clients, aurocs, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("AUROC")
    ax.set_title(f"Client AUROC — Round {rr.round_num}")
    ax.set_ylim(0, 1)
    ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.5, label="Random baseline")
    ax.legend()
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    path = str(out / "client_auroc.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_bias_gaps(rr, out: Path) -> str:
    """Grouped bar chart of sex and age bias gaps per client."""
    from evaluation.bias_evaluator import BiasEvaluator
    from core.config import get_config

    evaluator = BiasEvaluator(get_config().bias)
    clients = list(rr.client_results.keys())
    sex_gaps, age_gaps = [], []

    for cid in clients:
        cr = rr.client_results[cid]
        bias = evaluator.evaluate(cr.labels, cr.probabilities, cr.sex_groups, cr.age_groups)
        sex_gaps.append(bias.sex_gap)
        age_gaps.append(bias.age_gap)

    x = np.arange(len(clients))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, sex_gaps, width, label="Sex Bias Gap", color="#FF6B6B")
    ax.bar(x + width / 2, age_gaps, width, label="Age Bias Gap", color="#4ECDC4")
    ax.set_ylabel("AUROC Gap (absolute)")
    ax.set_title(f"Bias Gaps by Client — Round {rr.round_num}")
    ax.set_xticks(x)
    ax.set_xticklabels(clients, rotation=15, ha="right")
    ax.legend()
    plt.tight_layout()
    path = str(out / "bias_gaps.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_contribution_scores(rr, out: Path) -> str:
    """Pie chart of contribution scores."""
    clients = list(rr.contribution_scores.keys())
    scores = [rr.contribution_scores[c] for c in clients]

    fig, ax = plt.subplots(figsize=(7, 7))
    colors = plt.cm.Pastel1(np.linspace(0, 1, len(clients)))
    wedges, texts, autotexts = ax.pie(
        scores, labels=clients, autopct="%1.1f%%", colors=colors,
        startangle=90, pctdistance=0.85,
    )
    centre = plt.Circle((0, 0), 0.70, fc="white")
    ax.add_artist(centre)
    ax.set_title(f"Contribution Scores — Round {rr.round_num}")
    plt.tight_layout()
    path = str(out / "contribution_scores.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_reward_distribution(rr, out: Path) -> str:
    """Horizontal bar chart of rewards with breakdown."""
    clients = list(rr.reward_report.reward_breakdown.keys())
    final_rewards = [
        rr.reward_report.reward_breakdown[c].get("final_reward", 0) for c in clients
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.Set3(np.linspace(0, 1, len(clients)))
    bars = ax.barh(clients, final_rewards, color=colors, edgecolor="black", linewidth=0.5)

    # Add value labels
    for bar, val in zip(bars, final_rewards):
        ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height() / 2,
                f"${val:.0f}", va="center", fontweight="bold")

    ax.set_xlabel("Reward Amount")
    ax.set_title(f"Reward Distribution — Round {rr.round_num}")
    plt.tight_layout()
    path = str(out / "reward_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_reward_vs_fairness(rr, out: Path) -> str:
    """Scatter plot: reward vs bias score per client."""
    from evaluation.bias_evaluator import BiasEvaluator
    from core.config import get_config

    evaluator = BiasEvaluator(get_config().bias)
    clients = list(rr.client_results.keys())
    rewards, biases = [], []

    for cid in clients:
        cr = rr.client_results[cid]
        bias = evaluator.evaluate(cr.labels, cr.probabilities, cr.sex_groups, cr.age_groups)
        biases.append(bias.overall_bias)
        rewards.append(rr.reward_report.reward_breakdown[cid].get("final_reward", 0))

    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(biases, rewards, s=150, c=range(len(clients)),
                         cmap="viridis", edgecolors="black", linewidth=0.8, zorder=3)
    for i, cid in enumerate(clients):
        ax.annotate(cid, (biases[i], rewards[i]), textcoords="offset points",
                    xytext=(8, 8), fontsize=9)

    ax.set_xlabel("Bias Score (lower is fairer)")
    ax.set_ylabel("Reward Amount")
    ax.set_title(f"Reward vs Fairness — Round {rr.round_num}")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = str(out / "reward_vs_fairness.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _plot_round_progression(round_results: list, out: Path) -> str:
    """Line plot of global AUROC and bias across rounds."""
    rounds = [rr.round_num for rr in round_results]
    aurocs = [rr.global_metrics.get("auroc", 0) for rr in round_results]
    biases = [rr.bias_report.overall_bias for rr in round_results]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color1 = "#2196F3"
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Global AUROC", color=color1)
    ax1.plot(rounds, aurocs, "o-", color=color1, linewidth=2, markersize=8, label="AUROC")
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.set_ylim(0, 1)

    ax2 = ax1.twinx()
    color2 = "#FF5722"
    ax2.set_ylabel("Overall Bias", color=color2)
    ax2.plot(rounds, biases, "s--", color=color2, linewidth=2, markersize=8, label="Bias")
    ax2.tick_params(axis="y", labelcolor=color2)
    ax2.set_ylim(0, 1)

    fig.suptitle("Simulation Progression Across Rounds")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=2)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    path = str(out / "round_progression.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
