#!/usr/bin/env python
"""
Seed the results directory with sample data for dashboard preview.

Creates sample metrics and reward CSVs without running the full simulation.
Useful for testing the dashboard and API independently.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from loguru import logger

from core.config import get_config, resolve_path


def seed_results():
    cfg = get_config()
    results_dir = resolve_path(cfg.logging.results_dir)
    rng = np.random.default_rng(seed=99)

    hospitals = cfg.clients.hospital_ids
    num_rounds = cfg.federation.num_rounds

    # ── Client metrics ──
    metrics_dir = results_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in range(1, num_rounds + 1):
        for h in hospitals:
            rows.append({
                "round": r,
                "client_id": h,
                "num_samples": rng.integers(80, 200),
                "auroc": rng.uniform(0.45, 0.75),
                "accuracy": rng.uniform(0.50, 0.80),
                "f1": rng.uniform(0.30, 0.65),
                "precision": rng.uniform(0.35, 0.70),
                "recall": rng.uniform(0.30, 0.65),
                "specificity": rng.uniform(0.50, 0.85),
                "calibration_error": rng.uniform(0.05, 0.25),
                "prediction_std": rng.uniform(0.10, 0.30),
            })
    pd.DataFrame(rows).to_csv(metrics_dir / "client_metrics.csv", index=False)

    # ── Global metrics ──
    global_data = []
    for r in range(1, num_rounds + 1):
        global_data.append({
            "round": r,
            "auroc": float(rng.uniform(0.50, 0.70)),
            "accuracy": float(rng.uniform(0.55, 0.75)),
            "f1": float(rng.uniform(0.35, 0.60)),
            "bias_overall": float(rng.uniform(0.05, 0.20)),
        })
    (metrics_dir / "global_metrics.json").write_text(json.dumps(global_data, indent=2))

    # ── Rewards ──
    rewards_dir = results_dir / "rewards"
    rewards_dir.mkdir(parents=True, exist_ok=True)

    reward_rows = []
    for r in range(1, num_rounds + 1):
        contribs = rng.uniform(0.1, 0.5, size=len(hospitals))
        contribs /= contribs.sum()
        for i, h in enumerate(hospitals):
            base = contribs[i] * cfg.rewards.total_reward_pool * cfg.rewards.base_reward_weight
            bonus = rng.uniform(200, 600)
            final = base + bonus
            reward_rows.append({
                "round": r,
                "client_id": h,
                "contribution_score": float(contribs[i]),
                "base": round(base, 2),
                "fairness_bonus": round(bonus, 2),
                "reliability_penalty": round(rng.uniform(0, 100), 2),
                "final": round(final, 2),
            })
    pd.DataFrame(reward_rows).to_csv(rewards_dir / "reward_distribution.csv", index=False)

    logger.info("Seeded results in {}", results_dir)
    print(f"Sample results seeded in: {results_dir}")


if __name__ == "__main__":
    seed_results()
