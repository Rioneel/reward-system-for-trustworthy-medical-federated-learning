"""
Central Server — coordinates the federated evaluation workflow.

Responsibilities:
  - Receives client results (predictions, metrics, metadata)
  - Aggregates into a global ensemble evaluation
  - Runs bias/fairness evaluation
  - Computes contribution scores
  - Allocates rewards
  - Saves round-by-round results, plots, and reports
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from core.config import AppConfig, get_config, resolve_path
from evaluation.bias_evaluator import BiasEvaluator, BiasReport
from evaluation.contribution_evaluator import ContributionEvaluator
from evaluation.metrics import compute_metrics
from fl.clients.hospital_client import ClientResult
from rewards.reward_engine import RewardEngine, RewardReport


@dataclass
class RoundResult:
    """Aggregated results for a single federated round."""
    round_num: int
    client_results: Dict[str, ClientResult]
    global_metrics: Dict[str, float]
    bias_report: BiasReport
    contribution_scores: Dict[str, float]
    reward_report: RewardReport
    ensemble_probabilities: np.ndarray
    ensemble_labels: np.ndarray


class CentralServer:
    """
    Orchestrates the federated evaluation: collects client outputs,
    evaluates bias, scores contributions, and distributes rewards.
    """

    def __init__(self, config: Optional[AppConfig] = None):
        self.cfg = config or get_config()
        self.bias_evaluator = BiasEvaluator(self.cfg.bias)
        self.contribution_evaluator = ContributionEvaluator(
            self.cfg.contribution, self.cfg.bias,
        )
        self.reward_engine = RewardEngine(self.cfg.rewards)
        self.round_history: List[RoundResult] = []
        self.results_dir = resolve_path(self.cfg.logging.results_dir)
        logger.info("CentralServer initialised")

    # ──────────────────────────────────────────────
    # Aggregation
    # ──────────────────────────────────────────────
    def aggregate_predictions(
        self,
        client_results: Dict[str, ClientResult],
    ) -> tuple:
        """
        Build an ensemble by weighted-averaging client predictions.

        Returns:
            (ensemble_probs, ensemble_labels, ensemble_sex, ensemble_age)
            Each is an ndarray aligned by patient ordering across clients.
        """
        strategy = self.cfg.federation.aggregation_strategy
        all_probs, all_labels, all_sex, all_age = [], [], [], []
        weights = []

        for cid, cr in client_results.items():
            all_probs.append(cr.probabilities)
            all_labels.append(cr.labels)
            all_sex.append(cr.sex_groups)
            all_age.append(cr.age_groups)
            weights.append(cr.num_samples)

        # Concatenate everything (each client has different patients)
        ensemble_probs = np.concatenate(all_probs)
        ensemble_labels = np.concatenate(all_labels)
        ensemble_sex = np.concatenate(all_sex)
        ensemble_age = np.concatenate(all_age)

        return ensemble_probs, ensemble_labels, ensemble_sex, ensemble_age

    def _ensemble_utility_fn(
        self,
        client_results: Dict[str, ClientResult],
    ) -> Callable:
        """
        Return a callable that, given a subset of client_ids,
        computes utility = global_auroc - lambda * bias_gap.
        Used by Shapley evaluator.
        """
        bias_lambda = self.cfg.bias.bias_lambda

        def utility(subset_ids: List[str]) -> float:
            if not subset_ids:
                return 0.0
            subset = {cid: client_results[cid] for cid in subset_ids}
            probs, labels, sex, age = self.aggregate_predictions(subset)
            metrics = compute_metrics(labels, probs)
            auroc = metrics.get("auroc", 0.5)
            bias = self.bias_evaluator.evaluate(labels, probs, sex, age)
            return auroc - bias_lambda * bias.overall_bias

        return utility

    # ──────────────────────────────────────────────
    # Main round processing
    # ──────────────────────────────────────────────
    def process_round(
        self,
        round_num: int,
        client_results: Dict[str, ClientResult],
    ) -> RoundResult:
        """
        Process one federated round:
          1. Aggregate client predictions into global ensemble
          2. Compute global metrics
          3. Evaluate bias / fairness
          4. Score each client's contribution
          5. Allocate rewards
        """
        logger.info(
            "━━━ Round {} — processing {} client results ━━━",
            round_num, len(client_results),
        )

        # Step 1: aggregate
        ens_probs, ens_labels, ens_sex, ens_age = self.aggregate_predictions(
            client_results,
        )

        # Step 2: global metrics
        global_metrics = compute_metrics(ens_labels, ens_probs)
        logger.info("Global ensemble AUROC={:.4f}", global_metrics.get("auroc", 0))

        # Step 3: bias evaluation
        bias_report = self.bias_evaluator.evaluate(
            ens_labels, ens_probs, ens_sex, ens_age,
        )
        logger.info("Overall bias gap={:.4f}", bias_report.overall_bias)

        # Step 4: contribution scores
        # Build per-client summary for utility scoring
        per_client_summary: Dict[str, Dict[str, float]] = {}
        per_client_bias: Dict[str, float] = {}
        per_client_reliability: Dict[str, float] = {}

        for cid, cr in client_results.items():
            client_bias = self.bias_evaluator.evaluate(
                cr.labels, cr.probabilities, cr.sex_groups, cr.age_groups,
            )
            per_client_summary[cid] = {
                "auroc": cr.local_metrics.get("auroc", 0.5),
                "f1": cr.local_metrics.get("f1", 0.0),
                "calibration_error": cr.calibration_error,
                "num_samples": cr.num_samples,
                "prediction_std": cr.prediction_std,
                "bias_score": client_bias.overall_bias,
            }
            per_client_bias[cid] = client_bias.overall_bias

            # Reliability: penalise high noise & low sample count
            noise_ok = 1.0 if cr.prediction_std < self.cfg.rewards.noise_penalty_threshold else (
                1.0 - self.cfg.rewards.reliability_penalty_factor
            )
            sample_ok = min(cr.num_samples / max(self.cfg.rewards.min_samples_threshold, 1), 1.0)
            per_client_reliability[cid] = noise_ok * sample_ok

        ensemble_eval_fn = self._ensemble_utility_fn(client_results)
        contribution_scores = self.contribution_evaluator.compute_contributions(
            per_client_summary, ensemble_eval_fn,
        )
        logger.info("Contribution scores: {}", contribution_scores)

        # Step 5: rewards
        reward_report = self.reward_engine.compute_rewards(
            contribution_scores, per_client_bias, per_client_reliability,
        )
        logger.info("Rewards distributed: total={:.2f}", reward_report.total_distributed)

        # Package result
        result = RoundResult(
            round_num=round_num,
            client_results=client_results,
            global_metrics=global_metrics,
            bias_report=bias_report,
            contribution_scores=contribution_scores,
            reward_report=reward_report,
            ensemble_probabilities=ens_probs,
            ensemble_labels=ens_labels,
        )
        self.round_history.append(result)

        # Persist
        self._save_round_results(result)

        return result

    # ──────────────────────────────────────────────
    # Persistence
    # ──────────────────────────────────────────────
    def _save_round_results(self, result: RoundResult) -> None:
        """Save metrics, rewards, and summaries to disk."""
        metrics_dir = self.results_dir / "metrics"
        rewards_dir = self.results_dir / "rewards"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        rewards_dir.mkdir(parents=True, exist_ok=True)

        # Client metrics CSV
        rows = []
        for cid, cr in result.client_results.items():
            row = {
                "round": result.round_num,
                "client_id": cid,
                "num_samples": cr.num_samples,
                "prediction_std": cr.prediction_std,
                "calibration_error": cr.calibration_error,
                **cr.local_metrics,
            }
            rows.append(row)
        df = pd.DataFrame(rows)
        csv_path = metrics_dir / "client_metrics.csv"
        if csv_path.exists():
            df.to_csv(csv_path, mode="a", header=False, index=False)
        else:
            df.to_csv(csv_path, index=False)
        logger.debug("Saved client metrics to {}", csv_path)

        # Global metrics JSON
        import json
        global_path = metrics_dir / "global_metrics.json"
        history = []
        if global_path.exists():
            history = json.loads(global_path.read_text())
        history.append({
            "round": result.round_num,
            **result.global_metrics,
            "bias_overall": result.bias_report.overall_bias,
        })
        global_path.write_text(json.dumps(history, indent=2))

        # Reward distribution CSV
        reward_rows = []
        for cid, breakdown in result.reward_report.reward_breakdown.items():
            reward_rows.append({
                "round": result.round_num,
                "client_id": cid,
                "contribution_score": result.contribution_scores.get(cid, 0),
                **breakdown,
            })
        rdf = pd.DataFrame(reward_rows)
        reward_csv = rewards_dir / "reward_distribution.csv"
        if reward_csv.exists():
            rdf.to_csv(reward_csv, mode="a", header=False, index=False)
        else:
            rdf.to_csv(reward_csv, index=False)
        logger.debug("Saved reward distribution to {}", reward_csv)

    def get_latest_summary(self) -> Dict[str, Any]:
        """JSON-friendly summary of the most recent round."""
        if not self.round_history:
            return {"status": "no_rounds_completed"}

        latest = self.round_history[-1]
        return {
            "round": latest.round_num,
            "num_clients": len(latest.client_results),
            "global_metrics": latest.global_metrics,
            "bias": {
                "sex_gap": latest.bias_report.sex_gap,
                "age_gap": latest.bias_report.age_gap,
                "overall": latest.bias_report.overall_bias,
            },
            "contribution_scores": latest.contribution_scores,
            "rewards": {
                cid: bd.get("final", 0)
                for cid, bd in latest.reward_report.reward_breakdown.items()
            },
            "total_reward_distributed": latest.reward_report.total_distributed,
        }

    def get_all_round_summaries(self) -> List[Dict[str, Any]]:
        """Return summaries for every completed round."""
        summaries = []
        for rr in self.round_history:
            summaries.append({
                "round": rr.round_num,
                "global_auroc": rr.global_metrics.get("auroc", 0),
                "overall_bias": rr.bias_report.overall_bias,
                "total_reward": rr.reward_report.total_distributed,
                "num_clients": len(rr.client_results),
            })
        return summaries
