"""
Reward distribution engine for the Trustworthy Medical FL system.

Allocates a configurable reward pool to federated clients based on their
contribution scores, fairness behaviour, and reliability track record.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
from loguru import logger

from core.config import RewardsConfig


@dataclass
class RewardReport:
    """Structured output of the reward distribution process.

    Attributes:
        client_rewards: Final reward per client ``{client_id: amount}``.
        total_distributed: Sum of all distributed rewards.
        reward_breakdown: Per-client breakdown with keys
            ``base``, ``fairness_bonus``, ``reliability_penalty``, ``final``.
    """

    client_rewards: Dict[str, float] = field(default_factory=dict)
    total_distributed: float = 0.0
    reward_breakdown: Dict[str, Dict[str, float]] = field(default_factory=dict)


class RewardEngine:
    """Distributes rewards among federated clients.

    The reward for each client is determined by three components:

    1. **Base reward** -- proportional to its normalised contribution score.
    2. **Fairness bonus** -- inversely proportional to the client's bias score
       (lower bias yields a higher bonus).
    3. **Reliability factor** -- scales the total reward down when the
       client's reliability is below 1.

    The formulas are:

    .. code-block:: text

        base_reward_i       = (contribution_i / sum_contributions) * pool * base_weight
        fairness_bonus_i    = (1 - bias_i) * pool * fairness_weight / N
        reliability_factor_i = clip(reliability_i, 0, 1)
        final_reward_i      = (base_reward_i + fairness_bonus_i) * reliability_factor_i

    Negative rewards are clamped to zero.

    Args:
        config: A :class:`RewardsConfig` instance with pool size and weight
            parameters.
    """

    def __init__(self, config: RewardsConfig) -> None:
        self.config = config
        self._last_report: Optional[RewardReport] = None

        logger.info(
            "RewardEngine initialised | pool={:.2f} | base_w={:.2f} | "
            "fairness_w={:.2f} | reliability_w={:.2f}",
            config.total_reward_pool,
            config.base_reward_weight,
            config.fairness_bonus_weight,
            config.reliability_weight,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_rewards(
        self,
        contribution_scores: Dict[str, float],
        bias_scores: Dict[str, float],
        reliability_scores: Dict[str, float],
    ) -> RewardReport:
        """Compute and distribute rewards to each client.

        Args:
            contribution_scores: Normalised contribution scores
                ``{client_id: float}`` that **sum to 1.0**.
            bias_scores: Bias score per client (0 = perfectly fair,
                1 = maximally biased).
            reliability_scores: Reliability score per client (0 = unreliable,
                1 = perfectly reliable).

        Returns:
            A :class:`RewardReport` with per-client rewards and breakdowns.
        """
        pool = self.config.total_reward_pool
        base_weight = self.config.base_reward_weight
        fairness_weight = self.config.fairness_bonus_weight
        reliability_weight = self.config.reliability_weight

        client_ids = sorted(contribution_scores.keys())
        n_clients = len(client_ids)

        if n_clients == 0:
            logger.warning("No clients to distribute rewards to.")
            report = RewardReport()
            self._last_report = report
            return report

        # Ensure contribution scores sum to a positive number
        sum_contributions = sum(contribution_scores.values())
        if sum_contributions <= 0:
            logger.warning(
                "Contribution scores sum to {:.6f}; using uniform distribution.",
                sum_contributions,
            )
            sum_contributions = float(n_clients)
            contribution_scores = {cid: 1.0 for cid in client_ids}

        client_rewards: Dict[str, float] = {}
        reward_breakdown: Dict[str, Dict[str, float]] = {}

        for cid in client_ids:
            contrib = contribution_scores.get(cid, 0.0)
            bias = float(np.clip(bias_scores.get(cid, 0.0), 0.0, 1.0))
            reliability = float(np.clip(reliability_scores.get(cid, 1.0), 0.0, 1.0))

            # --- Base reward (proportional to contribution) ---
            base_reward = (contrib / sum_contributions) * pool * base_weight

            # --- Fairness bonus (higher for fairer clients) ---
            fairness_bonus = (1.0 - bias) * pool * fairness_weight / n_clients

            # --- Reliability factor ---
            reliability_factor = reliability

            # --- Penalty term (for logging / breakdown clarity) ---
            # The penalty represents the reward forfeited due to imperfect
            # reliability.  It is not subtracted separately -- instead the
            # reliability factor scales down the sum.
            reliability_penalty = 0.0
            if reliability < 1.0:
                reliability_penalty = (
                    (1.0 - reliability_factor) * pool * reliability_weight / n_clients
                )

            # --- Final reward ---
            final_reward = (base_reward + fairness_bonus) * reliability_factor
            final_reward = max(final_reward, 0.0)  # no negative rewards

            client_rewards[cid] = final_reward
            reward_breakdown[cid] = {
                "base": round(base_reward, 4),
                "fairness_bonus": round(fairness_bonus, 4),
                "reliability_penalty": round(reliability_penalty, 4),
                "final": round(final_reward, 4),
            }

            logger.debug(
                "  Client '{}': base={:.2f}, bonus={:.2f}, "
                "rel_factor={:.2f}, penalty={:.2f}, final={:.2f}",
                cid,
                base_reward,
                fairness_bonus,
                reliability_factor,
                reliability_penalty,
                final_reward,
            )

        total_distributed = sum(client_rewards.values())
        logger.info(
            "Rewards distributed: {:.2f} / {:.2f} pool across {} clients.",
            total_distributed,
            pool,
            n_clients,
        )

        report = RewardReport(
            client_rewards=client_rewards,
            total_distributed=round(total_distributed, 4),
            reward_breakdown=reward_breakdown,
        )
        self._last_report = report
        return report

    def generate_summary(self) -> Dict[str, Any]:
        """Generate a human-readable summary of the last reward distribution.

        Returns:
            Dictionary with keys:

            * ``total_pool`` -- configured total reward pool.
            * ``total_distributed`` -- actual amount distributed.
            * ``num_clients`` -- number of rewarded clients.
            * ``mean_reward`` -- average reward per client.
            * ``min_reward`` -- smallest individual reward.
            * ``max_reward`` -- largest individual reward.
            * ``std_reward`` -- standard deviation of rewards.
            * ``gini_coefficient`` -- Gini coefficient of the reward
              distribution (0 = perfectly equal, 1 = perfectly unequal).
            * ``per_client`` -- the full reward breakdown dict.
        """
        if self._last_report is None:
            logger.warning("No reward computation has been run yet.")
            return {
                "total_pool": self.config.total_reward_pool,
                "total_distributed": 0.0,
                "num_clients": 0,
                "mean_reward": 0.0,
                "min_reward": 0.0,
                "max_reward": 0.0,
                "std_reward": 0.0,
                "gini_coefficient": 0.0,
                "per_client": {},
            }

        report = self._last_report
        rewards = list(report.client_rewards.values())
        n = len(rewards)

        if n == 0:
            return {
                "total_pool": self.config.total_reward_pool,
                "total_distributed": 0.0,
                "num_clients": 0,
                "mean_reward": 0.0,
                "min_reward": 0.0,
                "max_reward": 0.0,
                "std_reward": 0.0,
                "gini_coefficient": 0.0,
                "per_client": {},
            }

        rewards_arr = np.array(rewards, dtype=float)

        return {
            "total_pool": self.config.total_reward_pool,
            "total_distributed": report.total_distributed,
            "num_clients": n,
            "mean_reward": float(np.mean(rewards_arr)),
            "min_reward": float(np.min(rewards_arr)),
            "max_reward": float(np.max(rewards_arr)),
            "std_reward": float(np.std(rewards_arr)),
            "gini_coefficient": self._gini(rewards_arr),
            "per_client": report.reward_breakdown,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _gini(values: np.ndarray) -> float:
        """Compute the Gini coefficient of an array of values.

        Uses the mean absolute difference formula:
        ``G = sum_i sum_j |x_i - x_j| / (2 * n * sum(x))``

        Returns 0.0 for degenerate inputs.
        """
        values = np.asarray(values, dtype=float)
        n = len(values)
        if n < 2 or np.sum(values) == 0:
            return 0.0

        sorted_vals = np.sort(values)
        index = np.arange(1, n + 1)
        # Efficient formula: G = (2 * sum(i * x_i)) / (n * sum(x)) - (n + 1) / n
        gini = (2.0 * np.sum(index * sorted_vals)) / (n * np.sum(sorted_vals)) - (n + 1) / n
        return float(np.clip(gini, 0.0, 1.0))
