"""
Tests for rewards.reward_engine — RewardEngine and RewardReport.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from core.config import RewardsConfig
from rewards.reward_engine import RewardEngine, RewardReport


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def default_config() -> RewardsConfig:
    return RewardsConfig(
        total_reward_pool=10000.0,
        base_reward_weight=0.7,
        fairness_bonus_weight=0.2,
        reliability_weight=0.1,
    )


@pytest.fixture
def engine(default_config) -> RewardEngine:
    return RewardEngine(config=default_config)


def _uniform_inputs(n: int = 4):
    """Return uniform contribution, zero-bias, full-reliability inputs for *n* clients."""
    client_ids = [f"hospital_{i}" for i in range(n)]
    share = 1.0 / n
    contributions = {cid: share for cid in client_ids}
    bias_scores = {cid: 0.0 for cid in client_ids}
    reliability = {cid: 1.0 for cid in client_ids}
    return contributions, bias_scores, reliability


# ---------------------------------------------------------------------------
# Tests — Uniform contributions
# ---------------------------------------------------------------------------


class TestUniformContributions:
    """Tests with all clients contributing equally."""

    def test_returns_reward_report(self, engine):
        contrib, bias, rel = _uniform_inputs(4)
        report = engine.compute_rewards(contrib, bias, rel)
        assert isinstance(report, RewardReport)

    def test_all_rewards_equal(self, engine):
        contrib, bias, rel = _uniform_inputs(4)
        report = engine.compute_rewards(contrib, bias, rel)
        rewards = list(report.client_rewards.values())
        # All rewards should be identical
        assert max(rewards) - min(rewards) < 1e-6

    def test_total_distributed_equals_sum(self, engine):
        contrib, bias, rel = _uniform_inputs(4)
        report = engine.compute_rewards(contrib, bias, rel)
        expected_total = sum(report.client_rewards.values())
        assert abs(report.total_distributed - expected_total) < 0.01

    def test_total_distributed_within_pool(self, engine):
        contrib, bias, rel = _uniform_inputs(4)
        report = engine.compute_rewards(contrib, bias, rel)
        assert report.total_distributed <= engine.config.total_reward_pool + 1e-6


# ---------------------------------------------------------------------------
# Tests — Lower bias yields higher reward
# ---------------------------------------------------------------------------


class TestBiasEffect:
    """Tests that lower bias results in higher reward."""

    def test_lower_bias_higher_reward(self, engine):
        contributions = {"fair_client": 0.5, "biased_client": 0.5}
        bias_scores = {"fair_client": 0.0, "biased_client": 0.8}
        reliability = {"fair_client": 1.0, "biased_client": 1.0}

        report = engine.compute_rewards(contributions, bias_scores, reliability)
        assert report.client_rewards["fair_client"] > report.client_rewards["biased_client"]

    def test_zero_bias_gets_full_fairness_bonus(self, engine):
        contributions = {"A": 1.0}
        bias_scores = {"A": 0.0}
        reliability = {"A": 1.0}

        report = engine.compute_rewards(contributions, bias_scores, reliability)
        breakdown = report.reward_breakdown["A"]
        # fairness_bonus = (1 - 0) * pool * fairness_weight / 1 = 10000 * 0.2 = 2000
        expected_bonus = 10000.0 * 0.2 / 1
        assert abs(breakdown["fairness_bonus"] - expected_bonus) < 0.01

    def test_max_bias_gets_zero_fairness_bonus(self, engine):
        contributions = {"A": 1.0}
        bias_scores = {"A": 1.0}
        reliability = {"A": 1.0}

        report = engine.compute_rewards(contributions, bias_scores, reliability)
        breakdown = report.reward_breakdown["A"]
        assert abs(breakdown["fairness_bonus"]) < 0.01


# ---------------------------------------------------------------------------
# Tests — Reliability penalty
# ---------------------------------------------------------------------------


class TestReliabilityPenalty:
    """Tests that low reliability reduces rewards."""

    def test_low_reliability_reduces_reward(self, engine):
        contributions = {"reliable": 0.5, "unreliable": 0.5}
        bias_scores = {"reliable": 0.0, "unreliable": 0.0}
        reliability = {"reliable": 1.0, "unreliable": 0.5}

        report = engine.compute_rewards(contributions, bias_scores, reliability)
        assert report.client_rewards["reliable"] > report.client_rewards["unreliable"]

    def test_zero_reliability_gets_zero_reward(self, engine):
        contributions = {"A": 1.0}
        bias_scores = {"A": 0.0}
        reliability = {"A": 0.0}

        report = engine.compute_rewards(contributions, bias_scores, reliability)
        assert report.client_rewards["A"] == 0.0

    def test_reliability_penalty_logged_in_breakdown(self, engine):
        contributions = {"A": 1.0}
        bias_scores = {"A": 0.0}
        reliability = {"A": 0.5}

        report = engine.compute_rewards(contributions, bias_scores, reliability)
        breakdown = report.reward_breakdown["A"]
        assert breakdown["reliability_penalty"] > 0.0

    def test_full_reliability_no_penalty(self, engine):
        contributions = {"A": 1.0}
        bias_scores = {"A": 0.0}
        reliability = {"A": 1.0}

        report = engine.compute_rewards(contributions, bias_scores, reliability)
        breakdown = report.reward_breakdown["A"]
        assert breakdown["reliability_penalty"] == 0.0


# ---------------------------------------------------------------------------
# Tests — No negative rewards
# ---------------------------------------------------------------------------


class TestNoNegativeRewards:
    """Tests that rewards are never negative."""

    def test_worst_case_still_non_negative(self, engine):
        """Even with max bias and zero reliability, reward should be >= 0."""
        contributions = {"A": 1.0}
        bias_scores = {"A": 1.0}
        reliability = {"A": 0.0}

        report = engine.compute_rewards(contributions, bias_scores, reliability)
        assert report.client_rewards["A"] >= 0.0

    def test_all_clients_non_negative(self, engine):
        n = 10
        rng = np.random.RandomState(42)
        client_ids = [f"c_{i}" for i in range(n)]
        # Random inputs
        raw = rng.uniform(0.0, 1.0, size=n)
        contributions = {cid: v / raw.sum() for cid, v in zip(client_ids, raw)}
        bias_scores = {cid: rng.uniform(0, 1) for cid in client_ids}
        reliability = {cid: rng.uniform(0, 1) for cid in client_ids}

        report = engine.compute_rewards(contributions, bias_scores, reliability)
        for cid, reward in report.client_rewards.items():
            assert reward >= 0.0, f"Negative reward for {cid}: {reward}"


# ---------------------------------------------------------------------------
# Tests — Total distributed <= pool
# ---------------------------------------------------------------------------


class TestTotalWithinPool:
    """Tests that total distributed rewards never exceed the pool."""

    def test_total_within_pool_uniform(self, engine):
        contrib, bias, rel = _uniform_inputs(4)
        report = engine.compute_rewards(contrib, bias, rel)
        assert report.total_distributed <= engine.config.total_reward_pool + 1e-6

    def test_total_within_pool_random(self, engine):
        rng = np.random.RandomState(123)
        n = 8
        client_ids = [f"h_{i}" for i in range(n)]
        raw = rng.uniform(0.1, 1.0, size=n)
        contributions = {cid: v / raw.sum() for cid, v in zip(client_ids, raw)}
        bias_scores = {cid: rng.uniform(0, 0.5) for cid in client_ids}
        reliability = {cid: rng.uniform(0.5, 1.0) for cid in client_ids}

        report = engine.compute_rewards(contributions, bias_scores, reliability)
        assert report.total_distributed <= engine.config.total_reward_pool + 1e-6

    def test_empty_clients_total_is_zero(self, engine):
        report = engine.compute_rewards({}, {}, {})
        assert report.total_distributed == 0.0
        assert report.client_rewards == {}


# ---------------------------------------------------------------------------
# Tests — Summary generation
# ---------------------------------------------------------------------------


class TestSummary:
    """Tests for generate_summary."""

    def test_summary_before_compute(self, engine):
        summary = engine.generate_summary()
        assert summary["total_distributed"] == 0.0
        assert summary["num_clients"] == 0

    def test_summary_after_compute(self, engine):
        contrib, bias, rel = _uniform_inputs(4)
        engine.compute_rewards(contrib, bias, rel)
        summary = engine.generate_summary()
        assert summary["num_clients"] == 4
        assert summary["total_distributed"] > 0.0
        assert "gini_coefficient" in summary
        assert "per_client" in summary
