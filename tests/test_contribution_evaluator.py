"""
Tests for evaluation.contribution_evaluator — ContributionEvaluator.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from core.config import BiasConfig, ContributionConfig
from evaluation.contribution_evaluator import ContributionEvaluator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def utility_evaluator() -> ContributionEvaluator:
    """ContributionEvaluator configured with 'utility' method."""
    config = ContributionConfig(method="utility")
    bias_config = BiasConfig()
    return ContributionEvaluator(config=config, bias_config=bias_config)


@pytest.fixture
def shapley_evaluator() -> ContributionEvaluator:
    """ContributionEvaluator configured with 'shapley' method."""
    config = ContributionConfig(method="shapley", shapley_num_permutations=50)
    bias_config = BiasConfig()
    return ContributionEvaluator(config=config, bias_config=bias_config)


@pytest.fixture
def hybrid_evaluator() -> ContributionEvaluator:
    """ContributionEvaluator configured with 'hybrid' method."""
    config = ContributionConfig(method="hybrid", shapley_num_permutations=50)
    bias_config = BiasConfig()
    return ContributionEvaluator(config=config, bias_config=bias_config)


def _make_client_results(n_clients: int = 3) -> dict:
    """Generate synthetic client results for testing.

    Returns a dict of {client_id: metrics_dict}.
    """
    results = {}
    for i in range(n_clients):
        cid = f"client_{i}"
        results[cid] = {
            "auroc": 0.7 + i * 0.05,
            "f1": 0.6 + i * 0.05,
            "calibration_error": 0.1 - i * 0.02,
            "num_samples": 50 + i * 25,
            "prediction_std": 0.1 + i * 0.05,
            "bias_score": 0.2 - i * 0.05,
        }
    return results


def _simple_ensemble_eval(client_ids):
    """A simple deterministic ensemble eval function for Shapley testing.

    Each client adds a fixed amount of utility equal to its index + 1.
    """
    total = 0.0
    for cid in client_ids:
        # Extract index from 'client_X' naming
        idx = int(cid.split("_")[1])
        total += (idx + 1) * 0.1
    return total


# ---------------------------------------------------------------------------
# Tests — Utility scoring
# ---------------------------------------------------------------------------


class TestUtilityScoring:
    """Tests for compute_utility_scores with known inputs."""

    def test_returns_score_for_each_client(self, utility_evaluator):
        results = _make_client_results(3)
        scores = utility_evaluator.compute_utility_scores(results)
        assert set(scores.keys()) == set(results.keys())

    def test_scores_are_positive(self, utility_evaluator):
        results = _make_client_results(3)
        scores = utility_evaluator.compute_utility_scores(results)
        for cid, score in scores.items():
            assert score > 0.0, f"Score for {cid} should be positive, got {score}"

    def test_known_utility_computation(self):
        """Verify exact utility formula with known weights and inputs."""
        config = ContributionConfig(
            method="utility",
            utility_weights={
                "performance": 0.35,
                "fairness": 0.25,
                "consistency": 0.20,
                "data_quality": 0.20,
            },
        )
        evaluator = ContributionEvaluator(config=config, bias_config=BiasConfig())

        client_results = {
            "A": {
                "auroc": 0.9,
                "f1": 0.8,
                "calibration_error": 0.05,
                "num_samples": 100,
                "prediction_std": 0.1,
                "bias_score": 0.2,
            }
        }

        scores = evaluator.compute_utility_scores(client_results)

        # Manual calculation:
        # score = 0.35 * 0.9 + 0.25 * (1 - 0.2) + 0.20 * (1 - 0.1) + 0.20 * min(100/100, 1.0)
        # score = 0.315 + 0.2 + 0.18 + 0.2 = 0.895
        expected = 0.35 * 0.9 + 0.25 * 0.8 + 0.20 * 0.9 + 0.20 * 1.0
        assert abs(scores["A"] - expected) < 1e-9, (
            f"Expected {expected}, got {scores['A']}"
        )

    def test_higher_auroc_yields_higher_score(self, utility_evaluator):
        results = {
            "good": {
                "auroc": 0.95, "f1": 0.9, "calibration_error": 0.01,
                "num_samples": 100, "prediction_std": 0.05, "bias_score": 0.1,
            },
            "poor": {
                "auroc": 0.55, "f1": 0.4, "calibration_error": 0.2,
                "num_samples": 100, "prediction_std": 0.05, "bias_score": 0.1,
            },
        }
        scores = utility_evaluator.compute_utility_scores(results)
        assert scores["good"] > scores["poor"]

    def test_clamps_out_of_range_values(self, utility_evaluator):
        """Values outside [0,1] should be clamped, not crash."""
        results = {
            "edge": {
                "auroc": 1.5,  # above 1
                "f1": 0.5,
                "calibration_error": 0.1,
                "num_samples": 200,
                "prediction_std": -0.3,  # below 0
                "bias_score": 2.0,  # above 1
            }
        }
        scores = utility_evaluator.compute_utility_scores(results)
        assert "edge" in scores
        assert np.isfinite(scores["edge"])


# ---------------------------------------------------------------------------
# Tests — Shapley values
# ---------------------------------------------------------------------------


class TestShapleyValues:
    """Tests for compute_shapley_values with 3 clients."""

    def test_shapley_returns_values_for_all_clients(self, shapley_evaluator):
        results = _make_client_results(3)
        sv = shapley_evaluator.compute_shapley_values(results, _simple_ensemble_eval)
        assert set(sv.keys()) == set(results.keys())

    def test_shapley_values_sum_to_grand_coalition(self, shapley_evaluator):
        """Sum of Shapley values should equal v(grand_coalition) - v(empty)."""
        results = _make_client_results(3)
        sv = shapley_evaluator.compute_shapley_values(results, _simple_ensemble_eval)

        grand_value = _simple_ensemble_eval(sorted(results.keys()))
        empty_value = _simple_ensemble_eval([])

        total_shapley = sum(sv.values())
        assert abs(total_shapley - (grand_value - empty_value)) < 1e-6, (
            f"Shapley sum {total_shapley} != grand-empty "
            f"{grand_value - empty_value}"
        )

    def test_shapley_reflects_marginal_contribution(self, shapley_evaluator):
        """Client with higher marginal contribution should get higher Shapley."""
        results = _make_client_results(3)
        sv = shapley_evaluator.compute_shapley_values(results, _simple_ensemble_eval)
        # client_2 adds 0.3, client_1 adds 0.2, client_0 adds 0.1
        assert sv["client_2"] > sv["client_1"] > sv["client_0"]

    def test_shapley_empty_clients(self, shapley_evaluator):
        sv = shapley_evaluator.compute_shapley_values({}, _simple_ensemble_eval)
        assert sv == {}


# ---------------------------------------------------------------------------
# Tests — Hybrid method
# ---------------------------------------------------------------------------


class TestHybridMethod:
    """Tests for compute_contributions with hybrid method."""

    def test_hybrid_returns_normalised_scores(self, hybrid_evaluator):
        results = _make_client_results(3)
        contributions = hybrid_evaluator.compute_contributions(
            results, ensemble_eval_fn=_simple_ensemble_eval
        )
        total = sum(contributions.values())
        assert abs(total - 1.0) < 1e-6, f"Contributions should sum to 1.0, got {total}"

    def test_hybrid_requires_ensemble_fn(self, hybrid_evaluator):
        results = _make_client_results(3)
        with pytest.raises(ValueError, match="ensemble_eval_fn"):
            hybrid_evaluator.compute_contributions(results, ensemble_eval_fn=None)

    def test_hybrid_blends_utility_and_shapley(self, hybrid_evaluator):
        """Hybrid scores should differ from pure utility or pure Shapley."""
        results = _make_client_results(3)

        hybrid_scores = hybrid_evaluator.compute_contributions(
            results, ensemble_eval_fn=_simple_ensemble_eval
        )

        # Compare with pure utility
        utility_eval = ContributionEvaluator(
            config=ContributionConfig(method="utility"),
            bias_config=BiasConfig(),
        )
        utility_scores = utility_eval.compute_contributions(results)

        # At least one client should have a different score
        diffs = [
            abs(hybrid_scores[c] - utility_scores[c]) for c in hybrid_scores
        ]
        assert max(diffs) > 1e-6, "Hybrid should differ from pure utility"


# ---------------------------------------------------------------------------
# Tests — Normalisation
# ---------------------------------------------------------------------------


class TestNormalisation:
    """Tests that normalised scores sum to 1."""

    def test_utility_contributions_sum_to_one(self, utility_evaluator):
        results = _make_client_results(5)
        contributions = utility_evaluator.compute_contributions(results)
        total = sum(contributions.values())
        assert abs(total - 1.0) < 1e-6

    def test_shapley_contributions_sum_to_one(self, shapley_evaluator):
        results = _make_client_results(3)
        contributions = shapley_evaluator.compute_contributions(
            results, ensemble_eval_fn=_simple_ensemble_eval
        )
        total = sum(contributions.values())
        assert abs(total - 1.0) < 1e-6

    def test_all_scores_non_negative(self, utility_evaluator):
        results = _make_client_results(4)
        contributions = utility_evaluator.compute_contributions(results)
        for cid, score in contributions.items():
            assert score >= 0.0, f"Score for {cid} is negative: {score}"

    def test_single_client_gets_full_share(self, utility_evaluator):
        results = _make_client_results(1)
        contributions = utility_evaluator.compute_contributions(results)
        assert abs(contributions["client_0"] - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# Tests — Empty client list
# ---------------------------------------------------------------------------


class TestEmptyClientList:
    """Tests with no clients."""

    def test_utility_empty_returns_empty(self, utility_evaluator):
        contributions = utility_evaluator.compute_contributions({})
        assert contributions == {}

    def test_shapley_empty_returns_empty(self, shapley_evaluator):
        contributions = shapley_evaluator.compute_contributions(
            {}, ensemble_eval_fn=_simple_ensemble_eval
        )
        assert contributions == {}

    def test_hybrid_empty_returns_empty(self, hybrid_evaluator):
        contributions = hybrid_evaluator.compute_contributions(
            {}, ensemble_eval_fn=_simple_ensemble_eval
        )
        assert contributions == {}
