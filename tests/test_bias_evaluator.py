"""
Tests for evaluation.bias_evaluator — BiasEvaluator and BiasReport.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

from core.config import BiasConfig
from evaluation.bias_evaluator import BiasEvaluator, BiasReport


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def default_bias_config() -> BiasConfig:
    """Return a BiasConfig with default settings."""
    return BiasConfig()


@pytest.fixture
def evaluator(default_bias_config) -> BiasEvaluator:
    """Return a BiasEvaluator with default configuration."""
    return BiasEvaluator(config=default_bias_config)


def _make_balanced_data(n: int = 200, rng_seed: int = 42):
    """Generate synthetic data where both sex groups perform equally well.

    The predicted probabilities are a noisy but unbiased version of the labels,
    identical in quality across Male/Female and all age groups.
    """
    rng = np.random.RandomState(rng_seed)
    labels = rng.randint(0, 2, size=n)
    # Good predictions: high probability when label=1, low when label=0
    probabilities = labels * 0.8 + (1 - labels) * 0.2 + rng.normal(0, 0.05, size=n)
    probabilities = np.clip(probabilities, 0.0, 1.0)

    sex_groups = np.array(["Male", "Female"] * (n // 2))
    age_groups = np.array(["Young", "Middle", "Senior", "Elderly"] * (n // 4))

    return labels, probabilities, sex_groups, age_groups


def _make_disparate_data(n: int = 400, rng_seed: int = 42):
    """Generate synthetic data where Male predictions are much better than Female.

    Males get near-perfect probabilities; Females get near-random probabilities.
    This should produce a large sex gap and potentially a large age gap.
    """
    rng = np.random.RandomState(rng_seed)
    half = n // 2
    labels = rng.randint(0, 2, size=n)

    probabilities = np.zeros(n, dtype=float)
    # Males: near-perfect
    probabilities[:half] = labels[:half] * 0.95 + (1 - labels[:half]) * 0.05
    probabilities[:half] += rng.normal(0, 0.02, size=half)
    # Females: near-random
    probabilities[half:] = rng.uniform(0.3, 0.7, size=half)

    probabilities = np.clip(probabilities, 0.0, 1.0)

    sex_groups = np.array(["Male"] * half + ["Female"] * half)
    age_groups = np.array(["Young", "Middle", "Senior", "Elderly"] * (n // 4))

    return labels, probabilities, sex_groups, age_groups


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestBiasEvaluatorBalanced:
    """Tests with equal subgroup performance (bias should be low)."""

    def test_returns_bias_report(self, evaluator):
        labels, probs, sex, age = _make_balanced_data()
        report = evaluator.evaluate(labels, probs, sex, age)
        assert isinstance(report, BiasReport)

    def test_sex_gap_near_zero(self, evaluator):
        labels, probs, sex, age = _make_balanced_data()
        report = evaluator.evaluate(labels, probs, sex, age)
        # With balanced data the sex gap should be very small
        assert report.sex_gap < 0.10, f"Expected small sex gap, got {report.sex_gap}"

    def test_age_gap_near_zero(self, evaluator):
        labels, probs, sex, age = _make_balanced_data()
        report = evaluator.evaluate(labels, probs, sex, age)
        assert report.age_gap < 0.10, f"Expected small age gap, got {report.age_gap}"

    def test_overall_bias_near_zero(self, evaluator):
        labels, probs, sex, age = _make_balanced_data()
        report = evaluator.evaluate(labels, probs, sex, age)
        assert report.overall_bias < 0.10, (
            f"Expected low overall bias, got {report.overall_bias}"
        )

    def test_sex_aurocs_has_both_groups(self, evaluator):
        labels, probs, sex, age = _make_balanced_data()
        report = evaluator.evaluate(labels, probs, sex, age)
        assert "Male" in report.sex_aurocs
        assert "Female" in report.sex_aurocs

    def test_age_aurocs_has_all_groups(self, evaluator):
        labels, probs, sex, age = _make_balanced_data()
        report = evaluator.evaluate(labels, probs, sex, age)
        for group in ["Young", "Middle", "Senior", "Elderly"]:
            assert group in report.age_aurocs


class TestBiasEvaluatorDisparate:
    """Tests with disparate subgroup performance (bias should be high)."""

    def test_sex_gap_is_large(self, evaluator):
        labels, probs, sex, age = _make_disparate_data()
        report = evaluator.evaluate(labels, probs, sex, age)
        # Male near-perfect vs Female near-random => large gap
        assert report.sex_gap > 0.15, f"Expected large sex gap, got {report.sex_gap}"

    def test_overall_bias_higher_than_balanced(self, evaluator):
        _, probs_b, sex_b, age_b = _make_balanced_data()
        labels_b, _, _, _ = _make_balanced_data()
        report_balanced = evaluator.evaluate(labels_b, probs_b, sex_b, age_b)

        labels_d, probs_d, sex_d, age_d = _make_disparate_data()
        report_disparate = evaluator.evaluate(labels_d, probs_d, sex_d, age_d)

        assert report_disparate.overall_bias > report_balanced.overall_bias

    def test_male_auroc_higher_than_female(self, evaluator):
        labels, probs, sex, age = _make_disparate_data()
        report = evaluator.evaluate(labels, probs, sex, age)
        assert report.sex_aurocs["Male"] > report.sex_aurocs["Female"]


class TestBiasEvaluatorMissingSubgroups:
    """Tests when one or more subgroups are absent."""

    def test_single_sex_group_gap_is_zero(self, evaluator):
        """When only 'Male' is present, sex gap should be 0.0."""
        rng = np.random.RandomState(99)
        n = 100
        labels = rng.randint(0, 2, size=n)
        probs = labels * 0.8 + (1 - labels) * 0.2 + rng.normal(0, 0.05, n)
        probs = np.clip(probs, 0.0, 1.0)
        sex = np.array(["Male"] * n)
        age = np.array(["Young", "Middle", "Senior", "Elderly"] * 25)

        report = evaluator.evaluate(labels, probs, sex, age)
        assert report.sex_gap == 0.0

    def test_single_age_group_gap_is_zero(self, evaluator):
        """When only one age group is present, age gap should be 0.0."""
        rng = np.random.RandomState(99)
        n = 100
        labels = rng.randint(0, 2, size=n)
        probs = labels * 0.8 + (1 - labels) * 0.2 + rng.normal(0, 0.05, n)
        probs = np.clip(probs, 0.0, 1.0)
        sex = np.array(["Male", "Female"] * 50)
        age = np.array(["Young"] * n)

        report = evaluator.evaluate(labels, probs, sex, age)
        assert report.age_gap == 0.0


class TestBiasEvaluatorEdgeCases:
    """Edge-case tests."""

    def test_all_same_label(self, evaluator):
        """When all labels are identical, AUROCs are undefined (NaN).

        The evaluator should still return a BiasReport without crashing.
        Gaps should be 0.0 because NaN AUROCs are excluded from gap calculation.
        """
        n = 100
        labels = np.ones(n, dtype=int)
        probs = np.random.RandomState(0).uniform(0.4, 0.9, size=n)
        sex = np.array(["Male", "Female"] * 50)
        age = np.array(["Young", "Middle", "Senior", "Elderly"] * 25)

        report = evaluator.evaluate(labels, probs, sex, age)
        assert isinstance(report, BiasReport)
        # All AUROCs should be NaN => excluded => gaps default to 0.0
        assert report.sex_gap == 0.0
        assert report.age_gap == 0.0
        assert report.overall_bias == 0.0

    def test_overall_bias_is_average_of_gaps(self, evaluator):
        labels, probs, sex, age = _make_disparate_data()
        report = evaluator.evaluate(labels, probs, sex, age)
        expected = (report.sex_gap + report.age_gap) / 2.0
        assert abs(report.overall_bias - expected) < 1e-9

    def test_details_contains_expected_keys(self, evaluator):
        labels, probs, sex, age = _make_balanced_data()
        report = evaluator.evaluate(labels, probs, sex, age)
        assert "sex_subgroup_metrics" in report.details
        assert "age_subgroup_metrics" in report.details
        assert "fairness_metric" in report.details
        assert "bias_lambda" in report.details
