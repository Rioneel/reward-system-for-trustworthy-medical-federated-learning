"""
Evaluation package for the Trustworthy Medical FL system.

Exports
-------
- ``compute_metrics``, ``compute_calibration_error``, ``compute_subgroup_metrics``
  -- core metric functions.
- ``BiasEvaluator``, ``BiasReport`` -- fairness evaluation.
- ``ContributionEvaluator`` -- client contribution scoring.
"""

from evaluation.bias_evaluator import BiasEvaluator, BiasReport
from evaluation.contribution_evaluator import ContributionEvaluator
from evaluation.metrics import (
    compute_calibration_error,
    compute_metrics,
    compute_subgroup_metrics,
)

__all__ = [
    "compute_metrics",
    "compute_calibration_error",
    "compute_subgroup_metrics",
    "BiasEvaluator",
    "BiasReport",
    "ContributionEvaluator",
]
