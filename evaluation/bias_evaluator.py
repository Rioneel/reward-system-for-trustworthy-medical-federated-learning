"""
Bias evaluation module for the Trustworthy Medical FL system.

Measures fairness gaps across protected attributes (sex and age group)
and produces a structured ``BiasReport``.
"""

from dataclasses import dataclass, field
from typing import Any, Dict

import numpy as np
from loguru import logger

from core.config import BiasConfig
from evaluation.metrics import compute_subgroup_metrics


@dataclass
class BiasReport:
    """Structured report of bias evaluation results.

    Attributes:
        sex_aurocs: AUROC per sex group, e.g. ``{"Male": 0.85, "Female": 0.80}``.
        age_aurocs: AUROC per age group, e.g. ``{"Young": 0.82, ...}``.
        sex_gap: Absolute AUROC gap between Male and Female.
        age_gap: Range of AUROC across age groups (max - min).
        overall_bias: Aggregate bias score ``(sex_gap + age_gap) / 2``.
        details: Additional per-subgroup metrics and metadata.
    """

    sex_aurocs: Dict[str, float] = field(default_factory=dict)
    age_aurocs: Dict[str, float] = field(default_factory=dict)
    sex_gap: float = 0.0
    age_gap: float = 0.0
    overall_bias: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)


class BiasEvaluator:
    """Evaluates prediction fairness across sex and age subgroups.

    Uses AUROC as the primary fairness metric and computes gap-based
    disparity scores as configured in :class:`BiasConfig`.

    Args:
        config: A :class:`BiasConfig` instance controlling protected
            attributes, age binning, and fairness metric selection.
    """

    def __init__(self, config: BiasConfig) -> None:
        self.config = config
        logger.info(
            "BiasEvaluator initialised | protected_attributes={} | fairness_metric={}",
            config.protected_attributes,
            config.fairness_metric,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        labels: np.ndarray,
        probabilities: np.ndarray,
        sex_groups: np.ndarray,
        age_groups: np.ndarray,
    ) -> BiasReport:
        """Run a complete bias evaluation.

        Args:
            labels: Ground-truth binary labels, shape (N,).
            probabilities: Predicted probabilities, shape (N,).
            sex_groups: Sex label per sample (e.g. ``"Male"`` / ``"Female"``).
            age_groups: Age-group label per sample (e.g. ``"Young"``,
                ``"Middle"``, ``"Senior"``, ``"Elderly"``).

        Returns:
            A :class:`BiasReport` summarising per-group AUROCs and
            disparity scores.
        """
        labels = np.asarray(labels).ravel()
        probabilities = np.asarray(probabilities, dtype=float).ravel()
        sex_groups = np.asarray(sex_groups).ravel()
        age_groups = np.asarray(age_groups).ravel()

        logger.info("Starting bias evaluation on {} samples.", len(labels))

        # --- Sex subgroup metrics ---
        sex_metrics = compute_subgroup_metrics(
            labels, probabilities, sex_groups, group_name="sex"
        )
        sex_aurocs = self._extract_aurocs(sex_metrics)

        # --- Age subgroup metrics ---
        age_metrics = compute_subgroup_metrics(
            labels, probabilities, age_groups, group_name="age_group"
        )
        age_aurocs = self._extract_aurocs(age_metrics)

        # --- Gaps ---
        sex_gap = self._compute_sex_gap(sex_aurocs)
        age_gap = self._compute_age_gap(age_aurocs)
        overall_bias = (sex_gap + age_gap) / 2.0

        logger.info(
            "Bias evaluation complete | sex_gap={:.4f} | age_gap={:.4f} | overall_bias={:.4f}",
            sex_gap,
            age_gap,
            overall_bias,
        )

        return BiasReport(
            sex_aurocs=sex_aurocs,
            age_aurocs=age_aurocs,
            sex_gap=sex_gap,
            age_gap=age_gap,
            overall_bias=overall_bias,
            details={
                "sex_subgroup_metrics": sex_metrics,
                "age_subgroup_metrics": age_metrics,
                "fairness_metric": self.config.fairness_metric,
                "bias_lambda": self.config.bias_lambda,
            },
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_aurocs(subgroup_metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        """Extract valid (non-NaN) AUROCs from subgroup metric dicts.

        Args:
            subgroup_metrics: Output of :func:`compute_subgroup_metrics`.

        Returns:
            ``{group_value: auroc}`` for groups with a valid AUROC.
        """
        aurocs: Dict[str, float] = {}
        for group_key, metrics in subgroup_metrics.items():
            auroc = metrics.get("auroc", float("nan"))
            if not np.isnan(auroc):
                aurocs[group_key] = auroc
            else:
                logger.warning(
                    "Subgroup '{}' has invalid AUROC; excluding from gap calculation.",
                    group_key,
                )
        return aurocs

    @staticmethod
    def _compute_sex_gap(sex_aurocs: Dict[str, float]) -> float:
        """Compute the absolute AUROC gap between Male and Female.

        If either subgroup is missing, the gap is reported as 0.0 with a
        warning (graceful degradation).
        """
        male_auroc = sex_aurocs.get("Male")
        female_auroc = sex_aurocs.get("Female")

        if male_auroc is None or female_auroc is None:
            present = list(sex_aurocs.keys())
            logger.warning(
                "Cannot compute sex gap: need both 'Male' and 'Female', "
                "but only found {}. Returning 0.0.",
                present,
            )
            return 0.0

        return abs(male_auroc - female_auroc)

    @staticmethod
    def _compute_age_gap(age_aurocs: Dict[str, float]) -> float:
        """Compute the AUROC range across age groups (max - min).

        Returns 0.0 if fewer than two valid age groups are present.
        """
        valid_aurocs = list(age_aurocs.values())
        if len(valid_aurocs) < 2:
            logger.warning(
                "Fewer than 2 valid age-group AUROCs ({}); age gap set to 0.0.",
                len(valid_aurocs),
            )
            return 0.0

        return float(max(valid_aurocs) - min(valid_aurocs))
