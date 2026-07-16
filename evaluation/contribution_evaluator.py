"""
Contribution evaluation module for the Trustworthy Medical FL system.

Quantifies each federated client's contribution using utility scoring,
Shapley values, or a hybrid of both.
"""

import itertools
import random
from typing import Callable, Dict, List, Optional

import numpy as np
from loguru import logger

from core.config import BiasConfig, ContributionConfig


class ContributionEvaluator:
    """Measures client contributions in a federated learning round.

    Supports three methods controlled by :pyattr:`ContributionConfig.method`:

    * **utility** -- weighted linear combination of performance, fairness,
      consistency, and data-quality indicators.
    * **shapley** -- approximate Shapley values via permutation sampling.
    * **hybrid** -- equal-weight blend of normalised utility and Shapley scores.

    Args:
        config: Contribution evaluation settings (method, weights, etc.).
        bias_config: Bias settings (used only for context/logging; the bias
            score itself is expected to be pre-computed in *client_results*).
    """

    # Maximum number of clients for exhaustive Shapley permutations
    _EXHAUSTIVE_SHAPLEY_LIMIT: int = 5

    def __init__(
        self,
        config: ContributionConfig,
        bias_config: BiasConfig,
    ) -> None:
        self.config = config
        self.bias_config = bias_config

        self._w_perf = config.utility_weights.get("performance", 0.35)
        self._w_fair = config.utility_weights.get("fairness", 0.25)
        self._w_consist = config.utility_weights.get("consistency", 0.20)
        self._w_quality = config.utility_weights.get("data_quality", 0.20)

        logger.info(
            "ContributionEvaluator initialised | method={} | "
            "weights=(perf={}, fair={}, consist={}, quality={})",
            config.method,
            self._w_perf,
            self._w_fair,
            self._w_consist,
            self._w_quality,
        )

    # ------------------------------------------------------------------
    # Utility scoring
    # ------------------------------------------------------------------

    def compute_utility_scores(
        self,
        client_results: Dict[str, Dict[str, float]],
    ) -> Dict[str, float]:
        """Compute a weighted utility score for each client.

        Each entry in *client_results* is expected to contain:

        * ``auroc`` -- area under the ROC curve.
        * ``f1`` -- F1 score (currently unused in the formula but logged).
        * ``calibration_error`` -- expected calibration error.
        * ``num_samples`` -- number of training samples contributed.
        * ``prediction_std`` -- standard deviation of predictions (consistency proxy).
        * ``bias_score`` -- aggregate bias score (0 = fair, 1 = very biased).

        The utility formula is::

            score = w_perf  * auroc
                  + w_fair  * (1 - bias_score)
                  + w_consist * (1 - prediction_std)
                  + w_quality * min(num_samples / 100, 1.0)

        Args:
            client_results: ``{client_id: metrics_dict}``.

        Returns:
            ``{client_id: utility_score}`` (raw, not normalised).
        """
        scores: Dict[str, float] = {}

        for client_id, metrics in client_results.items():
            auroc = metrics.get("auroc", 0.0)
            bias_score = metrics.get("bias_score", 0.0)
            prediction_std = metrics.get("prediction_std", 0.0)
            num_samples = metrics.get("num_samples", 0)

            # Clamp inputs to valid ranges
            auroc = float(np.clip(auroc, 0.0, 1.0))
            bias_score = float(np.clip(bias_score, 0.0, 1.0))
            prediction_std = float(np.clip(prediction_std, 0.0, 1.0))
            num_samples = max(int(num_samples), 0)

            score = (
                self._w_perf * auroc
                + self._w_fair * (1.0 - bias_score)
                + self._w_consist * (1.0 - prediction_std)
                + self._w_quality * min(num_samples / 100.0, 1.0)
            )

            scores[client_id] = float(score)
            logger.debug(
                "  Client '{}': utility={:.4f} (auroc={:.3f}, bias={:.3f}, "
                "std={:.3f}, n={})",
                client_id,
                score,
                auroc,
                bias_score,
                prediction_std,
                num_samples,
            )

        return scores

    # ------------------------------------------------------------------
    # Shapley values
    # ------------------------------------------------------------------

    def compute_shapley_values(
        self,
        client_results: Dict[str, Dict[str, float]],
        ensemble_eval_fn: Callable[[List[str]], float],
    ) -> Dict[str, float]:
        """Approximate Shapley values via permutation sampling.

        For *N <= 5* clients the exact Shapley value is computed using all
        *N!* permutations.  For larger coalitions a random sample of
        permutations is drawn (controlled by
        :pyattr:`ContributionConfig.shapley_num_permutations`).

        The marginal contribution of client *i* in a permutation is the
        difference in ensemble utility when *i* is added to the set of
        clients preceding it.

        Args:
            client_results: ``{client_id: metrics_dict}`` (used only for
                the set of client IDs).
            ensemble_eval_fn: ``f(subset_of_client_ids) -> utility``.  Called
                with a list of client IDs; must return a scalar utility
                score.  ``f([])`` should return a baseline (e.g. 0).

        Returns:
            ``{client_id: shapley_value}`` (raw, not normalised).
        """
        client_ids = sorted(client_results.keys())
        n_clients = len(client_ids)

        if n_clients == 0:
            logger.warning("No clients provided for Shapley computation.")
            return {}

        # Determine permutations
        if n_clients <= self._EXHAUSTIVE_SHAPLEY_LIMIT:
            permutations: List[tuple] = list(itertools.permutations(client_ids))
            logger.info(
                "Exact Shapley: enumerating all {} permutations for {} clients.",
                len(permutations),
                n_clients,
            )
        else:
            num_perms = self.config.shapley_num_permutations
            permutations = []
            for _ in range(num_perms):
                perm = list(client_ids)
                random.shuffle(perm)
                permutations.append(tuple(perm))
            logger.info(
                "Approximate Shapley: sampling {} permutations for {} clients.",
                num_perms,
                n_clients,
            )

        # Accumulate marginal contributions
        marginal_sums: Dict[str, float] = {cid: 0.0 for cid in client_ids}
        num_permutations = len(permutations)

        # Cache evaluation results to avoid redundant calls
        eval_cache: Dict[tuple, float] = {}

        for perm in permutations:
            prev_subset: List[str] = []
            prev_utility: float = self._cached_eval(
                tuple(), ensemble_eval_fn, eval_cache
            )

            for client_id in perm:
                current_subset = prev_subset + [client_id]
                current_key = tuple(sorted(current_subset))
                current_utility = self._cached_eval(
                    current_key, ensemble_eval_fn, eval_cache
                )

                marginal = current_utility - prev_utility
                marginal_sums[client_id] += marginal

                prev_subset = current_subset
                prev_utility = current_utility

        # Average marginal contributions
        shapley_values: Dict[str, float] = {
            cid: marginal_sums[cid] / num_permutations for cid in client_ids
        }

        logger.info(
            "Shapley values: {}",
            {cid: f"{sv:.4f}" for cid, sv in shapley_values.items()},
        )
        return shapley_values

    # ------------------------------------------------------------------
    # Combined contribution
    # ------------------------------------------------------------------

    def compute_contributions(
        self,
        client_results: Dict[str, Dict[str, float]],
        ensemble_eval_fn: Optional[Callable[[List[str]], float]] = None,
    ) -> Dict[str, float]:
        """Compute final, normalised contribution scores.

        The scoring method is determined by :pyattr:`ContributionConfig.method`:

        * ``"utility"`` -- uses only :meth:`compute_utility_scores`.
        * ``"shapley"`` -- uses only :meth:`compute_shapley_values`
          (requires *ensemble_eval_fn*).
        * ``"hybrid"`` -- blends normalised utility and normalised Shapley
          scores with equal weight (0.5 each).

        All returned scores are normalised so that they sum to 1.0.

        Args:
            client_results: ``{client_id: metrics_dict}``.
            ensemble_eval_fn: Required when method is ``"shapley"`` or
                ``"hybrid"``.

        Returns:
            ``{client_id: normalised_score}`` summing to 1.0.

        Raises:
            ValueError: If Shapley is requested but *ensemble_eval_fn* is
                ``None``.
        """
        method = self.config.method.lower()

        if not client_results:
            logger.warning("No client results provided; returning empty contributions.")
            return {}

        logger.info(
            "Computing contributions with method='{}' for {} clients.",
            method,
            len(client_results),
        )

        if method == "utility":
            raw_scores = self.compute_utility_scores(client_results)
            return self._normalise(raw_scores)

        if method == "shapley":
            if ensemble_eval_fn is None:
                raise ValueError(
                    "ensemble_eval_fn is required for Shapley-based contribution."
                )
            raw_scores = self.compute_shapley_values(client_results, ensemble_eval_fn)
            return self._normalise(raw_scores)

        if method == "hybrid":
            if ensemble_eval_fn is None:
                raise ValueError(
                    "ensemble_eval_fn is required for hybrid contribution."
                )

            utility_raw = self.compute_utility_scores(client_results)
            shapley_raw = self.compute_shapley_values(client_results, ensemble_eval_fn)

            utility_norm = self._normalise(utility_raw)
            shapley_norm = self._normalise(shapley_raw)

            hybrid: Dict[str, float] = {}
            for cid in utility_norm:
                hybrid[cid] = 0.5 * utility_norm[cid] + 0.5 * shapley_norm.get(cid, 0.0)

            return self._normalise(hybrid)

        # Fallback: treat unknown methods as utility
        logger.warning(
            "Unknown contribution method '{}'; falling back to 'utility'.",
            method,
        )
        raw_scores = self.compute_utility_scores(client_results)
        return self._normalise(raw_scores)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalise(scores: Dict[str, float]) -> Dict[str, float]:
        """Normalise scores so that they sum to 1.0.

        Negative Shapley values are clipped to a small positive epsilon
        before normalisation to avoid degenerate outputs.
        """
        if not scores:
            return {}

        # Clip negatives to a small positive value
        epsilon = 1e-8
        clipped = {cid: max(s, epsilon) for cid, s in scores.items()}
        total = sum(clipped.values())

        if total <= 0:
            # Uniform fallback -- should not happen after clipping
            n = len(clipped)
            return {cid: 1.0 / n for cid in clipped}

        return {cid: val / total for cid, val in clipped.items()}

    @staticmethod
    def _cached_eval(
        subset_key: tuple,
        eval_fn: Callable[[List[str]], float],
        cache: Dict[tuple, float],
    ) -> float:
        """Evaluate the ensemble function with caching."""
        if subset_key in cache:
            return cache[subset_key]
        result = eval_fn(list(subset_key))
        cache[subset_key] = result
        return result
