"""
Core evaluation metrics for the Trustworthy Medical FL system.

Provides functions to compute classification metrics, calibration error,
and subgroup-stratified metrics for fairness analysis.
"""

from typing import Dict

import numpy as np
from loguru import logger
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute standard binary classification metrics.

    Args:
        labels: Ground-truth binary labels (0 or 1), shape (N,).
        probabilities: Predicted probabilities for the positive class, shape (N,).
        threshold: Decision threshold for converting probabilities to predictions.

    Returns:
        Dictionary with keys: auroc, accuracy, f1, precision, recall, specificity.
        If a metric cannot be computed (e.g. too few samples or single class),
        it is set to ``float('nan')``.
    """
    labels = np.asarray(labels, dtype=int).ravel()
    probabilities = np.asarray(probabilities, dtype=float).ravel()

    nan = float("nan")
    default_metrics: Dict[str, float] = {
        "auroc": nan,
        "accuracy": nan,
        "f1": nan,
        "precision": nan,
        "recall": nan,
        "specificity": nan,
    }

    # --- Edge-case guards ---
    if len(labels) < 2:
        logger.warning("Too few samples ({}) to compute metrics.", len(labels))
        return default_metrics

    if len(labels) != len(probabilities):
        logger.error(
            "Label/probability length mismatch: {} vs {}.",
            len(labels),
            len(probabilities),
        )
        return default_metrics

    unique_labels = np.unique(labels)
    all_same_label = len(unique_labels) < 2

    # Binary predictions
    predictions = (probabilities >= threshold).astype(int)

    # --- AUROC ---
    auroc = nan
    if not all_same_label:
        try:
            auroc = roc_auc_score(labels, probabilities)
        except ValueError as exc:
            logger.warning("AUROC computation failed: {}", exc)
    else:
        logger.warning(
            "All labels are identical ({}); AUROC is undefined.",
            unique_labels[0],
        )

    # --- Accuracy ---
    try:
        accuracy = accuracy_score(labels, predictions)
    except Exception as exc:
        logger.warning("Accuracy computation failed: {}", exc)
        accuracy = nan

    # --- F1, Precision, Recall (use zero_division=0 to suppress sklearn warnings) ---
    try:
        f1 = f1_score(labels, predictions, zero_division=0)
    except Exception as exc:
        logger.warning("F1 computation failed: {}", exc)
        f1 = nan

    try:
        precision = precision_score(labels, predictions, zero_division=0)
    except Exception as exc:
        logger.warning("Precision computation failed: {}", exc)
        precision = nan

    try:
        rec = recall_score(labels, predictions, zero_division=0)
    except Exception as exc:
        logger.warning("Recall computation failed: {}", exc)
        rec = nan

    # --- Specificity = TN / (TN + FP) ---
    try:
        tn = int(np.sum((predictions == 0) & (labels == 0)))
        fp = int(np.sum((predictions == 1) & (labels == 0)))
        specificity = tn / (tn + fp) if (tn + fp) > 0 else nan
    except Exception as exc:
        logger.warning("Specificity computation failed: {}", exc)
        specificity = nan

    return {
        "auroc": auroc,
        "accuracy": accuracy,
        "f1": f1,
        "precision": precision,
        "recall": rec,
        "specificity": specificity,
    }


def compute_calibration_error(
    labels: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute the Expected Calibration Error (ECE).

    Partitions the predicted probability range [0, 1] into *n_bins* equal-width
    bins.  For each bin, the absolute difference between the mean predicted
    probability and the observed positive rate is weighted by the fraction of
    samples in the bin.

    Args:
        labels: Ground-truth binary labels (0 or 1), shape (N,).
        probabilities: Predicted probabilities, shape (N,).
        n_bins: Number of equal-width bins.

    Returns:
        ECE as a float in [0, 1].  Returns ``float('nan')`` when the inputs
        are invalid (e.g. empty arrays).
    """
    labels = np.asarray(labels, dtype=int).ravel()
    probabilities = np.asarray(probabilities, dtype=float).ravel()

    if len(labels) == 0 or len(labels) != len(probabilities):
        logger.warning("Invalid inputs for calibration error computation.")
        return float("nan")

    n_bins = max(n_bins, 1)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total_samples = len(labels)

    for i in range(n_bins):
        lower, upper = bin_edges[i], bin_edges[i + 1]
        # Include right edge for the last bin to capture probability == 1.0
        if i == n_bins - 1:
            mask = (probabilities >= lower) & (probabilities <= upper)
        else:
            mask = (probabilities >= lower) & (probabilities < upper)

        bin_count = int(np.sum(mask))
        if bin_count == 0:
            continue

        bin_accuracy = np.mean(labels[mask])
        bin_confidence = np.mean(probabilities[mask])
        ece += (bin_count / total_samples) * abs(bin_accuracy - bin_confidence)

    return float(ece)


def compute_subgroup_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
    group_name: str = "group",
) -> Dict[str, Dict[str, float]]:
    """Compute classification metrics stratified by subgroup.

    Args:
        labels: Ground-truth binary labels, shape (N,).
        probabilities: Predicted probabilities, shape (N,).
        groups: Group identifiers per sample, shape (N,).  Can be strings or
            integers (e.g. ``["Male", "Female", ...]`` or age-group codes).
        group_name: Human-readable name for the grouping variable (used in
            log messages).

    Returns:
        ``{group_value: metrics_dict}`` where *metrics_dict* is the output of
        :func:`compute_metrics`.
    """
    labels = np.asarray(labels).ravel()
    probabilities = np.asarray(probabilities, dtype=float).ravel()
    groups = np.asarray(groups).ravel()

    if not (len(labels) == len(probabilities) == len(groups)):
        logger.error(
            "Length mismatch in compute_subgroup_metrics: "
            "labels={}, probabilities={}, groups={}.",
            len(labels),
            len(probabilities),
            len(groups),
        )
        return {}

    unique_groups = np.unique(groups)
    logger.info(
        "Computing subgroup metrics for '{}' with {} unique groups: {}",
        group_name,
        len(unique_groups),
        list(unique_groups),
    )

    results: Dict[str, Dict[str, float]] = {}
    for group_val in unique_groups:
        mask = groups == group_val
        n_group = int(np.sum(mask))
        group_key = str(group_val)

        if n_group < 2:
            logger.warning(
                "Subgroup '{}'='{}' has only {} sample(s); metrics may be unreliable.",
                group_name,
                group_key,
                n_group,
            )

        metrics = compute_metrics(labels[mask], probabilities[mask])
        metrics["num_samples"] = n_group
        results[group_key] = metrics

        logger.debug(
            "  {} '{}': n={}, auroc={:.4f}",
            group_name,
            group_key,
            n_group,
            metrics["auroc"],
        )

    return results
