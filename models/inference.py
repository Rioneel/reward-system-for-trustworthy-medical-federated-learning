"""
Batched inference runner for medical image models.

Provides a high-level ``run_inference`` function that accepts any PyTorch
Dataset compatible with the Trustworthy Medical FL pipeline and returns a
structured :class:`InferenceResult` dataclass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from loguru import logger
from torch.utils.data import DataLoader, Dataset

from core.config import get_config


# ── Result dataclass ─────────────────────────────────────────────────

@dataclass
class InferenceResult:
    """Container for structured inference output.

    Attributes
    ----------
    patient_ids : list[str]
        Patient / sample identifiers in the same order as the dataset.
    probabilities : np.ndarray
        Predicted probability scores, shape ``(N,)``.
    labels : np.ndarray
        Ground-truth labels, shape ``(N,)``.
    features : np.ndarray | None
        Optional 1024-dim feature vectors, shape ``(N, feature_dim)``.
        ``None`` when feature extraction is not requested.
    metadata : list[dict]
        Per-sample metadata dicts (typically contains ``sex``,
        ``age_group``, ``hospital_id``).
    """

    patient_ids: List[str] = field(default_factory=list)
    probabilities: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    labels: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float32))
    features: Optional[np.ndarray] = None
    metadata: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def num_samples(self) -> int:
        """Return the number of samples in this result."""
        return len(self.patient_ids)

    @property
    def is_empty(self) -> bool:
        """Return *True* when the result contains zero samples."""
        return self.num_samples == 0


# ── Collate helper ───────────────────────────────────────────────────

def _medical_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Custom collate function for medical-image sample dicts.

    Each sample dict is expected to have at minimum:

    * ``image`` : Tensor (C, H, W)
    * ``label`` : int | float | Tensor scalar
    * ``patient_id`` : str
    * ``metadata`` : dict

    Returns a batch dict with stacked tensors and aggregated lists.
    """
    images = torch.stack([s["image"] for s in batch])
    labels = torch.tensor(
        [float(s["label"]) for s in batch], dtype=torch.float32
    )
    patient_ids = [s["patient_id"] for s in batch]
    metadata = [s.get("metadata", {}) for s in batch]

    return {
        "image": images,
        "label": labels,
        "patient_id": patient_ids,
        "metadata": metadata,
    }


# ── Public API ───────────────────────────────────────────────────────

def run_inference(
    dataset: Dataset,
    model: torch.nn.Module,
    batch_size: int = 32,
    *,
    extract_features: bool = True,
    num_workers: int = 0,
) -> InferenceResult:
    """Run batched inference over a PyTorch Dataset.

    Parameters
    ----------
    dataset : Dataset
        A PyTorch ``Dataset`` whose ``__getitem__`` returns a dict with
        keys ``image``, ``label``, ``patient_id``, and ``metadata``.
    model : torch.nn.Module
        A model instance that exposes:
        - ``predict(images) -> Tensor`` returning probabilities,
        - ``extract_features(images) -> Tensor`` returning feature vectors,
        - a ``device`` attribute indicating target device.
        :class:`~models.densenet_wrapper.MedicalDenseNet` satisfies this
        contract.
    batch_size : int, optional
        Batch size for the DataLoader.  Defaults to 32.
    extract_features : bool, optional
        Whether to also extract feature vectors.  Defaults to *True*.
    num_workers : int, optional
        Number of DataLoader worker processes.  Defaults to 0 (main
        process only), which is safest on Windows.

    Returns
    -------
    InferenceResult
        Structured result containing predictions, labels, features, and
        metadata for every sample in the dataset.

    Notes
    -----
    * An **empty dataset** (``len(dataset) == 0``) returns an empty
      ``InferenceResult`` without error.
    * The model is automatically set to eval mode.
    * All inference runs under ``torch.no_grad()``.
    """

    # ── Handle empty dataset ──
    num_samples = len(dataset)  # type: ignore[arg-type]
    if num_samples == 0:
        logger.warning("run_inference called with an empty dataset; returning empty result")
        cfg = get_config()
        feature_dim = cfg.model.feature_dim
        return InferenceResult(
            patient_ids=[],
            probabilities=np.array([], dtype=np.float32),
            labels=np.array([], dtype=np.float32),
            features=np.empty((0, feature_dim), dtype=np.float32) if extract_features else None,
            metadata=[],
        )

    logger.info(
        "Starting inference: {} samples, batch_size={}, extract_features={}",
        num_samples,
        batch_size,
        extract_features,
    )

    # ── Resolve device ──
    device: torch.device
    if hasattr(model, "device"):
        device = model.device
    else:
        device = next(model.parameters()).device
        logger.debug("Model has no .device attribute; inferred device={}", device)

    # ── DataLoader ──
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=_medical_collate,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    # ── Run inference ──
    model.eval()

    all_probs: List[torch.Tensor] = []
    all_feats: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    all_patient_ids: List[str] = []
    all_metadata: List[Dict[str, Any]] = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            images: torch.Tensor = batch["image"].to(device)

            # Probabilities
            probs = model.predict(images)
            all_probs.append(probs.cpu())

            # Features (optional)
            if extract_features:
                feats = model.extract_features(images)
                all_feats.append(feats.cpu())

            # Labels & metadata (already on CPU from collate)
            all_labels.append(batch["label"])
            all_patient_ids.extend(batch["patient_id"])
            all_metadata.extend(batch["metadata"])

            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(loader):
                processed = min((batch_idx + 1) * batch_size, num_samples)
                logger.debug(
                    "Inference progress: {}/{} samples ({:.0f}%)",
                    processed,
                    num_samples,
                    100.0 * processed / num_samples,
                )

    # ── Assemble result ──
    probabilities = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()
    features: Optional[np.ndarray] = None
    if extract_features and all_feats:
        features = torch.cat(all_feats).numpy()

    result = InferenceResult(
        patient_ids=all_patient_ids,
        probabilities=probabilities,
        labels=labels,
        features=features,
        metadata=all_metadata,
    )

    logger.info(
        "Inference complete: {} samples processed, probabilities shape={}, "
        "features shape={}",
        result.num_samples,
        result.probabilities.shape,
        result.features.shape if result.features is not None else "None",
    )

    return result
