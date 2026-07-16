"""
DenseNet-121 wrapper for medical image classification.

Provides a pretrained DenseNet-121 backbone (ImageNet or medical checkpoint)
with a binary sigmoid classifier head, suitable for federated learning
inference in the Trustworthy Medical FL pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.models import DenseNet121_Weights

from core.config import AppConfig, get_config, resolve_path


class MedicalDenseNet(nn.Module):
    """Wrapper around torchvision DenseNet-121 for binary medical image classification.

    Architecture
    ------------
    * **Backbone**: DenseNet-121 feature extractor (1024-dim output).
    * **Classifier**: Single linear layer  1024 -> 1  followed by sigmoid at
      inference time to produce a probability score.

    The model is initialised with ImageNet pretrained weights by default.  If a
    ``medical_checkpoint`` path is specified in the config, those weights are
    loaded instead, overriding the ImageNet initialisation.

    Parameters
    ----------
    config : AppConfig, optional
        Application configuration.  When *None*, the global singleton returned
        by ``get_config()`` is used.
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        super().__init__()

        self.config = config or get_config()
        model_cfg = self.config.model

        # ── Device selection ──
        if model_cfg.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(model_cfg.device)
        logger.info("MedicalDenseNet target device: {}", self.device)

        # ── Build backbone ──
        if model_cfg.pretrained:
            logger.info(
                "Loading DenseNet-121 with pretrained weights ({})",
                model_cfg.weights,
            )
            weights = DenseNet121_Weights[model_cfg.weights]
            backbone = models.densenet121(weights=weights)
        else:
            logger.info("Loading DenseNet-121 without pretrained weights")
            backbone = models.densenet121(weights=None)

        # Separate features from the original classifier so we can extract
        # intermediate representations.
        self.features: nn.Module = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # ── Replace classifier ──
        feature_dim: int = model_cfg.feature_dim  # 1024 for DenseNet-121
        self.classifier = nn.Linear(feature_dim, 1)
        logger.debug(
            "Classifier head: Linear({} -> 1) initialised randomly", feature_dim
        )

        # ── Optionally load a medical checkpoint ──
        if model_cfg.medical_checkpoint is not None:
            ckpt_path = resolve_path(model_cfg.medical_checkpoint)
            self._load_medical_checkpoint(ckpt_path)

        # Move entire model to target device
        self.to(self.device)
        self.eval()
        logger.info("MedicalDenseNet ready (device={}, eval mode)", self.device)

    # ──────────────────────────────────────────────────────────────────
    # Public inference methods
    # ──────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def predict(self, images: Tensor) -> Tensor:
        """Return probability scores for a batch of images.

        Parameters
        ----------
        images : Tensor
            Batch of images with shape ``(B, C, H, W)``.

        Returns
        -------
        Tensor
            Probability scores with shape ``(B,)`` after sigmoid activation.
        """
        self.eval()
        images = images.to(self.device)
        logits = self._forward_logits(images)
        probabilities = torch.sigmoid(logits).squeeze(-1)
        return probabilities

    @torch.no_grad()
    def extract_features(self, images: Tensor) -> Tensor:
        """Return 1024-dimensional feature vectors before the classifier head.

        Parameters
        ----------
        images : Tensor
            Batch of images with shape ``(B, C, H, W)``.

        Returns
        -------
        Tensor
            Feature vectors with shape ``(B, 1024)``.
        """
        self.eval()
        images = images.to(self.device)
        feats = self._backbone_features(images)
        return feats

    @torch.no_grad()
    def predict_batch(self, dataloader: DataLoader) -> Dict[str, Any]:
        """Run inference over an entire DataLoader.

        The DataLoader is expected to yield batches that are **dicts** with at
        least the following keys:

        * ``image`` : Tensor of shape ``(B, C, H, W)``
        * ``label`` : Tensor of shape ``(B,)``
        * ``patient_id`` : list[str] of length ``B``
        * ``metadata`` : list[dict] of length ``B`` (each dict may contain
          ``sex``, ``age_group``, ``hospital_id``, etc.)

        Parameters
        ----------
        dataloader : DataLoader
            A PyTorch DataLoader that yields sample dicts.

        Returns
        -------
        dict
            Dictionary with keys:
            - ``probabilities`` : np.ndarray of shape ``(N,)``
            - ``features`` : np.ndarray of shape ``(N, 1024)``
            - ``patient_ids`` : list[str]
            - ``labels`` : np.ndarray of shape ``(N,)``
            - ``metadata`` : list[dict]
        """
        self.eval()

        all_probs: List[Tensor] = []
        all_feats: List[Tensor] = []
        all_labels: List[Tensor] = []
        all_patient_ids: List[str] = []
        all_metadata: List[Dict[str, Any]] = []

        num_batches = 0
        for batch in dataloader:
            images: Tensor = batch["image"].to(self.device)

            feats = self._backbone_features(images)
            logits = self.classifier(feats)
            probs = torch.sigmoid(logits).squeeze(-1)

            all_probs.append(probs.cpu())
            all_feats.append(feats.cpu())
            all_labels.append(batch["label"])
            all_patient_ids.extend(batch["patient_id"])
            all_metadata.extend(batch["metadata"])
            num_batches += 1

        logger.info(
            "predict_batch complete: {} batches, {} samples",
            num_batches,
            len(all_patient_ids),
        )

        return {
            "probabilities": torch.cat(all_probs).numpy() if all_probs else np.array([], dtype=np.float32),
            "features": torch.cat(all_feats).numpy() if all_feats else np.empty((0, self.config.model.feature_dim), dtype=np.float32),
            "patient_ids": all_patient_ids,
            "labels": torch.cat(all_labels).numpy() if all_labels else np.array([], dtype=np.float32),
            "metadata": all_metadata,
        }

    # ──────────────────────────────────────────────────────────────────
    # Forward (used when treating the wrapper as a regular nn.Module)
    # ──────────────────────────────────────────────────────────────────

    def forward(self, images: Tensor) -> Tensor:  # type: ignore[override]
        """Full forward pass returning raw logits (no sigmoid).

        This is provided so the model can be used with standard PyTorch
        training loops if needed.  For inference, prefer :meth:`predict`.
        """
        logits = self._forward_logits(images)
        return logits

    # ──────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────

    def _backbone_features(self, images: Tensor) -> Tensor:
        """Extract pooled feature vectors from the DenseNet backbone.

        Parameters
        ----------
        images : Tensor
            Input images already on ``self.device``.

        Returns
        -------
        Tensor
            Feature vectors of shape ``(B, feature_dim)``.
        """
        feat_maps = self.features(images)
        feat_maps = torch.relu(feat_maps)
        pooled = self.pool(feat_maps)
        flat = torch.flatten(pooled, start_dim=1)
        return flat

    def _forward_logits(self, images: Tensor) -> Tensor:
        """Backbone + classifier head, returning raw logits."""
        feats = self._backbone_features(images)
        logits = self.classifier(feats)
        return logits

    def _load_medical_checkpoint(self, ckpt_path: Path) -> None:
        """Load model weights from a medical-domain checkpoint.

        The checkpoint can be either a raw ``state_dict`` or a dict with a
        ``"state_dict"`` / ``"model_state_dict"`` key.

        Parameters
        ----------
        ckpt_path : Path
            Absolute path to the ``.pth`` / ``.pt`` checkpoint file.
        """
        if not ckpt_path.exists():
            logger.warning(
                "Medical checkpoint not found at {}; using ImageNet weights",
                ckpt_path,
            )
            return

        logger.info("Loading medical checkpoint from {}", ckpt_path)
        checkpoint = torch.load(
            str(ckpt_path), map_location=self.device, weights_only=False
        )

        # Unwrap common checkpoint formats
        if isinstance(checkpoint, dict):
            if "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            elif "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        # Load with non-strict matching so classifier shape mismatches are
        # tolerated (the new head will remain randomly initialised).
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if missing:
            logger.debug("Keys missing from checkpoint (expected): {}", missing)
        if unexpected:
            logger.debug("Unexpected keys in checkpoint (ignored): {}", unexpected)
        logger.info("Medical checkpoint loaded successfully")
