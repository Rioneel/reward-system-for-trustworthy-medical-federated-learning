"""
Hospital Client — represents a single hospital in the federated system.

Each client:
  - Holds its own local data partition (never shared)
  - Runs inference with the pretrained DenseNet-121 model
  - Computes local metrics and bias statistics
  - Sends only summary results (predictions, metrics, metadata) to the server
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from loguru import logger
from torch.utils.data import DataLoader

from core.config import get_config
from evaluation.metrics import compute_calibration_error, compute_metrics


@dataclass
class ClientResult:
    """Summary produced by a hospital client after local inference."""
    client_id: str
    round_num: int
    num_samples: int
    probabilities: np.ndarray          # shape (N,)
    labels: np.ndarray                 # shape (N,)
    patient_ids: List[str]
    sex_groups: np.ndarray             # string array
    age_groups: np.ndarray             # string array
    local_metrics: Dict[str, float]    # auroc, f1, accuracy, etc.
    calibration_error: float
    prediction_std: float              # std of predicted probabilities
    features: Optional[np.ndarray] = None  # optional (N, 1024) feature matrix
    extra: Dict[str, Any] = field(default_factory=dict)


class HospitalClient:
    """
    Simulated hospital client that runs local inference and computes
    evaluation summaries without sharing raw data.
    """

    def __init__(self, client_id: str, dataset, model):
        """
        Args:
            client_id: Unique hospital identifier (e.g., 'NIH_Hospital')
            dataset: PyTorch Dataset containing this hospital's data partition
            model: MedicalDenseNet model instance (shared pretrained backbone)
        """
        self.client_id = client_id
        self.dataset = dataset
        self.model = model
        self.cfg = get_config()
        self.history: List[ClientResult] = []
        logger.info(
            "HospitalClient '{}' initialised with {} samples",
            client_id, len(dataset),
        )

    @property
    def num_samples(self) -> int:
        return len(self.dataset)

    def run_local_inference(self, round_num: int) -> ClientResult:
        """
        Execute one round of local inference:
          1. Pass all local images through the pretrained model
          2. Collect predictions, labels, and metadata
          3. Compute local metrics
          4. Package into ClientResult (no raw data leaves the client)
        """
        logger.info(
            "[Round {}] Client '{}' — running local inference on {} samples",
            round_num, self.client_id, self.num_samples,
        )

        batch_size = self.cfg.clients.batch_size

        # Collect inference outputs
        all_probs: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []
        all_patient_ids: List[str] = []
        all_sex: List[str] = []
        all_age: List[str] = []
        all_features: List[np.ndarray] = []
        send_features = self.cfg.clients.send_features

        loader = DataLoader(
            self.dataset, batch_size=batch_size, shuffle=False, num_workers=0,
        )

        for batch in loader:
            images, labels, metadata = batch
            # Model inference (no grad, handled inside model)
            probs = self.model.predict(images)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels.numpy())

            if send_features:
                feats = self.model.extract_features(images)
                all_features.append(feats.cpu().numpy())

            # Metadata is a dict of lists from DataLoader collation
            all_patient_ids.extend(metadata["patient_id"])
            all_sex.extend(metadata["sex"])
            all_age.extend(metadata["age_group"])

        probabilities = np.concatenate(all_probs)
        labels_arr = np.concatenate(all_labels)
        sex_arr = np.array(all_sex)
        age_arr = np.array(all_age)
        features = np.concatenate(all_features) if all_features else None

        # ── Compute local metrics ──
        local_metrics = compute_metrics(labels_arr, probabilities)
        cal_error = compute_calibration_error(labels_arr, probabilities)
        pred_std = float(np.std(probabilities))

        result = ClientResult(
            client_id=self.client_id,
            round_num=round_num,
            num_samples=len(probabilities),
            probabilities=probabilities,
            labels=labels_arr,
            patient_ids=all_patient_ids,
            sex_groups=sex_arr,
            age_groups=age_arr,
            local_metrics=local_metrics,
            calibration_error=cal_error,
            prediction_std=pred_std,
            features=features,
        )

        self.history.append(result)
        logger.info(
            "[Round {}] Client '{}' — AUROC={:.4f}, F1={:.4f}, samples={}",
            round_num, self.client_id,
            local_metrics.get("auroc", 0.0),
            local_metrics.get("f1", 0.0),
            result.num_samples,
        )
        return result

    def get_summary(self) -> Dict[str, Any]:
        """Return a JSON-serialisable summary of this client's history."""
        if not self.history:
            return {"client_id": self.client_id, "rounds_completed": 0}

        latest = self.history[-1]
        return {
            "client_id": self.client_id,
            "rounds_completed": len(self.history),
            "num_samples": latest.num_samples,
            "latest_metrics": latest.local_metrics,
            "calibration_error": latest.calibration_error,
            "prediction_std": latest.prediction_std,
        }
