"""
Models package for the Trustworthy Medical FL system.

Exports
-------
MedicalDenseNet
    DenseNet-121 wrapper for binary medical image classification.
run_inference
    Batched inference runner that produces structured results.
InferenceResult
    Dataclass holding predictions, features, labels, and metadata.
"""

from models.densenet_wrapper import MedicalDenseNet
from models.inference import InferenceResult, run_inference

__all__ = [
    "MedicalDenseNet",
    "InferenceResult",
    "run_inference",
]
