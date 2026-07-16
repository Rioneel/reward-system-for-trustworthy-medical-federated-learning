"""
data.loaders -- Data loading utilities for Trustworthy Medical FL.

Public API
----------
MedicalImageDataset : PyTorch Dataset for medical images with metadata.
load_metadata       : Load and partition a metadata CSV by hospital.
get_transforms      : Build train / eval image-transform pipelines.
get_inverse_normalize : Inverse ImageNet normalisation (for visualisation).
"""

from data.loaders.image_dataset import MedicalImageDataset
from data.loaders.metadata_loader import load_metadata
from data.loaders.preprocessing import get_inverse_normalize, get_transforms

__all__ = [
    "MedicalImageDataset",
    "load_metadata",
    "get_transforms",
    "get_inverse_normalize",
]
