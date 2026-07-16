"""
Image preprocessing transforms for the Trustworthy Medical FL system.

Provides ImageNet-normalised transform pipelines for training and evaluation.
"""

from typing import Dict, Optional

from torchvision import transforms

from core.config import AppConfig, get_config

# ── ImageNet channel-wise statistics ──
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(
    config: "Optional[AppConfig]" = None,
) -> Dict[str, transforms.Compose]:
    """Build training and evaluation transform pipelines.

    Both pipelines resize to ``config.data.image_size``, centre-crop, convert
    to a tensor, and normalise with ImageNet statistics.  The training
    pipeline additionally applies light augmentation (random horizontal flip
    and small random rotation) to improve generalisation.

    Parameters
    ----------
    config : AppConfig, optional
        Application configuration.  If ``None``, the global singleton is
        used.

    Returns
    -------
    Dict[str, torchvision.transforms.Compose]
        Dictionary with keys ``"train"`` and ``"eval"``, each mapping to the
        corresponding :class:`torchvision.transforms.Compose` pipeline.
    """
    if config is None:
        config = get_config()

    image_size: int = config.data.image_size

    train_transform = transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.CenterCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return {"train": train_transform, "eval": eval_transform}


def get_inverse_normalize() -> transforms.Normalize:
    """Return a transform that undoes ImageNet normalisation.

    Useful for visualising tensors that have already been normalised.

    Returns
    -------
    torchvision.transforms.Normalize
        Inverse normalisation transform.
    """
    inv_mean = [-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)]
    inv_std = [1.0 / s for s in IMAGENET_STD]
    return transforms.Normalize(mean=inv_mean, std=inv_std)
