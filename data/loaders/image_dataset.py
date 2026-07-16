"""
PyTorch Dataset for loading medical images with metadata.

Supports real image files as well as a *demo mode* that synthesises random
grayscale images when the on-disk file is absent, allowing the full training
pipeline to be exercised without a real dataset.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from loguru import logger
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from core.config import AppConfig, get_config, resolve_path
from data.loaders.preprocessing import IMAGENET_MEAN, IMAGENET_STD, get_transforms


class MedicalImageDataset(Dataset):
    """PyTorch Dataset that pairs medical images with labels and metadata.

    Parameters
    ----------
    metadata : pd.DataFrame
        Dataframe with at least the columns ``image_path``, ``label``,
        ``patient_id``, ``sex``, ``age_group``, and ``hospital_id``.
    config : AppConfig, optional
        Application configuration.  Falls back to the global singleton.
    split : str
        One of ``"train"`` or ``"eval"``; selects the appropriate transform
        pipeline from :func:`data.loaders.preprocessing.get_transforms`.
    transform : torchvision.transforms.Compose, optional
        An explicit transform that overrides the default pipeline.

    Notes
    -----
    *Demo mode* (``config.data.demo_mode is True``) synthesises a random
    grayscale image whenever the referenced file does not exist.  In
    production mode a missing file is replaced by a black image and a
    warning is logged.
    """

    def __init__(
        self,
        metadata: pd.DataFrame,
        config: Optional[AppConfig] = None,
        split: str = "eval",
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        super().__init__()
        self.config: AppConfig = config if config is not None else get_config()
        self.metadata: pd.DataFrame = metadata.reset_index(drop=True)
        self.split: str = split
        self.image_dir: Path = resolve_path(self.config.data.image_dir)
        self.image_size: int = self.config.data.image_size
        self.demo_mode: bool = self.config.data.demo_mode

        # Build or accept a transform
        if transform is not None:
            self.transform: transforms.Compose = transform
        else:
            all_transforms = get_transforms(self.config)
            self.transform = all_transforms.get(split, all_transforms["eval"])

        # Validate that the expected metadata columns exist
        required = {"image_path", "label", "patient_id", "sex", "age_group", "hospital_id"}
        missing = required - set(self.metadata.columns)
        if missing:
            raise ValueError(
                f"Metadata dataframe is missing columns required by "
                f"MedicalImageDataset: {missing}"
            )

        logger.info(
            "MedicalImageDataset initialised: {} samples, split='{}', "
            "demo_mode={}, image_size={}.",
            len(self.metadata),
            self.split,
            self.demo_mode,
            self.image_size,
        )

    # ── Length & repr ──

    def __len__(self) -> int:
        return len(self.metadata)

    def __repr__(self) -> str:
        return (
            f"MedicalImageDataset(samples={len(self)}, split='{self.split}', "
            f"demo_mode={self.demo_mode})"
        )

    # ── Core item retrieval ──

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, int, Dict[str, Any]]:
        """Return a single (image_tensor, label, metadata_dict) triple.

        Parameters
        ----------
        idx : int
            Index into the metadata dataframe.

        Returns
        -------
        Tuple[torch.Tensor, int, Dict[str, Any]]
            * **image_tensor** -- ``(3, H, W)`` float tensor after transforms.
            * **label** -- integer class label.
            * **metadata_dict** -- dictionary with keys ``patient_id``,
              ``sex``, ``age_group``, ``hospital_id``.
        """
        row: pd.Series = self.metadata.iloc[idx]

        # ── Load or synthesise the image ──
        image = self._load_image(row["image_path"])

        # ── Apply transforms ──
        image_tensor: torch.Tensor = self.transform(image)

        # ── Scalar label ──
        label: int = int(row["label"])

        # ── Metadata dict ──
        metadata_dict: Dict[str, Any] = {
            "patient_id": str(row["patient_id"]),
            "sex": str(row["sex"]),
            "age_group": str(row["age_group"]),
            "hospital_id": str(row["hospital_id"]),
        }

        return image_tensor, label, metadata_dict

    # ── Image I/O helpers ──

    def _load_image(self, relative_path: str) -> Image.Image:
        """Load an image from disk, or synthesise one when appropriate.

        Parameters
        ----------
        relative_path : str
            Path stored in the metadata CSV.  Resolved against
            ``self.image_dir`` if not absolute.

        Returns
        -------
        PIL.Image.Image
            An RGB image of arbitrary size (transforms handle resizing).
        """
        img_path = Path(relative_path)
        if not img_path.is_absolute():
            img_path = self.image_dir / img_path

        if img_path.exists():
            try:
                image = Image.open(img_path).convert("RGB")
                return image
            except Exception as exc:
                logger.warning(
                    "Failed to open '{}': {}. Falling back to placeholder.",
                    img_path,
                    exc,
                )
                return self._placeholder_image(img_path)

        # File does not exist
        return self._placeholder_image(img_path)

    def _placeholder_image(self, img_path: Path) -> Image.Image:
        """Return a synthetic or black placeholder image.

        In demo mode a random grayscale image is generated; in production
        mode a black image is returned and a warning is logged.

        Parameters
        ----------
        img_path : Path
            The path that was expected (used in the log message).

        Returns
        -------
        PIL.Image.Image
            RGB image of shape ``(image_size, image_size)``.
        """
        if self.demo_mode:
            return self._generate_demo_image()

        logger.warning(
            "Image not found at '{}'. Returning black placeholder image.",
            img_path,
        )
        return Image.new("RGB", (self.image_size, self.image_size), color=(0, 0, 0))

    def _generate_demo_image(self) -> Image.Image:
        """Synthesise a random grayscale image for demo purposes.

        Returns
        -------
        PIL.Image.Image
            An ``(image_size, image_size)`` RGB image where all three
            channels contain the same random grayscale values.
        """
        rng = np.random.default_rng()
        gray = rng.integers(0, 256, size=(self.image_size, self.image_size), dtype=np.uint8)
        return Image.fromarray(gray, mode="L").convert("RGB")

    # ── Convenience factories ──

    @classmethod
    def from_hospital(
        cls,
        hospital_id: str,
        partitions: Dict[str, pd.DataFrame],
        config: Optional[AppConfig] = None,
        split: str = "eval",
        transform: Optional[transforms.Compose] = None,
    ) -> "MedicalImageDataset":
        """Create a dataset for a single hospital from pre-loaded partitions.

        Parameters
        ----------
        hospital_id : str
            Key into *partitions*.
        partitions : Dict[str, pd.DataFrame]
            Mapping returned by :func:`data.loaders.metadata_loader.load_metadata`.
        config : AppConfig, optional
            Application configuration.
        split : str
            ``"train"`` or ``"eval"``.
        transform : torchvision.transforms.Compose, optional
            Optional override transform.

        Returns
        -------
        MedicalImageDataset
            Dataset scoped to the requested hospital.

        Raises
        ------
        KeyError
            If *hospital_id* is not present in *partitions*.
        """
        if hospital_id not in partitions:
            available = list(partitions.keys())
            raise KeyError(
                f"Hospital '{hospital_id}' not found in partitions. "
                f"Available: {available}"
            )
        return cls(
            metadata=partitions[hospital_id],
            config=config,
            split=split,
            transform=transform,
        )
