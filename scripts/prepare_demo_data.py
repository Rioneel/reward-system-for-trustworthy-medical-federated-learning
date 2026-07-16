#!/usr/bin/env python
"""
Generate synthetic demo data for the Trustworthy Medical FL system.

Creates:
  * ``data/demo/demo_metadata.csv`` -- 500 synthetic patient records spread
    across four hospitals.
  * ``data/demo/sample_images/`` -- one 224x224 grayscale PNG per patient,
    using simple synthetic patterns (gradient + noise).

The script is designed to be run standalone from the project root::

    python -m scripts.prepare_demo_data
    # or
    python scripts/prepare_demo_data.py
"""

import sys
from pathlib import Path

# ── Ensure the project root is on sys.path so ``core.config`` resolves ──
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
from loguru import logger
from PIL import Image

from core.config import get_config, resolve_path

# ── Constants ──
HOSPITAL_IDS = [
    "NIH_Hospital",
    "CheXpert_Clinic",
    "MIMIC_Medical",
    "Regional_Health",
]

SEXES = ["Male", "Female"]

# Approximate hospital size weights (some hospitals contribute more data)
HOSPITAL_WEIGHTS = [0.30, 0.25, 0.25, 0.20]

# Target positive-label prevalence (~30 %)
POSITIVE_RATE = 0.30

# Age range
AGE_MIN = 20
AGE_MAX = 90


def _generate_metadata(
    num_patients: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Create a synthetic metadata dataframe.

    Parameters
    ----------
    num_patients : int
        Total number of patients to generate.
    rng : numpy.random.Generator
        Seeded random number generator for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: ``patient_id``, ``image_path``, ``hospital_id``, ``age``,
        ``sex``, ``label``.
    """
    # Assign patients to hospitals according to weights
    hospital_ids = rng.choice(
        HOSPITAL_IDS, size=num_patients, p=HOSPITAL_WEIGHTS
    )

    # Realistic age distribution: roughly normal centred around 55
    ages = rng.normal(loc=55, scale=15, size=num_patients)
    ages = np.clip(ages, AGE_MIN, AGE_MAX).astype(int)

    sexes = rng.choice(SEXES, size=num_patients)

    # Labels with ~30 % positive rate
    labels = rng.choice([0, 1], size=num_patients, p=[1 - POSITIVE_RATE, POSITIVE_RATE])

    patient_ids = [f"PAT_{i:05d}" for i in range(num_patients)]
    image_paths = [f"{pid}.png" for pid in patient_ids]

    df = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "image_path": image_paths,
            "hospital_id": hospital_ids,
            "age": ages,
            "sex": sexes,
            "label": labels,
        }
    )
    return df


def _generate_synthetic_image(
    rng: np.random.Generator,
    size: int = 224,
    label: int = 0,
) -> Image.Image:
    """Create a single synthetic grayscale image.

    The image is a blend of a directional gradient and random noise.  The
    gradient direction is varied per-image so each one looks slightly
    different.  Positive-label images receive a subtle bright spot in the
    centre to simulate a lesion-like feature.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator.
    size : int
        Width and height of the output image.
    label : int
        Class label.  Positive samples get an additional bright region.

    Returns
    -------
    PIL.Image.Image
        Grayscale ``(size, size)`` image.
    """
    # Base gradient (horizontal or vertical, randomly rotated)
    x = np.linspace(0, 1, size)
    y = np.linspace(0, 1, size)
    xv, yv = np.meshgrid(x, y)

    angle = rng.uniform(0, 2 * np.pi)
    gradient = 0.5 + 0.5 * np.sin(xv * np.cos(angle) * 4 + yv * np.sin(angle) * 4)

    # Random noise
    noise = rng.uniform(0, 1, size=(size, size))

    # Blend
    image = 0.6 * gradient + 0.4 * noise

    # Simulate a lesion-like bright spot for positive cases
    if label == 1:
        cy, cx = size // 2, size // 2
        radius = rng.integers(15, 35)
        yy, xx = np.ogrid[:size, :size]
        mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius ** 2
        image[mask] = np.clip(image[mask] + 0.25, 0, 1)

    # Scale to uint8
    image_uint8 = (image * 255).astype(np.uint8)
    return Image.fromarray(image_uint8, mode="L")


def prepare_demo_data() -> Path:
    """Run the full demo-data generation pipeline.

    Returns
    -------
    Path
        Absolute path to the generated ``demo_metadata.csv``.
    """
    config = get_config()
    rng = np.random.default_rng(seed=42)

    num_patients: int = config.data.demo_num_patients
    image_size: int = config.data.image_size

    logger.info("Generating demo data: {} patients.", num_patients)

    # ── 1. Metadata CSV ──
    df = _generate_metadata(num_patients, rng)

    csv_path = resolve_path(config.data.metadata_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    logger.info("Metadata CSV saved to '{}'.", csv_path)

    # ── 2. Sample images ──
    image_dir = resolve_path(config.data.image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)

    for i, row in df.iterrows():
        img = _generate_synthetic_image(rng, size=image_size, label=int(row["label"]))
        img_path = image_dir / row["image_path"]
        img.save(img_path)

        # Progress logging every 100 images
        if (int(i) + 1) % 100 == 0:
            logger.info("  Generated {}/{} images.", int(i) + 1, num_patients)

    logger.info("All {} sample images saved to '{}'.", num_patients, image_dir)

    # ── 3. Summary ──
    logger.info("--- Demo Data Summary ---")
    logger.info("Total patients: {}", num_patients)
    logger.info("Hospitals:\n{}", df["hospital_id"].value_counts().to_string())
    logger.info("Label distribution:\n{}", df["label"].value_counts().to_string())
    logger.info(
        "Age range: {}-{}, mean={:.1f}",
        df["age"].min(),
        df["age"].max(),
        df["age"].mean(),
    )
    logger.info("Sex distribution:\n{}", df["sex"].value_counts().to_string())

    return csv_path


# ── CLI entry-point ──
if __name__ == "__main__":
    logger.info("Starting demo data preparation...")
    output = prepare_demo_data()
    logger.info("Done. CSV at: {}", output)
