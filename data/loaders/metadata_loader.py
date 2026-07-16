"""
Metadata loader for the Trustworthy Medical FL system.

Reads a patient-level metadata CSV, validates its schema, handles missing
values, bins ages into demographic groups, and partitions rows by hospital.
"""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from loguru import logger

from core.config import AppConfig, get_config, resolve_path

# ── Required columns in every metadata CSV ──
REQUIRED_COLUMNS = [
    "patient_id",
    "image_path",
    "hospital_id",
    "age",
    "sex",
    "label",
]


def _validate_schema(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` if any required column is missing.

    Parameters
    ----------
    df : pd.DataFrame
        The raw dataframe to validate.

    Raises
    ------
    ValueError
        If one or more required columns are absent.
    """
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Metadata CSV is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def _handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill or drop rows with missing values and log what was changed.

    Strategy
    --------
    * ``patient_id``, ``image_path``, ``hospital_id`` -- drop rows where any
      of these critical identifiers are missing.
    * ``age`` -- fill with the median age (rounded to int).
    * ``sex`` -- fill with ``"Unknown"``.
    * ``label`` -- fill with ``0`` (negative / majority class).

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe that has already passed schema validation.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe.
    """
    initial_len = len(df)

    # Drop rows missing critical identifiers
    critical = ["patient_id", "image_path", "hospital_id"]
    df = df.dropna(subset=critical).copy()
    dropped = initial_len - len(df)
    if dropped > 0:
        logger.warning(
            "Dropped {} rows with missing critical fields (patient_id / "
            "image_path / hospital_id).",
            dropped,
        )

    # Fill age with median
    if df["age"].isna().any():
        median_age = int(df["age"].median()) if not df["age"].isna().all() else 50
        n_filled = int(df["age"].isna().sum())
        df["age"] = df["age"].fillna(median_age).astype(int)
        logger.info("Filled {} missing age values with median ({}).", n_filled, median_age)

    # Fill sex with "Unknown"
    if df["sex"].isna().any():
        n_filled = int(df["sex"].isna().sum())
        df["sex"] = df["sex"].fillna("Unknown")
        logger.info("Filled {} missing sex values with 'Unknown'.", n_filled)

    # Fill label with 0
    if df["label"].isna().any():
        n_filled = int(df["label"].isna().sum())
        df["label"] = df["label"].fillna(0).astype(int)
        logger.info("Filled {} missing label values with 0.", n_filled)

    return df


def _add_age_groups(df: pd.DataFrame, config: AppConfig) -> pd.DataFrame:
    """Bin the ``age`` column into demographic groups.

    Uses ``config.bias.age_bins`` and ``config.bias.age_labels`` to create
    the ``age_group`` column via :func:`pandas.cut`.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with a numeric ``age`` column.
    config : AppConfig
        Application configuration providing bin edges and labels.

    Returns
    -------
    pd.DataFrame
        Dataframe with the new ``age_group`` column.
    """
    bins = config.bias.age_bins
    labels = config.bias.age_labels

    if len(bins) != len(labels) + 1:
        raise ValueError(
            f"age_bins length ({len(bins)}) must be exactly one more than "
            f"age_labels length ({len(labels)})."
        )

    df["age_group"] = pd.cut(
        df["age"],
        bins=bins,
        labels=labels,
        right=False,
        include_lowest=True,
    )

    # Anything outside the defined range falls into the nearest edge group.
    df["age_group"] = df["age_group"].cat.add_categories("Unknown").fillna("Unknown")
    unknown_count = int((df["age_group"] == "Unknown").sum())
    if unknown_count > 0:
        logger.warning(
            "{} patients have ages outside the configured bins {} and were "
            "assigned age_group='Unknown'.",
            unknown_count,
            bins,
        )

    logger.info(
        "Age-group distribution:\n{}",
        df["age_group"].value_counts().to_string(),
    )
    return df


def _partition_by_hospital(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Split the dataframe into per-hospital partitions.

    Parameters
    ----------
    df : pd.DataFrame
        Full metadata dataframe.

    Returns
    -------
    Dict[str, pd.DataFrame]
        Mapping from ``hospital_id`` to the corresponding subset dataframe,
        each with a reset index.
    """
    partitions: Dict[str, pd.DataFrame] = {}
    for hospital_id, group_df in df.groupby("hospital_id"):
        partitions[str(hospital_id)] = group_df.reset_index(drop=True)
        logger.info(
            "Hospital '{}': {} patients ({} positive, {:.1f}% prevalence).",
            hospital_id,
            len(group_df),
            int(group_df["label"].sum()),
            100.0 * group_df["label"].mean(),
        )
    return partitions


def load_metadata(
    csv_path: Optional[str] = None,
    config: Optional[AppConfig] = None,
) -> Dict[str, pd.DataFrame]:
    """Load, validate, enrich, and partition the metadata CSV.

    This is the main entry-point of the module.  It performs every step in
    sequence:

    1. Read the CSV from *csv_path* (or the path in the global config).
    2. Validate that all required columns are present.
    3. Handle missing / null values.
    4. Add the ``age_group`` column.
    5. Partition by ``hospital_id``.

    Parameters
    ----------
    csv_path : str, optional
        Path to the metadata CSV.  If ``None``, the path is read from
        ``config.data.metadata_csv`` (resolved relative to project root).
    config : AppConfig, optional
        Application configuration.  If ``None``, the global singleton
        returned by :func:`core.config.get_config` is used.

    Returns
    -------
    Dict[str, pd.DataFrame]
        ``{hospital_id: DataFrame}`` where each dataframe contains the
        columns from the original CSV plus ``age_group``.

    Raises
    ------
    FileNotFoundError
        If the resolved CSV path does not exist.
    ValueError
        If required columns are missing or age bin configuration is invalid.
    """
    if config is None:
        config = get_config()

    # Resolve the CSV path
    if csv_path is None:
        csv_path = str(resolve_path(config.data.metadata_csv))
    csv_file = Path(csv_path)

    if not csv_file.exists():
        raise FileNotFoundError(
            f"Metadata CSV not found at '{csv_file}'. "
            "Run scripts/prepare_demo_data.py to generate demo data."
        )

    logger.info("Loading metadata from '{}'.", csv_file)
    df = pd.read_csv(csv_file)
    logger.info("Loaded {} rows x {} columns.", len(df), len(df.columns))

    # Pipeline
    _validate_schema(df)
    df = _handle_missing_values(df)
    df = _add_age_groups(df, config)
    partitions = _partition_by_hospital(df)

    logger.info(
        "Metadata loading complete: {} hospitals, {} total patients.",
        len(partitions),
        sum(len(v) for v in partitions.values()),
    )
    return partitions
