"""
Tests for data.loaders.metadata_loader — schema validation, age binning,
hospital partitioning.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tempfile

import numpy as np
import pandas as pd
import pytest

from core.config import AppConfig
from data.loaders.metadata_loader import (
    REQUIRED_COLUMNS,
    _add_age_groups,
    _handle_missing_values,
    _partition_by_hospital,
    _validate_schema,
    load_metadata,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_valid_csv(
    tmp_dir: str,
    n: int = 100,
    n_hospitals: int = 3,
    rng_seed: int = 42,
) -> str:
    """Write a valid metadata CSV to *tmp_dir* and return its path."""
    rng = np.random.RandomState(rng_seed)
    hospitals = [f"Hospital_{i}" for i in range(n_hospitals)]

    df = pd.DataFrame(
        {
            "patient_id": [f"P{i:04d}" for i in range(n)],
            "image_path": [f"images/img_{i:04d}.png" for i in range(n)],
            "hospital_id": rng.choice(hospitals, size=n),
            "age": rng.randint(1, 100, size=n),
            "sex": rng.choice(["Male", "Female"], size=n),
            "label": rng.randint(0, 2, size=n),
        }
    )
    path = str(Path(tmp_dir) / "metadata.csv")
    df.to_csv(path, index=False)
    return path


def _make_dataframe(**overrides) -> pd.DataFrame:
    """Build a small valid DataFrame, optionally overriding columns."""
    data = {
        "patient_id": ["P0", "P1", "P2", "P3"],
        "image_path": ["a.png", "b.png", "c.png", "d.png"],
        "hospital_id": ["H1", "H1", "H2", "H2"],
        "age": [25, 45, 65, 85],
        "sex": ["Male", "Female", "Male", "Female"],
        "label": [0, 1, 0, 1],
    }
    data.update(overrides)
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Tests — Schema validation
# ---------------------------------------------------------------------------


class TestSchemaValidation:
    """Test _validate_schema raises on missing columns."""

    def test_valid_schema_passes(self):
        df = _make_dataframe()
        _validate_schema(df)  # should not raise

    def test_missing_single_column_raises(self):
        df = _make_dataframe()
        df = df.drop(columns=["age"])
        with pytest.raises(ValueError, match="missing required columns"):
            _validate_schema(df)

    def test_missing_multiple_columns_raises(self):
        df = _make_dataframe()
        df = df.drop(columns=["age", "sex", "label"])
        with pytest.raises(ValueError, match="missing required columns"):
            _validate_schema(df)

    def test_extra_columns_are_fine(self):
        df = _make_dataframe()
        df["extra_col"] = 999
        _validate_schema(df)  # should not raise

    def test_empty_dataframe_with_correct_columns(self):
        df = pd.DataFrame(columns=REQUIRED_COLUMNS)
        _validate_schema(df)  # should not raise — columns exist, just no rows


# ---------------------------------------------------------------------------
# Tests — Age group binning
# ---------------------------------------------------------------------------


class TestAgeGroupBinning:
    """Test _add_age_groups with default config bins."""

    def test_adds_age_group_column(self):
        config = AppConfig()
        df = _make_dataframe()
        result = _add_age_groups(df, config)
        assert "age_group" in result.columns

    def test_young_bin(self):
        config = AppConfig()
        df = _make_dataframe(age=[25, 25, 25, 25])
        result = _add_age_groups(df, config)
        assert all(result["age_group"] == "Young")

    def test_middle_bin(self):
        config = AppConfig()
        df = _make_dataframe(age=[35, 40, 45, 49])
        result = _add_age_groups(df, config)
        assert all(result["age_group"] == "Middle")

    def test_senior_bin(self):
        config = AppConfig()
        df = _make_dataframe(age=[55, 60, 65, 69])
        result = _add_age_groups(df, config)
        assert all(result["age_group"] == "Senior")

    def test_elderly_bin(self):
        config = AppConfig()
        df = _make_dataframe(age=[75, 80, 90, 100])
        result = _add_age_groups(df, config)
        assert all(result["age_group"] == "Elderly")

    def test_all_bins_represented(self):
        config = AppConfig()
        df = _make_dataframe(age=[10, 40, 60, 80])
        result = _add_age_groups(df, config)
        groups = set(result["age_group"].unique())
        assert groups == {"Young", "Middle", "Senior", "Elderly"}

    def test_invalid_bin_config_raises(self):
        """If age_bins length != age_labels length + 1, should raise."""
        config = AppConfig()
        config.bias.age_bins = [0, 50, 100]
        config.bias.age_labels = ["Young"]  # only 1 label for 2 bins => mismatch
        df = _make_dataframe()
        with pytest.raises(ValueError, match="age_bins length"):
            _add_age_groups(df, config)


# ---------------------------------------------------------------------------
# Tests — Hospital partitioning
# ---------------------------------------------------------------------------


class TestHospitalPartitioning:
    """Test _partition_by_hospital."""

    def test_partition_keys_match_hospital_ids(self):
        df = _make_dataframe()
        partitions = _partition_by_hospital(df)
        assert set(partitions.keys()) == {"H1", "H2"}

    def test_partition_row_counts(self):
        df = _make_dataframe()
        partitions = _partition_by_hospital(df)
        assert len(partitions["H1"]) == 2
        assert len(partitions["H2"]) == 2

    def test_total_rows_preserved(self):
        df = _make_dataframe()
        partitions = _partition_by_hospital(df)
        total = sum(len(v) for v in partitions.values())
        assert total == len(df)

    def test_single_hospital(self):
        df = _make_dataframe(hospital_id=["H1", "H1", "H1", "H1"])
        partitions = _partition_by_hospital(df)
        assert list(partitions.keys()) == ["H1"]
        assert len(partitions["H1"]) == 4


# ---------------------------------------------------------------------------
# Tests — Full load_metadata with tempfile
# ---------------------------------------------------------------------------


class TestLoadMetadata:
    """Integration tests for load_metadata using temporary CSV files."""

    def test_loads_valid_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _make_valid_csv(tmp, n=60, n_hospitals=3)
            config = AppConfig()
            partitions = load_metadata(csv_path=csv_path, config=config)

            assert len(partitions) > 0
            total_rows = sum(len(v) for v in partitions.values())
            assert total_rows == 60

    def test_partitions_have_age_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _make_valid_csv(tmp)
            config = AppConfig()
            partitions = load_metadata(csv_path=csv_path, config=config)

            for hid, df in partitions.items():
                assert "age_group" in df.columns, (
                    f"Hospital {hid} missing age_group column"
                )

    def test_missing_csv_raises(self):
        with pytest.raises(FileNotFoundError):
            load_metadata(csv_path="/nonexistent/path/metadata.csv", config=AppConfig())

    def test_missing_column_in_csv_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Write a CSV missing the 'age' column
            df = pd.DataFrame(
                {
                    "patient_id": ["P0"],
                    "image_path": ["a.png"],
                    "hospital_id": ["H1"],
                    "sex": ["Male"],
                    "label": [0],
                }
            )
            path = str(Path(tmp) / "bad.csv")
            df.to_csv(path, index=False)

            with pytest.raises(ValueError, match="missing required columns"):
                load_metadata(csv_path=path, config=AppConfig())

    def test_handles_missing_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            df = pd.DataFrame(
                {
                    "patient_id": ["P0", "P1", "P2", "P3"],
                    "image_path": ["a.png", "b.png", "c.png", "d.png"],
                    "hospital_id": ["H1", "H1", "H1", "H1"],
                    "age": [25, None, 65, None],
                    "sex": ["Male", None, "Female", None],
                    "label": [0, 1, None, 1],
                }
            )
            path = str(Path(tmp) / "with_na.csv")
            df.to_csv(path, index=False)

            config = AppConfig()
            partitions = load_metadata(csv_path=path, config=config)
            combined = pd.concat(partitions.values(), ignore_index=True)

            # No NaNs should remain in critical columns
            assert not combined["age"].isna().any()
            assert not combined["sex"].isna().any()
            assert not combined["label"].isna().any()
