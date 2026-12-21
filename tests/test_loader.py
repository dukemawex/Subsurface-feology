"""Tests for src/data/loader.py."""

import pandas as pd
import pytest

# We test the column standardization logic without actual LAS files.
from src.data.loader import REQUIRED_CURVES, _standardize_columns


def test_standardize_columns_exact_names():
    df = pd.DataFrame(
        {
            "GR": [50.0, 60.0],
            "RHOB": [2.3, 2.4],
            "NPHI": [0.2, 0.3],
            "DT": [80.0, 85.0],
            "RDEP": [10.0, 12.0],
            "RSHA": [5.0, 6.0],
            "DEPTH": [1000.0, 1001.0],
        }
    )
    result = _standardize_columns(df)
    for curve in REQUIRED_CURVES:
        assert curve in result.columns, f"Missing curve {curve}"


def test_standardize_columns_aliases():
    """Aliases should be resolved to canonical names."""
    df = pd.DataFrame(
        {
            "CGR": [50.0],  # alias for GR
            "RHOZ": [2.3],  # alias for RHOB
            "CNCF": [0.2],  # alias for NPHI
            "DTCO": [80.0],  # alias for DT
            "ILD": [10.0],  # alias for RDEP
            "ILS": [5.0],  # alias for RSHA
            "DEPTH": [1000.0],
        }
    )
    result = _standardize_columns(df)
    assert result["GR"].iloc[0] == pytest.approx(50.0)
    assert result["RHOB"].iloc[0] == pytest.approx(2.3)
    assert result["NPHI"].iloc[0] == pytest.approx(0.2)


def test_standardize_columns_missing_curve():
    """Missing curves should be NaN."""
    df = pd.DataFrame({"DEPTH": [1000.0], "GR": [50.0]})
    result = _standardize_columns(df)
    assert result["RHOB"].isna().all()
    assert result["NPHI"].isna().all()


def test_load_force2020_groupby(tmp_path):
    """load_force2020 should split by WELL_ID and return list."""
    csv_content = (
        "WELL;DEPTH;GR;RHOB;NPHI;DT;RDEP;RSHA\n"
        "WELL_A;1000;50;2.3;0.2;80;10;5\n"
        "WELL_A;1001;51;2.3;0.2;80;10;5\n"
        "WELL_B;2000;60;2.5;0.3;90;15;8\n"
    )
    csv_file = tmp_path / "train.csv"
    csv_file.write_text(csv_content)

    from src.data.loader import load_force2020

    wells = load_force2020(str(csv_file))
    assert len(wells) == 2
    well_ids = {w["WELL_ID"].iloc[0] for w in wells}
    assert "WELL_A" in well_ids
    assert "WELL_B" in well_ids


def test_load_force2020_duplicate_aliases_do_not_create_duplicate_columns(tmp_path):
    csv_file = tmp_path / "train.csv"
    csv_file.write_text(
        "WELL;DEPTH;GR;CGR;RHOB;NPHI;DT;RDEP;RSHA\n" "WELL_A;1000;50;999;2.3;0.2;80;10;5\n"
    )
    from src.data.loader import load_force2020

    wells = load_force2020(csv_file)
    assert len(wells) == 1
    assert wells[0].columns.is_unique
    assert wells[0]["GR"].iloc[0] == pytest.approx(50.0)
    assert "CGR" not in wells[0].columns
    assert wells[0]["WELL_ID"].iloc[0] == "WELL_A"
