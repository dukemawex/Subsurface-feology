"""LAS and CSV data loading utilities."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import lasio
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Canonical curve names and their common aliases
CURVE_ALIASES: dict[str, list[str]] = {
    "GR": ["GR", "GR_EDTC", "CGR", "SGR", "GR_RAW"],
    "RHOB": ["RHOB", "RHOZ", "DEN", "DENC", "RHOB_EDTC"],
    "NPHI": ["NPHI", "TNPHI", "NPHI_EDTC", "CNCF", "NEUT"],
    "DT": ["DT", "DTCO", "DTC", "AC", "DT4P"],
    "RDEP": ["RDEP", "ILD", "LLD", "RT90", "RD", "RDEEP", "ILM"],
    "RSHA": ["RSHA", "ILS", "LLS", "RS", "RSHALLOW", "RSHAL"],
    "CALI": ["CALI", "CAL", "HCAL"],
    "DEPTH": ["DEPTH", "DEPT", "MD", "TVDSS"],
}

REQUIRED_CURVES = ["GR", "RHOB", "NPHI", "DT", "RDEP", "RSHA"]


def _resolve_column(df: pd.DataFrame, canonical: str, aliases: list[str]) -> pd.Series:
    """Return first matching alias column, or NaN series if none found."""
    for alias in aliases:
        if alias in df.columns:
            return df[alias]
    return pd.Series(np.nan, index=df.index, name=canonical)


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw column names to canonical names."""
    result: dict[str, pd.Series] = {}
    for canonical, aliases in CURVE_ALIASES.items():
        result[canonical] = _resolve_column(df, canonical, aliases)
    return pd.DataFrame(result)


def load_las_file(path: str | Path, well_id: Optional[str] = None) -> pd.DataFrame:
    """Load a single LAS file and return a cleaned DataFrame.

    Parameters
    ----------
    path:
        Path to the LAS file.
    well_id:
        Override well identifier. If None, extracted from LAS header.

    Returns
    -------
    pd.DataFrame with columns: WELL_ID, DEPTH, GR, RHOB, NPHI, DT, RDEP, RSHA, ...
    """
    path = Path(path)
    try:
        las = lasio.read(str(path))
    except Exception as exc:
        logger.error("Failed to read LAS %s: %s", path, exc)
        raise

    df_raw = las.df().reset_index()
    # The index after reset is DEPTH or DEPT
    depth_col = df_raw.columns[0]
    df_raw = df_raw.rename(columns={depth_col: "DEPTH"})
    # Uppercase all column names
    df_raw.columns = [c.upper() for c in df_raw.columns]

    df = _standardize_columns(df_raw)

    # Determine well_id
    if well_id is None:
        wname = las.well.get("WELL", None)
        well_id = str(wname.value).strip() if wname and wname.value else path.stem

    df.insert(0, "WELL_ID", well_id)

    # Replace lasio null values (-9999.25, -999.25) with NaN
    df = df.replace([-9999.25, -999.25, -9999, -999], np.nan)

    # Drop rows where all log curves are NaN
    log_cols = [c for c in REQUIRED_CURVES if c in df.columns]
    df = df.dropna(subset=log_cols, how="all")

    df = df.sort_values("DEPTH").reset_index(drop=True)
    logger.info("Loaded %s: %d rows, curves=%s", path.name, len(df), list(df.columns))
    return df


def load_volve(raw_dir: str | Path) -> list[pd.DataFrame]:
    """Load all Volve LAS files from raw_dir/volve/."""
    raw_dir = Path(raw_dir)
    volve_dir = raw_dir / "volve"
    las_files = sorted(volve_dir.glob("**/*.las")) + sorted(volve_dir.glob("**/*.LAS"))
    if not las_files:
        logger.warning("No LAS files found in %s", volve_dir)
        return []
    wells = []
    for f in las_files:
        try:
            wells.append(load_las_file(f))
        except Exception as exc:
            logger.warning("Skipping %s: %s", f, exc)
    logger.info("Loaded %d Volve wells", len(wells))
    return wells


def load_force2020(csv_path: str | Path) -> list[pd.DataFrame]:
    """Load FORCE 2020 CSV and split by WELL_ID."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path, sep=";")
    df.columns = [c.strip().upper() for c in df.columns]

    # Rename FORCE-specific columns to canonical names
    rename_map: dict[str, str] = {}
    for canonical, aliases in CURVE_ALIASES.items():
        for alias in aliases:
            if alias in df.columns and canonical not in df.columns:
                rename_map[alias] = canonical
    df = df.rename(columns=rename_map)

    # Ensure WELL_ID column
    if "WELL" in df.columns and "WELL_ID" not in df.columns:
        df = df.rename(columns={"WELL": "WELL_ID"})

    # Replace nulls
    df = df.replace([-9999.25, -999.25, -9999, -999], np.nan)

    # Ensure DEPTH column
    if "DEPTH" not in df.columns and "DEPT" in df.columns:
        df = df.rename(columns={"DEPT": "DEPTH"})

    wells = []
    for well_id, grp in df.groupby("WELL_ID"):
        grp = grp.sort_values("DEPTH").reset_index(drop=True)
        log_cols = [c for c in REQUIRED_CURVES if c in grp.columns]
        grp = grp.dropna(subset=log_cols, how="all")
        if len(grp) > 0:
            wells.append(grp)
    logger.info("Loaded %d FORCE 2020 wells from %s", len(wells), csv_path.name)
    return wells


def load_all_wells(cfg) -> list[pd.DataFrame]:
    """Load all wells from all configured sources."""
    wells: list[pd.DataFrame] = []
    raw_dir = Path(cfg.data.raw_dir)

    force_csv = Path(cfg.data.force_csv)
    if force_csv.exists():
        wells.extend(load_force2020(force_csv))

    volve_dir = raw_dir / "volve"
    if volve_dir.exists():
        wells.extend(load_volve(raw_dir))

    if not wells:
        raise FileNotFoundError(
            f"No well data found. Run `dvc pull` to fetch data to {raw_dir}"
        )
    return wells
