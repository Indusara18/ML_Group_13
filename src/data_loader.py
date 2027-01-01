"""File paths and loading functions shared by every step."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "ibtracs_since1980_list_v04r01.csv"
DATASET_FILE = ROOT / "data" / "processed" / "ri_dataset.csv"
FEATURES_FILE = ROOT / "data" / "processed" / "ri_features.csv"
FIGURES_DIR = ROOT / "reports" / "figures"


def load_raw():
    """Load the raw IBTrACS file."""
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Put the IBTrACS CSV at {RAW_FILE}")
    return pd.read_csv(
        RAW_FILE,
        skiprows=[1],            # second row holds units, not data
        keep_default_na=False,   # keep "NA" (North Atlantic) as text
        na_values=["", " "],
        low_memory=False,
    )


def load_processed(path):
    """Load a file saved by an earlier step."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier steps first.")
    return pd.read_csv(path, keep_default_na=False, na_values=[""], parse_dates=["ISO_TIME"])
