"""Shared paths and constants for the readmission analytics project."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
REPORTS_DIR = PROJECT_DIR / "reports"
TABLES_DIR = REPORTS_DIR / "tables"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_FILE = RAW_DIR / "diabetic_data.csv"
CLEAN_FILE = PROCESSED_DIR / "encounters_clean.csv"

RANDOM_SEED = 42
TEST_SIZE = 0.20            # share of *patients* held out for testing
CV_FOLDS = 5                # GroupKFold folds for out-of-fold threshold choice
BOOTSTRAP_ROUNDS = 500      # patient-level bootstrap resamples for metric CIs
PERMUTATION_REPEATS = 5     # repeats per feature for permutation importance

# Operational flagging rule: a discharge team can follow up a fixed share of
# discharges. 20% is an illustrative capacity assumption, not a clinical cut-off.
FLAG_SHARE = 0.20

MISSING_MARKER = "?"
HIGH_MISSINGNESS = 0.30     # columns above this share missing are reviewed

# Discharge dispositions after which 30-day readmission is impossible or not
# meaningful (IDS_mapping.csv): 11 Expired, 13 Hospice/home,
# 14 Hospice/medical facility, 19-21 Expired (Medicaid hospice).
EXCLUDED_DISCHARGE_IDS = {"11", "13", "14", "19", "20", "21"}

TARGET = "readmit_30d"

# Figure styling (validated categorical slots 1-2 and text inks).
COLOR_PRIMARY = "#257de0"
COLOR_SECONDARY = "#f47230"
COLOR_TEXT = "#191919"
COLOR_MUTED = "#666666"
COLOR_GRID = "#e6e6e6"
