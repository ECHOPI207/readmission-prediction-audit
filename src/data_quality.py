"""Data-quality audit of the raw encounter file, run *before* any cleaning."""

from __future__ import annotations

import pandas as pd

from config import MISSING_MARKER, RAW_FILE

# Category values that the data dictionary marks as unknown / not mapped.
INVALID_CODES = {
    "gender": {"Unknown/Invalid"},
    "admission_type_id": {"5", "6", "8"},                 # Not Available, NULL, Not Mapped
    "discharge_disposition_id": {"18", "25", "26"},       # NULL, Not Mapped, Unknown/Invalid
    "admission_source_id": {"9", "15", "17", "20", "21"},  # Not Available, NULL, Not Mapped, Unknown
}


def load_raw(path=RAW_FILE) -> pd.DataFrame:
    """Read the raw CSV as strings so '?' and 'None' are kept verbatim."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def column_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column missing ('?'), invalid-category and cardinality counts."""
    rows = []
    n = len(df)
    for col in df.columns:
        missing = int((df[col] == MISSING_MARKER).sum())
        invalid = int(df[col].isin(INVALID_CODES.get(col, set())).sum())
        rows.append({
            "column": col,
            "n_missing_qmark": missing,
            "pct_missing": round(100 * missing / n, 2),
            "n_invalid_or_unmapped": invalid,
            "pct_invalid_or_unmapped": round(100 * invalid / n, 2),
            "n_unique": df[col].nunique(),
        })
    return pd.DataFrame(rows).sort_values("pct_missing", ascending=False)


def dataset_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Dataset-level checks: size, duplicates, repeated patients, constants."""
    constant_cols = [c for c in df.columns if df[c].nunique() == 1]
    checks = {
        "rows (encounters)": len(df),
        "columns": df.shape[1],
        "duplicate rows": int(df.duplicated().sum()),
        "duplicate encounter_id": int(df["encounter_id"].duplicated().sum()),
        "distinct patient_nbr": df["patient_nbr"].nunique(),
        "patients with >1 encounter": int((df["patient_nbr"].value_counts() > 1).sum()),
        "constant columns": ", ".join(constant_cols) or "none",
        "'None' in A1Cresult (test not done)": int((df["A1Cresult"] == "None").sum()),
        "'None' in max_glu_serum (test not done)": int((df["max_glu_serum"] == "None").sum()),
    }
    return pd.DataFrame({"check": checks.keys(), "value": [str(v) for v in checks.values()]})
