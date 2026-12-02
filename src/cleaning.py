"""Cleaning, ICD-9 grouping and feature derivation.

Every exclusion is logged so the README can report the cohort flow.
"""

from __future__ import annotations

import pandas as pd

from config import EXCLUDED_DISCHARGE_IDS, MISSING_MARKER, TARGET

# ICD-9-CM chapter-based grouping, following Strack et al. (2014),
# BioMed Research International, doi:10.1155/2014/781670 (Table 2).
ICD9_NUMERIC_GROUPS = [
    ("Neoplasms", 140, 239.99),
    ("Diabetes", 250, 250.99),
    ("Circulatory", 390, 459.99),
    ("Respiratory", 460, 519.99),
    ("Digestive", 520, 579.99),
    ("Genitourinary", 580, 629.99),
    ("Musculoskeletal", 710, 739.99),
    ("Injury/poisoning", 800, 999.99),
]
# Symptom codes that Strack et al. assign to the related organ-system group.
ICD9_SINGLE_CODES = {785: "Circulatory", 786: "Respiratory", 787: "Digestive",
                     788: "Genitourinary"}

# Trauma center (7) and Newborn (4) have < 30 encounters each in this cohort,
# too few to estimate; they are pooled with the unmapped codes (5, 6, 8).
ADMISSION_TYPE = {"1": "Emergency", "2": "Urgent", "3": "Elective"}
DISCHARGE_GROUP = {
    "1": "Home", "6": "Home + home health", "8": "Home + home health",
    "3": "SNF/ICF/long-term care", "4": "SNF/ICF/long-term care",
    "23": "SNF/ICF/long-term care", "24": "SNF/ICF/long-term care",
    "15": "SNF/ICF/long-term care",
    "2": "Transfer: hospital/rehab/other", "5": "Transfer: hospital/rehab/other",
    "22": "Transfer: hospital/rehab/other", "27": "Transfer: hospital/rehab/other",
    "28": "Transfer: hospital/rehab/other", "29": "Transfer: hospital/rehab/other",
    "30": "Transfer: hospital/rehab/other", "9": "Transfer: hospital/rehab/other",
    "10": "Transfer: hospital/rehab/other",
    "7": "Left against medical advice",
}
ADMISSION_SOURCE = {"7": "Emergency room", "1": "Referral", "2": "Referral",
                    "3": "Referral", "4": "Transfer", "5": "Transfer",
                    "6": "Transfer", "10": "Transfer", "22": "Transfer",
                    "25": "Transfer"}
TOP_SPECIALTIES = 10
MEDICATION_COLUMNS_START = "metformin"
MEDICATION_COLUMNS_END = "metformin-pioglitazone"


def icd9_group(code: str) -> str:
    """Map one ICD-9-CM code string to a clinical category."""
    if code == MISSING_MARKER or code == "":
        return "Missing"
    if code[0] in "VE":          # supplementary V/E codes
        return "Other"
    value = float(code)
    whole = int(value)
    if whole in ICD9_SINGLE_CODES:
        return ICD9_SINGLE_CODES[whole]
    for name, low, high in ICD9_NUMERIC_GROUPS:
        if low <= value <= high:
            return name
    return "Other"


def _log(log: list, step: str, before: int, after: int) -> None:
    log.append({"step": step, "rows_before": before, "rows_removed": before - after,
                "rows_after": after})


def apply_exclusions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove ineligible encounters; return data and a cohort-flow log."""
    log: list = []
    n0 = len(df)
    df = df[~df["discharge_disposition_id"].isin(EXCLUDED_DISCHARGE_IDS)]
    _log(log, "Exclude expired / hospice discharges (IDs 11,13,14,19,20,21)", n0, len(df))
    n1 = len(df)
    df = df[df["gender"] != "Unknown/Invalid"]
    _log(log, "Exclude gender = Unknown/Invalid", n1, len(df))
    return df.copy(), pd.DataFrame(log)


def drop_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop columns with documented reasons; return data and a decision log."""
    reasons = {
        "weight": "~97% missing; imputation would be fabrication",
        "payer_code": "~40% missing; administrative, not a patient/encounter clinical factor",
        "examide": "constant (single value) - no information",
        "citoglipton": "constant (single value) - no information",
    }
    present = {c: r for c, r in reasons.items() if c in df.columns}
    log = pd.DataFrame({"column": present.keys(), "decision": "dropped",
                        "reason": present.values()})
    return df.drop(columns=list(present)), log


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """Recode categories, group diagnoses, build the target and count features."""
    out = df.copy()
    numeric = ["time_in_hospital", "num_lab_procedures", "num_procedures",
               "num_medications", "number_outpatient", "number_emergency",
               "number_inpatient", "number_diagnoses"]
    out[numeric] = out[numeric].astype(int)

    out[TARGET] = (out["readmitted"] == "<30").astype(int)
    out["race"] = out["race"].replace(MISSING_MARKER, "Unknown")
    out["age_band"] = out["age"].str.strip("[)")
    out["admission_type"] = out["admission_type_id"].map(ADMISSION_TYPE).fillna("Other/unknown")
    out["discharge_group"] = out["discharge_disposition_id"].map(DISCHARGE_GROUP).fillna("Other/unknown")
    out["admission_source"] = out["admission_source_id"].map(ADMISSION_SOURCE).fillna("Other/unknown")

    specialty = out["medical_specialty"].replace(MISSING_MARKER, "Unknown")
    top = specialty[specialty != "Unknown"].value_counts().index[:TOP_SPECIALTIES]
    out["specialty_group"] = specialty.where(specialty.isin(top) | (specialty == "Unknown"), "Other")

    for col in ("diag_1", "diag_2", "diag_3"):
        out[f"{col}_group"] = out[col].map(icd9_group)

    out["A1C_result"] = out["A1Cresult"].replace("None", "Not measured")
    out["max_glu_result"] = out["max_glu_serum"].replace("None", "Not measured")

    meds = out.loc[:, MEDICATION_COLUMNS_START:MEDICATION_COLUMNS_END]
    out["n_diabetes_meds"] = (meds != "No").sum(axis=1)
    out["n_dose_changes"] = meds.isin(["Up", "Down"]).sum(axis=1)

    out["los_band"] = pd.cut(out["time_in_hospital"], [0, 2, 4, 6, 9, 14],
                             labels=["1-2", "3-4", "5-6", "7-9", "10-14"])
    out["prior_inpatient_band"] = pd.cut(out["number_inpatient"], [-1, 0, 1, 2, 3, 100],
                                         labels=["0", "1", "2", "3", "4+"])
    return out


def icd9_mapping_table() -> pd.DataFrame:
    """Return the ICD-9 grouping rules as a documentation table."""
    rows = [{"group": n, "icd9_range": f"{lo:g}-{int(hi)}.xx"} for n, lo, hi in ICD9_NUMERIC_GROUPS]
    rows += [{"group": g, "icd9_range": f"{c}.xx (symptom code)"} for c, g in ICD9_SINGLE_CODES.items()]
    rows += [{"group": "Other", "icd9_range": "all remaining codes incl. V and E codes"},
             {"group": "Missing", "icd9_range": "'?' in source"}]
    return pd.DataFrame(rows).sort_values("group")
