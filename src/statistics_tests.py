"""Descriptive rates and inferential statistics for 30-day readmission.

Two populations are used on purpose:
* Rates and chi-square tests use the FIRST eligible encounter per patient,
  because the chi-square test assumes independent observations.
* The adjusted logistic regression uses ALL eligible encounters with
  cluster-robust (patient-level) standard errors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency
from statsmodels.stats.proportion import proportion_confint

from config import TARGET

DESCRIPTIVE_FACTORS = {
    "age_band": "Age band (years)",
    "admission_type": "Admission type",
    "los_band": "Length of stay (days)",
    "prior_inpatient_band": "Inpatient visits in prior year",
    "A1C_result": "HbA1c result",
    "change": "Diabetes medication changed",
}
CONFIDENCE = 0.95
MLE_MAX_ITER = 200  # Newton iterations; statsmodels' default (35) can stop early
P_FLOOR = 1e-300    # smallest p-value printed; smaller values underflow to 0


def format_p(p_value: float) -> str:
    """Format a p-value; report underflow as an upper bound, never as 0."""
    return f"<{P_FLOOR:.0e}" if p_value < P_FLOOR else f"{p_value:.2e}"


def first_encounter_per_patient(df: pd.DataFrame) -> pd.DataFrame:
    """Keep each patient's earliest eligible encounter (lowest encounter_id)."""
    ordered = df.assign(_eid=df["encounter_id"].astype(np.int64)).sort_values("_eid")
    return ordered.drop_duplicates("patient_nbr").drop(columns="_eid")


def rate_table(df: pd.DataFrame, factor: str) -> pd.DataFrame:
    """Readmission rate per level with a Wilson 95% confidence interval."""
    grouped = df.groupby(factor, observed=True)[TARGET].agg(["sum", "count"])
    low, high = proportion_confint(grouped["sum"], grouped["count"],
                                   alpha=1 - CONFIDENCE, method="wilson")
    return pd.DataFrame({
        "factor": factor, "level": grouped.index.astype(str),
        "encounters": grouped["count"].values, "readmitted_30d": grouped["sum"].values,
        "rate_pct": (100 * grouped["sum"] / grouped["count"]).round(2).values,
        "ci_low_pct": (100 * low).round(2).values, "ci_high_pct": (100 * high).round(2).values,
    })


def chi_square_table(df: pd.DataFrame) -> pd.DataFrame:
    """Chi-square test of independence for each descriptive factor."""
    rows = []
    for factor, label in DESCRIPTIVE_FACTORS.items():
        table = pd.crosstab(df[factor], df[TARGET])
        chi2, p_value, dof, _ = chi2_contingency(table)
        n = table.values.sum()
        cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
        rows.append({"factor": label, "chi2": round(chi2, 1), "dof": dof,
                     "p_value": format_p(p_value), "cramers_v": round(cramers_v, 3), "n": n})
    return pd.DataFrame(rows)


ADJUSTED_FORMULA = (
    f"{TARGET} ~ C(age_band, Treatment('60-70')) + C(gender) "
    "+ C(admission_type, Treatment('Emergency')) "
    "+ C(discharge_group, Treatment('Home')) "
    "+ time_in_hospital + number_inpatient + number_emergency + number_outpatient "
    "+ number_diagnoses + num_medications "
    "+ C(A1C_result, Treatment('Not measured')) + C(change, Treatment('No')) "
    "+ C(diag_1_group, Treatment('Circulatory'))"
)


def adjusted_odds_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Multivariable logistic regression ORs with patient-clustered 95% CIs."""
    groups = pd.factorize(df["patient_nbr"])[0]
    model = smf.logit(ADJUSTED_FORMULA, data=df).fit(
        disp=False, maxiter=MLE_MAX_ITER, cov_type="cluster", cov_kwds={"groups": groups})
    if not model.mle_retvals["converged"]:
        raise RuntimeError("Adjusted logistic regression did not converge")
    ci = model.conf_int(alpha=1 - CONFIDENCE)
    table = pd.DataFrame({
        "term": model.params.index,
        "odds_ratio": np.exp(model.params).round(3),
        "ci_low": np.exp(ci[0]).round(3), "ci_high": np.exp(ci[1]).round(3),
        "p_value": model.pvalues.map(format_p),
    })
    return table[table["term"] != "Intercept"].reset_index(drop=True)
