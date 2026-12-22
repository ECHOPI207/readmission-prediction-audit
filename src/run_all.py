"""One-command pipeline: audit -> clean -> descriptive statistics -> models -> figures.

Both halves of the analysis live here. The cohort is built once and then used twice:
rates, chi-square tests and adjusted odds ratios on one side, the prediction models and
their audit on the other.

Usage (from the project folder):  python src/run_all.py
All numbers quoted in the README come from files this script writes to reports/.
"""

from __future__ import annotations

import json

import pandas as pd

import cleaning
import data_quality
import figures
import modeling
import statistics_tests as stats
from config import CLEAN_FILE, PROCESSED_DIR, RAW_FILE, REPORTS_DIR, TABLES_DIR, TARGET

RATE_FIGURES = {
    "age_band": ("Readmission rises with age, peaking in the 80-90 band", "Age band (years)",
                 "rate_by_age.png"),
    "los_band": ("Readmission rises with length of stay up to 7-9 days", "Length of stay (days)",
                 "rate_by_los.png"),
    "prior_inpatient_band": ("Prior inpatient visits are the clearest risk signal",
                             "Inpatient visits in the year before admission",
                             "rate_by_prior_inpatient.png"),
}



def save(table: pd.DataFrame, name: str) -> None:
    """Write a table to reports/tables as CSV."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / name, index=False)


def audit_and_clean() -> tuple[pd.DataFrame, dict]:
    """Run the pre-cleaning audit, then exclusions and feature derivation."""
    if not RAW_FILE.exists():
        raise FileNotFoundError("Run `python src/download_data.py` first.")
    raw = data_quality.load_raw()
    save(data_quality.column_audit(raw), "01_data_quality_columns.csv")
    save(data_quality.dataset_audit(raw), "01_data_quality_dataset.csv")

    eligible, cohort_log = cleaning.apply_exclusions(raw)
    eligible, column_log = cleaning.drop_columns(eligible)
    clean = cleaning.derive_features(eligible)
    save(cohort_log, "02_cohort_flow.csv")
    save(column_log, "02_column_decisions.csv")
    save(cleaning.icd9_mapping_table(), "02_icd9_grouping.csv")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(CLEAN_FILE, index=False)
    summary = {"raw_encounters": len(raw), "raw_patients": int(raw["patient_nbr"].nunique()),
               "eligible_encounters": len(clean),
               "eligible_patients": int(clean["patient_nbr"].nunique()),
               "readmit_30d_rate_pct": round(100 * clean[TARGET].mean(), 2)}
    return clean, summary



def describe(clean: pd.DataFrame, summary: dict) -> None:
    """Rates, chi-square tests, adjusted odds ratios and rate figures.

    Rates and chi-square use the first eligible encounter per patient, because the test
    assumes independent observations. The adjusted model uses all encounters with
    patient-clustered standard errors, so the two are not interchangeable.
    """
    first = stats.first_encounter_per_patient(clean)
    summary["first_encounter_rate_pct"] = round(100 * first[TARGET].mean(), 2)
    rates = pd.concat([stats.rate_table(first, f) for f in stats.DESCRIPTIVE_FACTORS])
    save(rates, "03_rates_first_encounter.csv")
    save(stats.chi_square_table(first), "03_chi_square_first_encounter.csv")
    save(stats.adjusted_odds_ratios(clean), "03_adjusted_odds_ratios.csv")
    for factor, (title, xlabel, fname) in RATE_FIGURES.items():
        figures.rate_bar(rates[rates["factor"] == factor], summary["first_encounter_rate_pct"],
                         title, xlabel, fname)


def model(clean: pd.DataFrame, summary: dict) -> None:
    """Train, evaluate, explain and plot both models on held-out patients."""
    train, test = modeling.split_by_patient(clean)
    assert set(train["patient_nbr"]).isdisjoint(test["patient_nbr"]), "patient leakage"
    y_test = test[TARGET].to_numpy()
    summary.update({"train_encounters": len(train), "test_encounters": len(test),
                    "train_patients": int(train["patient_nbr"].nunique()),
                    "test_patients": int(test["patient_nbr"].nunique()),
                    "test_prevalence_pct": round(100 * y_test.mean(), 2),
                    "accuracy_if_predict_all_no_pct": round(100 * (1 - y_test.mean()), 2)})

    rows, preds = [], {}
    for name, pipe in modeling.build_models().items():
        threshold = modeling.capacity_threshold(pipe, train)
        pipe.fit(train[modeling.FEATURES], train[TARGET])
        p = pipe.predict_proba(test[modeling.FEATURES])[:, 1]
        preds[name] = p
        metrics = modeling.point_metrics(y_test, p, threshold)
        metrics.update(modeling.bootstrap_ci(y_test, p, test["patient_nbr"].to_numpy()))
        rows.append({"model": name, **metrics})
        if name == "Logistic regression":
            save(modeling.logistic_coefficients(pipe), "04_logreg_top_coefficients.csv")
        save(modeling.permutation_table(pipe, test),
             f"04_permutation_importance_{name.split()[0].lower()}.csv")

    metrics_table = pd.DataFrame(rows)
    save(metrics_table.round(4), "04_model_metrics.csv")
    summary["models"] = json.loads(metrics_table.round(4).to_json(orient="records"))
    figures.roc_pr_curves(y_test, preds, y_test.mean())
    figures.calibration_plot(y_test, preds)


def main() -> None:
    """Run every stage and write reports/results.json."""
    clean, summary = audit_and_clean()
    describe(clean, summary)
    model(clean, summary)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
