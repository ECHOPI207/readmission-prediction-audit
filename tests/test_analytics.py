"""Tests for the association half: cohort, rates and adjusted odds ratios."""
import json, sys
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

@pytest.fixture(scope="module")
def results():
    return json.loads((ROOT / "reports/results.json").read_text())

def test_cohort_size(results):
    assert results["eligible_encounters"] == 99340

def test_raw_cohort(results):
    assert results["raw_encounters"] == 101766

def test_readmission_rate(results):
    assert results["readmit_30d_rate_pct"] == pytest.approx(11.39, abs=0.05)

def test_first_encounter_rate(results):
    assert results["first_encounter_rate_pct"] == pytest.approx(8.98, abs=0.05)

def test_cohort_flow_arithmetic():
    flow = pd.read_csv(ROOT / "reports/tables/02_cohort_flow.csv")
    assert (flow.rows_before - flow.rows_removed == flow.rows_after).all()
    assert flow.rows_after.iloc[-1] == 99340

def test_prior_inpatient_or():
    ors = pd.read_csv(ROOT / "reports/tables/03_adjusted_odds_ratios.csv")
    row = ors[ors.term == "number_inpatient"].iloc[0]
    assert row.odds_ratio == pytest.approx(1.31, abs=0.02)
    assert row.ci_low > 1.0

def test_transfer_or():
    ors = pd.read_csv(ROOT / "reports/tables/03_adjusted_odds_ratios.csv")
    row = ors[ors.term.str.contains("Transfer", case=False)].iloc[0]
    assert row.odds_ratio == pytest.approx(2.67, abs=0.05)

def test_rate_gradient_monotone():
    rates = pd.read_csv(ROOT / "reports/tables/03_rates_first_encounter.csv")
    sub = rates[rates.factor == "prior_inpatient_band"].sort_values("level")
    assert sub.rate_pct.is_monotonic_increasing

def test_both_halves_present():
    """The two halves were folded back together; neither may go missing again."""
    for module in ("statistics_tests.py", "modeling.py", "audit.py"):
        assert (ROOT / "src" / module).exists(), module

def test_icd9_not_relabelled():
    g = pd.read_csv(ROOT / "reports/tables/02_icd9_grouping.csv")
    assert not g.astype(str).apply(lambda c: c.str.contains("ICD-10|ICD10", case=False)).any().any()
