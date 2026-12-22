"""Tests for the readmission prediction + audit pipeline."""
import json, sys
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

@pytest.fixture(scope="module")
def audit():
    return json.loads((ROOT / "merged_audit.json").read_text())

@pytest.fixture(scope="module")
def metrics():
    return pd.read_csv(ROOT / "reports/tables/04_model_metrics.csv")

def test_gbm_auroc(audit):
    assert audit["auroc"] == pytest.approx(0.6693, abs=0.002)

def test_calibration_ece(audit):
    assert audit["ece"] == pytest.approx(0.0055, abs=0.001)

def test_capture_at_20(audit):
    assert audit["capture20"] == pytest.approx(0.38, abs=0.01)

def test_top_decile_lift(audit):
    assert audit["lift10"] == pytest.approx(2.34, abs=0.05)

def test_gbm_beats_logistic(metrics):
    g = metrics[metrics.model.str.contains("Gradient")].iloc[0]
    l = metrics[metrics.model.str.contains("Logistic")].iloc[0]
    assert g.AUROC > l.AUROC

def test_patient_split_disjoint():
    import modeling
    df = pd.DataFrame({"patient_nbr": [1,1,2,3,4,5,6,7,8,9,10,11], "readmit_30d": [0,1,0,1,0,0,1,0,0,1,0,0]})
    train, test = modeling.split_by_patient(df)
    assert set(train.patient_nbr).isdisjoint(test.patient_nbr)

def test_sex_fairness_parity(audit):
    aucs = [v["auc"] for v in audit["fairness"]["gender"]]
    assert max(aucs) - min(aucs) < 0.02

def test_oldest_band_weakness_documented(audit):
    oldest = [v["auc"] for v in audit["fairness"]["age_band"] if "90" in str(v["group"])]
    assert oldest and min(oldest) < 0.65

def test_model_card_exists():
    card = (ROOT / "MODEL_CARD.md").read_text()
    assert "Out of scope" in card and "0.669" in card

def test_pipeline_runs_both_halves():
    """run_all.py must call the descriptive stage as well as the modelling stage."""
    source = (ROOT / "src/run_all.py").read_text()
    assert "describe(clean, summary)" in source
    assert "model(clean, summary)" in source
