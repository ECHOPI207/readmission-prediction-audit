"""Calibration, capacity and fairness audit of the readmission model.

Runs on the exact in-memory cleaned frame and patient-level split used by
run_all.py, so every number here is computed on the model's own test
predictions (reading a CSV round-trip changes dtypes and shifts results).
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import TARGET
from modeling import FEATURES, build_models, split_by_patient
from run_all import audit_and_clean


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-count (quantile) bins."""
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0] -= 1e-9
    total = 0.0
    for i in range(bins):
        m = (p > edges[i]) & (p <= edges[i + 1])
        if m.sum():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def fairness(test: pd.DataFrame, y: np.ndarray, p: np.ndarray, col: str, thr: float) -> list:
    out = []
    frame = test.assign(_y=y, _p=p)
    for group, g in frame.groupby(col, dropna=False):
        if g["_y"].nunique() < 2 or len(g) < 30:
            continue
        out.append({
            "group": str(group).strip("[]()"), "n": int(len(g)),
            "prevalence": round(float(g["_y"].mean()), 4),
            "auc": round(float(roc_auc_score(g["_y"], g["_p"])), 4),
            "flag_rate_top20": round(float((g["_p"] >= thr).mean()), 4),
        })
    return out


def main() -> None:
    clean, _ = audit_and_clean()
    train, test = split_by_patient(clean)
    model = build_models()["Gradient boosting"]
    model.fit(train[FEATURES], train[TARGET])
    p = model.predict_proba(test[FEATURES])[:, 1]
    y = test[TARGET].to_numpy()

    order = np.argsort(-p)
    flagged = np.zeros(len(p), dtype=bool); flagged[order[: int(0.20 * len(p))]] = True
    top10 = np.zeros(len(p), dtype=bool); top10[order[: int(0.10 * len(p))]] = True
    thr20 = float(np.quantile(p, 0.80))  # fairness flags use the threshold set
    result = {
        "auroc": float(roc_auc_score(y, p)),
        "ece": ece(y, p),
        "capture20": float(y[flagged].sum() / y.sum()),
        "precision20": float(y[flagged].mean()),
        "lift10": float(y[top10].mean() / y.mean()),
        "fairness": {
            "gender": fairness(test, y, p, "gender", thr20),
            "race": fairness(test, y, p, "race", thr20),
            "age_band": fairness(test, y, p, "age", thr20),
        },
    }
    with open("merged_audit.json", "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: result[k] for k in ("auroc", "ece", "capture20", "precision20", "lift10")}, indent=1))


if __name__ == "__main__":
    main()
