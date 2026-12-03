# Readmission Prediction with Calibration & Fairness Audit

[![CI](https://github.com/ECHOPI207/readmission-prediction-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/ECHOPI207/readmission-prediction-audit/actions/workflows/ci.yml)

Who will be readmitted? A patient-level gradient-boosting model audited for calibration, capacity capture and subgroup fairness.

## What it does
Predicts 30-day readmission on the UCI diabetes encounters dataset with a strict patient-level split (no patient appears in both train and test), then audits the model the way a hospital would need before trusting it: calibration error, how many readmissions a fixed follow-up capacity captures, and performance across sex, race and age bands.

> **How this differs from [diabetes-readmission-analytics](https://github.com/ECHOPI207/diabetes-readmission-analytics):** that project answers *what drives* readmission (adjusted odds ratios → a follow-up list). This one answers *who* will be readmitted (a calibrated risk score) and whether the score is fair.

## Key results (executed, held-out patients)
- Gradient boosting **AUROC 0.669** (95% CI 0.656–0.684), AUPRC 0.224, Brier 0.094; logistic baseline AUROC 0.658.
- Calibration: **ECE 0.0055** (equal-count bins).
- Capacity: the top-20% risk list captures **38.0%** of readmissions (precision 21.0%); top-decile lift **2.34×**.
- Fairness: sex AUC 0.671 (F) / 0.667 (M); race AUC 0.62–0.75; discrimination weakens in the oldest bands (90–100: 0.600) — stated plainly in `MODEL_CARD.md`.
- Strongest predictor: number of prior inpatient stays (permutation importance 0.070, ~10× the next feature).

## Reproduce
```bash
pip install -r requirements.txt
python src/download_data.py   # UCI diabetes dataset -> data/
python src/run_all.py         # cleaning, models, metrics, figures
python src/audit.py           # calibration / capacity / fairness audit -> merged_audit.json
```

## Layout
- `src/modeling.py` — patient-level split, pipelines, bootstrap CIs, permutation importance
- `src/audit.py` — ECE, capture@capacity, lift, subgroup fairness (runs on the in-memory cleaned frame so numbers match exactly)
- `MODEL_CARD.md` — intended use, limits, fairness findings

---

**Author:** Mohamed Mostafa Mohamed — Health & Biomedical Informatics
**Portfolio:** https://echopi207.github.io/biomedical-informatics-portfolio/

## Shared cohort layer

`src/cleaning.py`, `src/config.py`, `src/data_quality.py` and `src/download_data.py` are intentionally identical to the companion analytics repository: both projects analyse the same audited 99,340-encounter cohort. Everything analytical differs — this repository contains modelling (`src/modeling.py`) and the calibration/fairness audit (`src/audit.py`) only; adjusted association statistics live in [diabetes-readmission-analytics](https://github.com/ECHOPI207/diabetes-readmission-analytics).
