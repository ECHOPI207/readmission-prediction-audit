# Readmission: Drivers, Prediction, and a Calibration & Fairness Audit

[![CI](https://github.com/ECHOPI207/readmission-prediction-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/ECHOPI207/readmission-prediction-audit/actions/workflows/ci.yml)

Two questions about 30-day readmission on one audited cohort: what is associated with it, and who is likely to have it.

## What it does
Builds one cohort from the UCI diabetes encounters dataset with explicit exclusions, then analyses it twice. The association half reports readmission rates by prior utilisation and discharge destination, chi-square tests and a multivariable logistic model with patient-clustered standard errors. The prediction half trains a gradient-boosting model with a strict patient-level split (no patient appears in both train and test) and audits it the way a hospital would need before trusting it: calibration error, how many readmissions a fixed follow-up capacity captures, and performance across sex, race and age bands.

Association here is not claimed as causation, and the two halves do not use the same population. Rates and chi-square tests use the first eligible encounter per patient, because the test assumes independent observations. The adjusted odds ratios use all encounters with patient-clustered standard errors. A rate from one and an odds ratio from the other should not be read as the same quantity.

## Key results (executed)

### Cohort
- 101,766 encounters → **99,340 eligible** after excluding expired and hospice discharges and three Unknown/Invalid gender rows; 69,987 patients.
- 30-day readmission **11.39%** across all eligible encounters; **8.98%** on first encounters only.

### Association (adjusted, all encounters, patient-clustered CIs)
- Each prior inpatient stay: **OR 1.31 (1.30–1.33)**.
- Discharge destination versus home: transfer to hospital/rehab **OR 2.67 (2.47–2.88)**, SNF/LTC 1.46, left against medical advice 1.46, home with home health 1.21.
- Age 70–100 is not different from 60–70 after adjustment.

### Rates (first encounter per patient)
- Readmission rises with prior inpatient stays, from 8.1% at none to 29.3% at four or more. This gradient is a raw rate, not the adjusted odds ratio above.

### Prediction (held-out patients)
- Gradient boosting **AUROC 0.669** (95% CI 0.656–0.684), AUPRC 0.224, Brier 0.094; logistic baseline AUROC 0.658.
- Calibration: **ECE 0.0055** (equal-count bins).
- Capacity: the top-20% risk list captures **38.0%** of readmissions (precision 21.0%); top-decile lift **2.34×**.
- Fairness: sex AUC 0.671 (F) / 0.667 (M); race AUC 0.62–0.75; discrimination weakens in the oldest bands (90–100: 0.600) — stated plainly in `MODEL_CARD.md`.
- Strongest predictor: number of prior inpatient stays (permutation importance 0.070, about ten times the next feature).

Data are US 1999–2008 with ICD-9 coding, never relabelled as ICD-10. Limits are stated in the case study and in `MODEL_CARD.md`.

## Reproduce
```bash
pip install -r requirements.txt
python src/download_data.py   # UCI diabetes dataset -> data/
python src/run_all.py         # cohort, rates, adjusted model, prediction models, figures
python src/audit.py           # calibration / capacity / fairness audit -> merged_audit.json
```

## Layout
- `src/cleaning.py`, `src/data_quality.py`, `src/config.py`, `src/download_data.py` — the cohort layer, built once and used by both halves
- `src/statistics_tests.py` — rate tables, chi-square tests, adjusted odds ratios
- `src/modeling.py` — patient-level split, pipelines, bootstrap CIs, permutation importance
- `src/audit.py` — ECE, capture@capacity, lift, subgroup fairness (runs on the in-memory cleaned frame so numbers match exactly)
- `MODEL_CARD.md` — intended use, limits, fairness findings

## History
The association half of this project lived in a separate repository, `diabetes-readmission-analytics`, which was split off from this one in December 2026. Both copies carried a byte-identical cohort layer, so every fix to it had to be made twice. The two halves were folded back together here.

---

**Author:** Mohamed Mostafa Mohamed — Health & Biomedical Informatics
**Portfolio:** https://echopi207.github.io/biomedical-informatics-portfolio/
