# Model Card — 30-Day Readmission Prediction

## Model details
- **Models:** Histogram gradient boosting (primary) and logistic regression (explainable baseline), scikit-learn pipelines.
- **Task:** Estimate the probability that a diabetes inpatient encounter is followed by readmission within 30 days, to prioritize discharge follow-up capacity.
- **Training data:** UCI Diabetes 130-US Hospitals (1999–2008), cleaned with the audited cohort rules in `src/cleaning.py` (expired/hospice discharges excluded; 99,340 eligible encounters).
- **Evaluation:** Patient-level GroupShuffleSplit — no patient appears in both train and test (asserted in code). Bootstrap confidence intervals resample patients, not encounters.
- **Version:** 1.0 (December 2026). Audit layer: `src/audit.py` → `merged_audit.json`.

## Performance (held-out patients)
| Metric | Gradient boosting | Logistic regression |
|---|---|---|
| AUROC | 0.669 (95% CI 0.656–0.684) | 0.658 |
| AUPRC | 0.224 | — |
| Brier score | 0.0939 | — |
| Calibration (ECE, equal-count bins) | 0.0055 | — |
| Capture @ top-20% list | 38.0% of readmissions | — |
| Precision @ top-20% | 21.0% | — |
| Top-decile lift | 2.34× base rate | — |

## Fairness audit (test set)
- **Sex:** AUC F 0.671 / M 0.667; flag rates 20.5% / 19.5% — near parity.
- **Race:** AUC 0.62–0.75. Hispanic 0.753 (n=447, wide CI). **Unknown race 0.622 with a 9.2% flag rate — a data-quality weak spot to fix at registration.**
- **Age:** discrimination weakens in the oldest bands — 80–90 AUC 0.625; **90–100 AUC 0.600. Monitor separately in any deployment.**

## Intended use
- Prioritizing a discharge follow-up worklist (e.g., the top-20% risk list) under human clinical oversight.
- Capacity planning for follow-up programs (calibration supports workload estimates).

## Out of scope / non-uses
- Denying discharge support, follow-up, or care to any patient.
- Individual-level certainty claims — AUROC 0.669 supports prioritization, not prognosis for a named patient.
- Deployment without local recalibration: the training era (1999–2008, ICD-9) does not match a current hospital's case mix or coding.
- Condition-specific pathways (e.g., sepsis readmission) — out of scope by design.

## Limitations
- Modest discrimination; most signal is prior utilization history (permutation importance: number_inpatient 0.070, ~10× the next feature).
- Small subgroups (Hispanic n=447; Unknown n=470) have wide uncertainty; subgroup AUCs are audit signals, not precise estimates.
- Repeat encounters are handled by patient-level splitting and patient bootstrap; residual within-patient correlation in features remains possible.

## Reproduction
`python src/download_data.py` → `python src/run_all.py` → `python src/audit.py`. The audit reproduces AUROC 0.6692667, ECE 0.0055266, capture@20% 0.3798 and lift 2.3366 exactly.
