"""Patient-grouped train/test split, two models, and honest evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (BOOTSTRAP_ROUNDS, CV_FOLDS, FLAG_SHARE, PERMUTATION_REPEATS,
                    RANDOM_SEED, TARGET, TEST_SIZE)

NUMERIC_FEATURES = ["time_in_hospital", "num_lab_procedures", "num_procedures",
                    "num_medications", "number_outpatient", "number_emergency",
                    "number_inpatient", "number_diagnoses", "n_diabetes_meds",
                    "n_dose_changes"]
CATEGORICAL_FEATURES = ["race", "gender", "age_band", "admission_type", "discharge_group",
                        "admission_source", "specialty_group", "diag_1_group",
                        "diag_2_group", "diag_3_group", "A1C_result", "max_glu_result",
                        "change", "diabetesMed", "insulin", "metformin"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
MIN_CATEGORY_COUNT = 20     # rarer levels are pooled as "infrequent"
LOGREG_MAX_ITER = 2000
HGB_PARAMS = {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 31,
              "l2_regularization": 1.0, "early_stopping": True}


def split_by_patient(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out 20% of *patients* so no patient appears in both sets."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_SEED)
    train_idx, test_idx = next(splitter.split(df, groups=df["patient_nbr"]))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def _preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric = StandardScaler() if scale_numeric else "passthrough"
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist",
                           min_frequency=MIN_CATEGORY_COUNT, sparse_output=False)
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES),
                              ("cat", onehot, CATEGORICAL_FEATURES)])


def build_models() -> dict[str, Pipeline]:
    """Explainable baseline plus one tree-based comparison model."""
    return {
        "Logistic regression": Pipeline([
            ("prep", _preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(max_iter=LOGREG_MAX_ITER)),
        ]),
        "Gradient boosting": Pipeline([
            ("prep", _preprocessor(scale_numeric=False)),
            ("model", HistGradientBoostingClassifier(random_state=RANDOM_SEED, **HGB_PARAMS)),
        ]),
    }


def capacity_threshold(model: Pipeline, train: pd.DataFrame) -> float:
    """Score cut-off that flags FLAG_SHARE of training discharges (out-of-fold)."""
    oof = cross_val_predict(model, train[FEATURES], train[TARGET],
                            groups=train["patient_nbr"], cv=GroupKFold(n_splits=CV_FOLDS),
                            method="predict_proba")[:, 1]
    return float(np.quantile(oof, 1 - FLAG_SHARE))


def point_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    """Ranking, calibration and threshold metrics for one model."""
    flag = p >= threshold
    return {
        "AUROC": roc_auc_score(y, p),
        "AUPRC": average_precision_score(y, p),
        "Brier": brier_score_loss(y, p),
        "threshold": threshold,
        "share_flagged": flag.mean(),
        "recall_at_threshold": recall_score(y, flag),
        "precision_at_threshold": precision_score(y, flag),
        "accuracy_at_threshold": accuracy_score(y, flag),
    }


def bootstrap_ci(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> dict:
    """Patient-level bootstrap 95% CIs for AUROC and AUPRC."""
    rng = np.random.default_rng(RANDOM_SEED)
    unique = np.unique(groups)
    index_by_group = pd.Series(np.arange(len(groups))).groupby(groups).apply(np.array)
    aurocs, auprcs = [], []
    for _ in range(BOOTSTRAP_ROUNDS):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate(index_by_group.loc[sampled].values)
        aurocs.append(roc_auc_score(y[idx], p[idx]))
        auprcs.append(average_precision_score(y[idx], p[idx]))
    return {"AUROC_ci": np.percentile(aurocs, [2.5, 97.5]).tolist(),
            "AUPRC_ci": np.percentile(auprcs, [2.5, 97.5]).tolist()}


def logistic_coefficients(model: Pipeline, top_n: int = 12) -> pd.DataFrame:
    """Largest absolute LR coefficients as odds ratios (per 1 SD for numerics)."""
    names = model.named_steps["prep"].get_feature_names_out()
    coefs = model.named_steps["model"].coef_.ravel()
    table = pd.DataFrame({"feature": names, "coefficient": coefs,
                          "odds_ratio": np.exp(coefs)})
    table["feature"] = table["feature"].str.replace(r"^(num|cat)__", "", regex=True)
    return table.reindex(table["coefficient"].abs().sort_values(ascending=False).index).head(top_n)


def permutation_table(model: Pipeline, test: pd.DataFrame) -> pd.DataFrame:
    """Drop in test AUPRC when each raw input column is shuffled."""
    result = permutation_importance(model, test[FEATURES], test[TARGET],
                                    scoring="average_precision", n_repeats=PERMUTATION_REPEATS,
                                    random_state=RANDOM_SEED, n_jobs=-1)
    return (pd.DataFrame({"feature": FEATURES, "auprc_drop_mean": result.importances_mean,
                          "auprc_drop_sd": result.importances_std})
            .sort_values("auprc_drop_mean", ascending=False).reset_index(drop=True))
