"""
neorisk_core.py

Shared building blocks for the NeoRisk Nigeria experiments.

    data        load_data(), feature_lists()
    splits      temporal_split(), pooled_split(), tuning_folds()
    pipeline    build_pipeline()   imputation -> ordinal codes -> (SMOTE-NC) -> one-hot -> model
    metrics     evaluate()         survey-weighted AUC-PR, ROC-AUC, top-5% capture, Brier
    uncertainty design_bootstrap() resamples PSUs within strata, so intervals respect the survey design

Design decisions to state in 3.4 and 3.5
    - Models are trained unweighted. Survey weights are used only for evaluation and tuning scores.
    - SMOTE-NC is applied inside each training fold only, never to validation or test data.
    - Mothers are never split across folds (grouping on mother_id).
    - The preprocessing travels inside the pipeline, which is what keeps training and
      inference identical in the deployed app (section 3.8.4).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 42
SMOTE_RATIO = 0.25  # minority becomes 25% of the majority class after resampling

# Short names for groups of features, used by --drop
FEATURE_GROUPS = {
    "empowerment": ["has_say_own_health", "has_say_large_purchases",
                    "has_say_family_visits", "justify_count"],
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(processed_dir="data/processed", featureset="main", subset="all",
              exclude_waves=(), drop=(), sample_frac=1.0):
    """Return df, numeric columns, categorical columns."""
    processed_dir = Path(processed_dir)
    sets = json.loads((processed_dir / "feature_sets.json").read_text())
    parquet = processed_dir / "neorisk_pooled.parquet"
    df = pd.read_parquet(parquet) if parquet.exists() else pd.read_csv(processed_dir / "neorisk_pooled.csv")

    if subset == "last_birth_anc":
        df = df[(df["is_last_birth"] == 1) & df["anc_visits"].notna()]
    elif subset != "all":
        raise ValueError(f"Unknown subset: {subset}")
    if 2024 in exclude_waves:
        raise ValueError("2024 is the test wave and cannot be excluded.")
    if exclude_waves:
        df = df[~df["wave"].isin(exclude_waves)]
    if sample_frac < 1.0:  # smoke tests only. Samples whole mothers.
        mothers = df["mother_id"].drop_duplicates().sample(frac=sample_frac, random_state=SEED)
        df = df[df["mother_id"].isin(mothers)]

    columns = list(sets[featureset])
    dropped = set()
    for name in drop:
        dropped.update(FEATURE_GROUPS.get(name, [name]))
    columns = [c for c in columns if c not in dropped]

    numeric_all = set(sets["numeric"]) | {"anc_visits"}
    numeric = [c for c in columns if c in numeric_all]
    categorical = [c for c in columns if c not in numeric_all]

    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not in the dataset: {missing}")
    return df.reset_index(drop=True), numeric, categorical


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def temporal_split(df):
    """Primary evaluation. Train on every wave before 2024, test on 2024."""
    train = np.flatnonzero(df["wave"].to_numpy() < 2024)
    test = np.flatnonzero(df["wave"].to_numpy() == 2024)
    return train, test


def pooled_split(df, test_size_folds=5):
    """Secondary 'upper-bound diagnostic'. Random 80/20 split of the pooled waves,
    stratified on the outcome and grouped by mother."""
    cv = StratifiedGroupKFold(n_splits=test_size_folds, shuffle=True, random_state=SEED)
    train, test = next(cv.split(df, df["neonatal_death"], df["mother_id"]))
    return train, test


def tuning_folds(y, groups, n_splits):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    return list(cv.split(np.zeros(len(y)), y, groups))


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def _as_str(X):
    """Categorical values as text, with a 'missing' level. Handles NaN and None at inference."""
    X = pd.DataFrame(X)
    return X.astype(object).where(X.notna(), "missing").astype(str).to_numpy()


def make_model(name, imbalance, params, pos_rate, n_estimators_rf=300):
    use_weights = imbalance == "class_weight"
    if name == "lr":
        return LogisticRegression(max_iter=3000, class_weight="balanced" if use_weights else None, **params)
    if name == "rf":
        return RandomForestClassifier(n_estimators=n_estimators_rf, n_jobs=-1, random_state=SEED,
                                      class_weight="balanced_subsample" if use_weights else None, **params)
    if name == "xgb":
        spw = (1 - pos_rate) / pos_rate if use_weights else 1.0
        return XGBClassifier(tree_method="hist", eval_metric="aucpr", n_jobs=-1, random_state=SEED,
                             scale_pos_weight=spw, verbosity=0, **params)
    if name == "lgbm":
        return LGBMClassifier(n_jobs=-1, random_state=SEED, verbose=-1, subsample_freq=1,
                              class_weight="balanced" if use_weights else None, **params)
    raise ValueError(f"Unknown model: {name}")


def build_pipeline(model_name, imbalance, numeric, categorical, params, pos_rate, n_estimators_rf=300):
    """Stage A imputes and encodes. Optional SMOTE-NC. Stage B scales and one-hot encodes. Then the model."""
    n_num, n_cat = len(numeric), len(categorical)

    stage_a = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), numeric),
            ("cat", Pipeline([
                ("as_str", FunctionTransformer(_as_str)),
                ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ]), categorical),
        ],
        sparse_threshold=0,
    )

    steps = [("prep_a", stage_a)]
    if imbalance == "smote":
        steps.append(("smote", SMOTENC(categorical_features=list(range(n_num, n_num + n_cat)),
                                       sampling_strategy=SMOTE_RATIO, k_neighbors=5, random_state=SEED)))

    scale = StandardScaler() if model_name == "lr" else "passthrough"
    stage_b = ColumnTransformer([
        ("num", scale, list(range(n_num))),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(range(n_num, n_num + n_cat))),
    ])
    steps.append(("prep_b", stage_b))
    steps.append(("model", make_model(model_name, imbalance, params, pos_rate, n_estimators_rf)))
    return ImbPipeline(steps)


# ---------------------------------------------------------------------------
# Metrics. All use survey weights.
# ---------------------------------------------------------------------------
def top_capture(y, p, w, fraction=0.05):
    """Share of (weighted) deaths found in the highest-risk 5% of the (weighted) population."""
    order = np.argsort(-p, kind="mergesort")
    cum = np.cumsum(w[order])
    top = cum <= cum[-1] * fraction
    total = (w * y).sum()
    return float((w[order] * y[order])[top].sum() / total) if total > 0 else np.nan


def evaluate(y, p, w):
    prevalence = float((w * y).sum() / w.sum())
    return {
        "prevalence": prevalence,
        "auprc": float(average_precision_score(y, p, sample_weight=w)),
        "roc_auc": float(roc_auc_score(y, p, sample_weight=w)),
        "top5_capture": top_capture(y, p, w),
        "brier": float(brier_score_loss(y, p, sample_weight=w)),
        "calibration_ratio": float((w * p).sum() / (w * y).sum()),  # 1.0 is perfect
    }


def calibration_table(y, p, w, bins=10):
    """Weighted calibration by decile of predicted risk."""
    order = np.argsort(p, kind="mergesort")
    cum = np.cumsum(w[order]) / w.sum()
    bucket = np.minimum((cum * bins).astype(int), bins - 1)
    rows = []
    for b in range(bins):
        idx = order[bucket == b]
        if len(idx):
            ww = w[idx]
            rows.append({"decile": b + 1, "n": len(idx),
                         "mean_predicted": float((ww * p[idx]).sum() / ww.sum()),
                         "observed": float((ww * y[idx]).sum() / ww.sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Design-aware bootstrap
# ---------------------------------------------------------------------------
def design_bootstrap(psu, strata, n_boot, seed=SEED):
    """Yield row-index arrays from resampling PSUs with replacement inside each stratum.
    A stratum with a single PSU cannot be resampled and is kept as it is."""
    frame = pd.DataFrame({"psu": psu, "strata": strata, "i": np.arange(len(psu))})
    by_stratum = [[g["i"].to_numpy() for _, g in sub.groupby("psu")] for _, sub in frame.groupby("strata")]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        parts = []
        for clusters in by_stratum:
            k = len(clusters)
            if k == 1:
                parts.append(clusters[0])
            else:
                parts.extend(clusters[j] for j in rng.integers(0, k, size=k))
        yield np.concatenate(parts)


def bootstrap_metrics(y, w, psu, strata, predictions, n_boot):
    """predictions: dict name -> probability array. Returns dict name -> DataFrame of replicate metrics.
    Every model is scored on the same resampled rows, so differences between models are paired."""
    out = {name: [] for name in predictions}
    for idx in design_bootstrap(psu, strata, n_boot):
        yb, wb = y[idx], w[idx]
        if yb.sum() == 0:
            continue
        for name, p in predictions.items():
            out[name].append(evaluate(yb, p[idx], wb))
    return {name: pd.DataFrame(rows) for name, rows in out.items()}


def interval(series, level=0.95):
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return float(series.quantile(lo)), float(series.quantile(hi))
