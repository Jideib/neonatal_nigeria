# run_journal_analyses.py
"""
Generates final journal artifacts:
  1. Tiered predictor ablation on 2024 prospective test set
  2. Regional & Urban/Rural Equity Audit on 2024 test set
  3. Fixes missing RANDOM_FOREST / none calibration curve (Figure 4.3)
  4. ANC 4+ Counterfactual Mortality Reduction Simulation (2024 last births)
"""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROC = Path("data/processed")
DOCS = Path("data/docs")
FIGS = Path("figures")
MODELS = Path("models")
DOCS.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

pooled = pd.read_parquet(PROC / "neorisk_pooled.parquet")
ext = pd.read_parquet(PROC / "neorisk_continuum_extension.parquet")
ext_cols = [c for c in ext.columns if c not in pooled.columns]
df = pd.concat([pooled, ext[ext_cols]], axis=1)

# 1. Auto-detect exact core predictor columns from neorisk_rf_pipeline.joblib
META_COLS = {
    "wave", "mother_id", "bidx", "is_last_birth", "neonatal_death",
    "weight_norm", "v005", "v008", "v021", "v022", "v023", "v024",
    "b3", "b5", "b6", "months_since_birth", "anc_visits", "anc_4plus", "anc_8plus"
}

prod_rf = joblib.load(MODELS / "neorisk_rf_pipeline.joblib")
if hasattr(prod_rf, "feature_names_in_"):
    core_feats = list(prod_rf.feature_names_in_)
else:
    core_feats = [c for c in pooled.columns if c not in META_COLS]

# Pandas 3.0 compatible numeric vs categorical split
BASE_NUM = [c for c in core_feats if pd.api.types.is_numeric_dtype(df[c])]
BASE_CAT = [c for c in core_feats if c not in BASE_NUM]

for c in BASE_CAT:
    df[c] = df[c].fillna("missing").astype(str)

print(f"Detected {len(core_feats)} core features ({len(BASE_CAT)} cat, {len(BASE_NUM)} num)")
print("Categorical:", BASE_CAT)
print("Numeric:", BASE_NUM, "\n")


def make_preprocessor(cats, nums):
    return ColumnTransformer([
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cats),
        ("num", SimpleImputer(strategy="median"), nums),
    ])


TIER_SETS = {
    f"Tier 1: Pre-Delivery Core ({len(core_feats)} vars)": (BASE_CAT, BASE_NUM),
    f"Tier 2: + Birth Size & Weighed ({len(core_feats) + 2} vars)": (
        BASE_CAT,
        BASE_NUM + ["small_birth_size_binary", "weighed_at_birth"],
    ),
    f"Tier 3: + Intrapartum & Barriers ({len(core_feats) + 6} vars)": (
        BASE_CAT,
        BASE_NUM + [
            "small_birth_size_binary",
            "weighed_at_birth",
            "facility_delivery",
            "skilled_birth_attendant",
            "barrier_money",
            "barrier_distance",
        ],
    ),
}

train_mask = df["wave"] < 2024
test_mask = df["wave"] == 2024
y_train = df.loc[train_mask, "neonatal_death"].values
y_test = df.loc[test_mask, "neonatal_death"].values
w_train = df.loc[train_mask, "weight_norm"].values
w_test = df.loc[test_mask, "weight_norm"].values

# 2. Tiered Feature Ablation on 2024 Prospective Test Set
ablation_rows = []
for tier_name, (cats, nums) in TIER_SETS.items():
    rf = Pipeline([
        ("prep", make_preprocessor(cats, nums)),
        ("clf", RandomForestClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=30,
            random_state=42,
            n_jobs=-1,
        )),
    ])
    rf.fit(df.loc[train_mask, cats + nums], y_train, clf__sample_weight=w_train)
    probs = rf.predict_proba(df.loc[test_mask, cats + nums])[:, 1]
    ablation_rows.append({
        "Feature_Tier": tier_name,
        "ROC_AUC_2024": round(roc_auc_score(y_test, probs, sample_weight=w_test), 4),
        "PR_AUC_2024": round(average_precision_score(y_test, probs, sample_weight=w_test), 4),
        "Brier_2024": round(brier_score_loss(y_test, probs, sample_weight=w_test), 4),
    })

ablation_df = pd.DataFrame(ablation_rows)
ablation_df.to_csv(DOCS / "tiered_feature_ablation_2024.csv", index=False)
print("1. Tiered Feature Ablation (2024 Test Set)\n", ablation_df.to_string(index=False))

# 3. Regional & Urban/Rural Equity Audit on 2024 Test Set
test_df = df.loc[test_mask].copy()
test_df["pred_prob"] = prod_rf.predict_proba(test_df[core_feats])[:, 1]

eq_rows = []
for grp_col in ["region", "residence"]:
    for val, sub in test_df.groupby(grp_col):
        eq_rows.append({
            "Subgroup_Type": grp_col,
            "Subgroup": val,
            "N_2024": len(sub),
            "Obs_NMR": round(1000 * np.average(sub["neonatal_death"], weights=sub["weight_norm"]), 2),
            "ROC_AUC": round(roc_auc_score(sub["neonatal_death"], sub["pred_prob"], sample_weight=sub["weight_norm"]), 4),
            "PR_AUC": round(average_precision_score(sub["neonatal_death"], sub["pred_prob"], sample_weight=sub["weight_norm"]), 4),
        })
eq_df = pd.DataFrame(eq_rows)
eq_df.to_csv(DOCS / "regional_equity_audit_2024.csv", index=False)
print("\n2. Regional & Residence Equity Audit (2024 Test Set)\n", eq_df.to_string(index=False))


# 4. Generate Fixed Figure 4.3: Survey-Weighted Decile Calibration (RANDOM_FOREST / none)
def weighted_decile_calibration(y_true, y_prob, weights, n_bins=10):
    order = np.argsort(y_prob)
    y_t, y_p, w = y_true[order], y_prob[order], weights[order]
    cum_w = np.cumsum(w) / np.sum(w)
    bins = np.searchsorted(np.linspace(0, 1, n_bins + 1)[1:-1], cum_w)
    mean_pred, obs_rate = [], []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            mean_pred.append(np.average(y_p[m], weights=w[m]))
            obs_rate.append(np.average(y_t[m], weights=w[m]))
    return np.array(mean_pred), np.array(obs_rate)


rf_pred_bins, rf_obs_bins = weighted_decile_calibration(y_test, test_df["pred_prob"].values, w_test)
cal_df = pd.DataFrame({
    "decile": range(1, len(rf_pred_bins) + 1),
    "mean_predicted_risk": rf_pred_bins,
    "observed_risk_weighted": rf_obs_bins,
})
cal_df.to_csv(DOCS / "rf_none_calibration_deciles_2024.csv", index=False)

fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=300)
ax.plot([0, 0.13], [0, 0.13], "--", color="gray", label="Ideal calibration")
ax.plot(rf_pred_bins, rf_obs_bins, "-o", color="#1f77b4", label="Observed vs. Predicted")
ax.set_title("RANDOM_FOREST / none (2024 Temporal Test Set)")
ax.set_xlabel("Mean Predicted Risk")
ax.set_ylabel("Observed Risk (Survey-Weighted)")
ax.set_xlim(0, 0.13)
ax.set_ylim(0, 0.13)
ax.legend(loc="upper left")
plt.tight_layout()
plt.savefig(FIGS / "rf_none_calibration_decile_2024.png", dpi=300)
print(f"\n[ok] Saved {FIGS / 'rf_none_calibration_decile_2024.png'} and {DOCS / 'rf_none_calibration_deciles_2024.csv'}")

# 5. ANC 4+ Counterfactual Simulation on 2024 Last Births
last_train = df[train_mask & (df["is_last_birth"] == 1) & df["anc_4plus"].notna()].copy()
last_test = df[test_mask & (df["is_last_birth"] == 1) & df["anc_4plus"].notna()].copy()

rf_anc = Pipeline([
    ("prep", make_preprocessor(BASE_CAT, BASE_NUM + ["anc_4plus"])),
    ("clf", RandomForestClassifier(
        n_estimators=400,
        max_depth=12,
        min_samples_leaf=25,
        random_state=42,
        n_jobs=-1,
    )),
])
rf_anc.fit(
    last_train[core_feats + ["anc_4plus"]],
    last_train["neonatal_death"],
    clf__sample_weight=last_train["weight_norm"],
)

X_factual = last_test[core_feats + ["anc_4plus"]].copy()
X_cf = X_factual.copy()
X_cf["anc_4plus"] = 1.0

w_last = last_test["weight_norm"].values
nmr_factual = 1000 * np.average(rf_anc.predict_proba(X_factual)[:, 1], weights=w_last)
nmr_cf = 1000 * np.average(rf_anc.predict_proba(X_cf)[:, 1], weights=w_last)
print(
    f"\n3. 2024 Last-Birth ANC 4+ Counterfactual: "
    f"Factual Pred NMR = {nmr_factual:.2f} -> Universal ANC4+ Pred NMR = {nmr_cf:.2f} "
    f"(Delta = {nmr_cf - nmr_factual:.2f} per 1,000)"
)
