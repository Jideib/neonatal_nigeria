# export_dashboard_and_paper_tables.py
"""
Joins neorisk_pooled.parquet and neorisk_continuum_extension.parquet (1-to-1) to produce:
  1. data/bi/fact_zone_wave_kpis.csv       -> Power BI & Streamlit executive KPIs + What-If base
  2. data/bi/fact_continuum_funnel.csv     -> Care-continuum conversion funnel table
  3. data/docs/table1_cohort_shift.csv     -> Journal Table 1 (2003-2018 vs 2024)
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROC = Path("data/processed")
BI = Path("data/bi")
DOCS = Path("data/docs")
BI.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)

pooled = pd.read_parquet(PROC / "neorisk_pooled.parquet")
ext = pd.read_parquet(PROC / "neorisk_continuum_extension.parquet")

assert len(pooled) == len(ext) and (pooled["mother_id"].values == ext["mother_id"].values).all()

# Combine non-overlapping columns from extension
ext_cols = [c for c in ext.columns if c not in pooled.columns]
df = pd.concat([pooled, ext[ext_cols]], axis=1)


def w_pct(series, weights):
    valid = series.notna() & weights.notna()
    if not valid.any():
        return np.nan
    return round(100.0 * np.average(series[valid], weights=weights[valid]), 2)


def w_nmr(nmr_col, weights):
    valid = nmr_col.notna() & weights.notna()
    if not valid.any():
        return np.nan
    return round(1000.0 * np.average(nmr_col[valid], weights=weights[valid]), 2)


# 1. Power BI / Streamlit Fact Table: Zone x Residence x Wealth x Wave
group_cols = ["wave", "region", "residence", "wealth_quintile"]
bi_rows = []
for keys, grp in df.groupby(group_cols, dropna=False):
    wave, region, residence, wealth = keys
    last = grp[grp["is_last_birth"] == 1]
    bi_rows.append({
        "wave": int(wave),
        "region": region,
        "residence": residence,
        "wealth_quintile": wealth,
        "total_births": len(grp),
        "last_births": len(last),
        "weighted_deaths": round(grp.loc[grp["neonatal_death"] == 1, "weight_norm"].sum(), 1),
        "nmr_per_1000": w_nmr(grp["neonatal_death"], grp["weight_norm"]),
        "small_birth_size_pct": w_pct(grp["small_birth_size_binary"], grp["weight_norm"]),
        "weighed_at_birth_pct": w_pct(grp["weighed_at_birth"], grp["weight_norm"]),
        "anc_4plus_pct": w_pct(last["anc_4plus"], last["weight_norm"]),
        "anc_8plus_pct": w_pct(last["anc_8plus"], last["weight_norm"]),
        "facility_delivery_pct": w_pct(grp["facility_delivery"], grp["weight_norm"]),
        "skilled_birth_attendant_pct": w_pct(grp["skilled_birth_attendant"], grp["weight_norm"]),
        "newborn_pnc_pct": w_pct(last["newborn_pnc_check"], last["weight_norm"]),
        "continuum_complete_pct": w_pct(last["continuum_complete"], last["weight_norm"]),
        "barrier_money_pct": w_pct(grp["barrier_money"], grp["weight_norm"]),
        "barrier_distance_pct": w_pct(grp["barrier_distance"], grp["weight_norm"]),
    })

bi_df = pd.DataFrame(bi_rows)
bi_df.to_csv(BI / "fact_zone_wave_kpis.csv", index=False)
print(f"[ok] Saved {BI / 'fact_zone_wave_kpis.csv'} ({len(bi_df):,} rows)")

# 2. Care-Continuum Conversion Funnel (Last Births, 2008-2024 where PNC exists)
last_all = df[df["is_last_birth"] == 1].copy()
funnel_rows = []
for (wave, region), grp in last_all.groupby(["wave", "region"]):
    w = grp["weight_norm"]
    s1 = 100.0
    s2 = w_pct(grp["anc_4plus"], w)
    s3 = w_pct((grp["anc_4plus"] == 1) & (grp["facility_delivery"] == 1), w)
    s4 = w_pct((grp["anc_4plus"] == 1) & (grp["facility_delivery"] == 1) & (grp["skilled_birth_attendant"] == 1), w)
    s5 = w_pct(grp["continuum_complete"], w)
    for stage_num, stage_name, pct in [
        (1, "1. Total Last Births", s1),
        (2, "2. ANC 4+ Visits", s2),
        (3, "3. + Facility Delivery", s3),
        (4, "4. + Skilled Attendant", s4),
        (5, "5. + Newborn PNC (Full Continuum)", s5),
    ]:
        funnel_rows.append({
            "wave": int(wave),
            "region": region,
            "stage_order": stage_num,
            "stage_name": stage_name,
            "retention_pct": pct,
        })

funnel_df = pd.DataFrame(funnel_rows)
funnel_df.to_csv(BI / "fact_continuum_funnel.csv", index=False)
print(f"[ok] Saved {BI / 'fact_continuum_funnel.csv'} ({len(funnel_df):,} rows)")

# 3. Journal Table 1: 2003-2018 (Train/Val) vs 2024 (Prospective Test)
train_df = df[df["wave"] < 2024]
test_df = df[df["wave"] == 2024]

indicators = [
    ("Neonatal mortality (per 1,000)", "neonatal_death", 1000.0),
    ("Small perceived birth size (%)", "small_birth_size_binary", 100.0),
    ("Weighed at birth (%)", "weighed_at_birth", 100.0),
    ("Facility delivery (%)", "facility_delivery", 100.0),
    ("Skilled birth attendant (%)", "skilled_birth_attendant", 100.0),
    ("Money barrier to care (%)", "barrier_money", 100.0),
    ("Distance barrier to care (%)", "barrier_distance", 100.0),
]

t1_rows = []
for label, col, scale in indicators:
    v_tr = train_df[col].notna()
    v_te = test_df[col].notna()
    val_tr = round(scale * np.average(train_df.loc[v_tr, col], weights=train_df.loc[v_tr, "weight_norm"]), 2)
    val_te = round(scale * np.average(test_df.loc[v_te, col], weights=test_df.loc[v_te, "weight_norm"]), 2)
    t1_rows.append({
        "Characteristic": label,
        "2003_2018_Pooled": val_tr,
        "2024_Test": val_te,
        "Diff": round(val_te - val_tr, 2),
    })

# Last-birth ANC 4+ row
tr_last = train_df[train_df["is_last_birth"] == 1]
te_last = test_df[test_df["is_last_birth"] == 1]
t1_rows.append({
    "Characteristic": "ANC 4+ visits, last births (%)",
    "2003_2018_Pooled": w_pct(tr_last["anc_4plus"], tr_last["weight_norm"]),
    "2024_Test": w_pct(te_last["anc_4plus"], te_last["weight_norm"]),
    "Diff": round(w_pct(te_last["anc_4plus"], te_last["weight_norm"]) - w_pct(tr_last["anc_4plus"], tr_last["weight_norm"]), 2),
})

t1_df = pd.DataFrame(t1_rows)
t1_df.to_csv(DOCS / "table1_cohort_shift.csv", index=False)
print("\nTable 1: Survey-Weighted Cohort Comparison (2003-2018 vs 2024)\n")
print(t1_df.to_string(index=False))
