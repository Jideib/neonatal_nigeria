# build_continuum_extension.py
"""
Builds a companion extension dataset (data/processed/neorisk_continuum_extension.parquet)
aligned 1-to-1 with data/processed/neorisk_pooled.parquet, adding:
  1. Low birth weight / perceived birth size (m18, m19)
  2. Care-continuum intervention bottlenecks (m14, m15, m3a-m3c, m70)
  3. Structural healthcare access barriers (v467b money, v467d distance)
  4. Survivorship-bias diagnostics (missingness gap between died vs survived)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pyreadstat

RAW = Path("data/raw")
DOCS = Path("data/docs")
OUT = Path("data/processed")
DOCS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

WAVES = {2003: "NGBR4B", 2008: "NGBR53", 2013: "NGBR6A", 2018: "NGBR7B", 2024: "NGBR8B"}

NEEDED = [
    "caseid", "bidx", "v005", "v008", "b3", "b5", "b6", "bord",
    "m14", "m18", "m19", "m15", "m3a", "m3b", "m3c", "m70",
    "v467b", "v467d",
]


def find_file(year, code):
    for path in sorted(RAW.iterdir()):
        if path.suffix.lower() == ".dta" and (code in path.name.upper() or str(year) in path.name):
            return path
    return None


def load_wave(path):
    _, meta = pyreadstat.read_dta(str(path), metadataonly=True)
    names = {n.lower(): n for n in meta.column_names}
    present = [v for v in NEEDED if v in names]
    df = pd.read_stata(path, columns=[names[v] for v in present], convert_categoricals=False)
    df.columns = present
    for v in NEEDED:
        if v not in df.columns:
            df[v] = np.nan
    return df


def build_extension_wave(year, df):
    df = df.copy()
    for col in df.columns:
        if col != "caseid":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Exact same cohort exclusions as build_dataset.py for 1-to-1 row alignment
    df["months_since_birth"] = df["v008"] - df["b3"]
    recent = df[df["months_since_birth"] < 60].copy()
    recent["mother_id"] = f"{year}_" + recent["caseid"].astype(str).str.strip()
    recent["is_last_birth"] = (
        recent["months_since_birth"] == recent.groupby("mother_id")["months_since_birth"].transform("min")
    ).astype(int)

    too_young = (recent["b5"] == 1) & (recent["months_since_birth"] < 1)
    dead_no_age = (recent["b5"] == 0) & recent["b6"].isna()
    df = recent[~too_young & ~dead_no_age].copy()

    out = pd.DataFrame(index=df.index)
    out["wave"] = year
    out["mother_id"] = df["mother_id"]
    out["bidx"] = df["bidx"]
    out["is_last_birth"] = df["is_last_birth"]
    out["neonatal_death"] = ((df["b5"] == 0) & df["b6"].between(100, 127)).astype(int)
    weight = df["v005"] / 1_000_000
    out["weight_norm"] = weight * len(df) / weight.sum()

    # 1. Perceived Size at Birth (m18: 1=very large, 2=larger, 3=avg, 4=smaller, 5=very small; 8/9=DK/missing)
    m18 = df["m18"].where(df["m18"].isin([1, 2, 3, 4, 5]))
    out["birth_size_cat"] = np.select(
        [m18.isin([1, 2, 3]), m18 == 4, m18 == 5],
        ["average_or_large", "smaller_than_avg", "very_small"],
        default="missing",
    )
    out["small_birth_size_binary"] = np.where(m18.isna(), np.nan, m18.isin([4, 5]).astype(int))

    # 2. Objective Birth Weight in grams (m19: valid 300-6999g; 9996=not weighed, 9998=DK)
    valid_bw = df["m19"].where((df["m19"] > 300) & (df["m19"] < 7000))
    out["weighed_at_birth"] = valid_bw.notna().astype(int)
    out["birth_weight_grams"] = valid_bw
    out["lbw_under_2500g"] = np.where(valid_bw.isna(), np.nan, (valid_bw < 2500).astype(int))

    # 3. Antenatal Care (m14)
    m14 = df["m14"].where(~df["m14"].isin([98, 99]))
    out["anc_visits"] = m14
    out["anc_4plus"] = np.where(m14.isna(), np.nan, (m14 >= 4).astype(int))
    out["anc_8plus"] = np.where(m14.isna(), np.nan, (m14 >= 8).astype(int))

    # 4. Facility Delivery (m15: DHS codes 20-39 = public/private health facility)
    m15 = df["m15"].where(~df["m15"].isin([98, 99]))
    out["facility_delivery"] = np.where(m15.isna(), np.nan, m15.between(20, 39).astype(int))

    # 5. Skilled Birth Attendance (m3a=doctor, m3b=nurse/midwife, m3c=auxiliary midwife)
    sba_mat = df[["m3a", "m3b", "m3c"]]
    any_sba_obs = sba_mat.isin([0, 1]).any(axis=1)
    out["skilled_birth_attendant"] = np.where(~any_sba_obs, np.nan, (sba_mat == 1).any(axis=1).astype(int))

    # 6. Early Newborn Postnatal Check (m70: 1=yes, 0=no; 8/9=DK/missing)
    m70 = df["m70"].where(df["m70"].isin([0, 1]))
    out["newborn_pnc_check"] = m70

    # 7. Structural Healthcare Access Barriers (v467b=money, v467d=distance; 1=big problem, 2=not big problem)
    for raw_col, clean_name in [("v467b", "barrier_money"), ("v467d", "barrier_distance")]:
        val = df[raw_col].where(df[raw_col].isin([1, 2]))
        out[clean_name] = np.where(val.isna(), np.nan, (val == 1).astype(int))

    # 8. Care-Continuum Composite (Last-birth complete cases: ANC4+ -> SBA -> Newborn PNC)
    complete_cc = out[["anc_4plus", "skilled_birth_attendant", "newborn_pnc_check"]].notna().all(axis=1)
    out["continuum_complete"] = np.where(
        ~complete_cc,
        np.nan,
        ((out["anc_4plus"] == 1) & (out["skilled_birth_attendant"] == 1) & (out["newborn_pnc_check"] == 1)).astype(int),
    )

    return out


def main():
    frames = []
    for year, code in WAVES.items():
        path = find_file(year, code)
        if path is None:
            print(f"[missing] {year}")
            continue
        raw = load_wave(path)
        ext_df = build_extension_wave(year, raw)
        frames.append(ext_df)
        print(f"[ok] {year}: {len(ext_df):,} rows")

    ext = pd.concat(frames, ignore_index=True)

    # Verify 1-to-1 alignment with neorisk_pooled.parquet
    pooled = pd.read_parquet(OUT / "neorisk_pooled.parquet")
    assert len(ext) == len(pooled), f"Row mismatch: {len(ext)} vs {len(pooled)}"
    assert (ext["mother_id"].values == pooled["mother_id"].values).all(), "mother_id order mismatch!"

    ext.to_parquet(OUT / "neorisk_continuum_extension.parquet", index=False)
    print(f"\nSaved 1-to-1 aligned extension to {OUT / 'neorisk_continuum_extension.parquet'}")

    # Diagnostic 1: Survivorship / Outcome-dependent missingness check
    check_cols = [
        "small_birth_size_binary", "weighed_at_birth", "lbw_under_2500g",
        "anc_4plus", "facility_delivery", "skilled_birth_attendant",
        "newborn_pnc_check", "barrier_money", "barrier_distance",
    ]
    diag_rows = []
    for col in check_cols:
        miss_died = 100 * ext.loc[ext["neonatal_death"] == 1, col].isna().mean()
        miss_surv = 100 * ext.loc[ext["neonatal_death"] == 0, col].isna().mean()
        prev_0 = 1000 * ext.loc[ext[col] == 0, "neonatal_death"].mean()
        prev_1 = 1000 * ext.loc[ext[col] == 1, "neonatal_death"].mean()
        diag_rows.append({
            "variable": col,
            "miss_died_%": round(miss_died, 1),
            "miss_surv_%": round(miss_surv, 1),
            "gap_%": round(miss_died - miss_surv, 1),
            "NMR_when_0": round(prev_0, 1),
            "NMR_when_1": round(prev_1, 1),
        })
    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(DOCS / "continuum_lbw_diagnostics.csv", index=False)
    print("\nLBW & Care-Continuum Diagnostics (All Births)\n")
    print(diag_df.to_string(index=False))

    # Diagnostic 2: Last-birth care-continuum cascade by wave (weighted %)
    last = ext[ext["is_last_birth"] == 1].copy()
    cascade_rows = []
    for year, grp in last.groupby("wave"):
        w = grp["weight_norm"]
        wmean = lambda s: round(100 * np.average(s.dropna(), weights=w.loc[s.dropna().index]), 1) if s.notna().any() else np.nan
        cascade_rows.append({
            "wave": year,
            "n_last_births": len(grp),
            "ANC_4plus_%": wmean(grp["anc_4plus"]),
            "SBA_%": wmean(grp["skilled_birth_attendant"]),
            "Facility_%": wmean(grp["facility_delivery"]),
            "Newborn_PNC_%": wmean(grp["newborn_pnc_check"]),
            "Full_Continuum_%": wmean(grp["continuum_complete"]),
            "Small_Size_%": wmean(grp["small_birth_size_binary"]),
            "Weighed_%": wmean(grp["weighed_at_birth"]),
        })
    cascade_df = pd.DataFrame(cascade_rows)
    cascade_df.to_csv(DOCS / "continuum_cascade_by_wave.csv", index=False)
    print("\nSurvey-Weighted Care-Continuum Cascade & Birth Size by Wave (Last Births)\n")
    print(cascade_df.to_string(index=False))


if __name__ == "__main__":
    main()
