# build_dataset_v2.py  (toilet pit latrines merged, value-label recodes, last-birth flag)
"""
Build the pooled NeoRisk analysis dataset from the five NDHS Births Recode waves.

Run from the project root after check_waves.py and check_missingness.py:
    pip install pandas pyreadstat pyarrow
    python build_dataset.py

Outputs
    data/processed/neorisk_pooled.parquet   one row per birth, five waves pooled
    data/processed/feature_sets.json        which columns belong to which model
    data/docs/value_labels_by_wave.csv      code-to-label table for key variables, by wave
    printed diagnostics                     sample, prevalence, last-birth check

Design decisions made here (state them in 3.2)
    - Births in the 60 months before each survey.
    - Alive children under one month old at interview are excluded (not fully exposed).
    - Deaths with no recorded age are excluded.
    - Neonatal death = death on day 0 to 27 (b6 codes 100 to 127).
    - Delivery-care, postnatal, feeding and later-birth variables are NOT in the file.
    - Antenatal visits (anc_visits) are kept for Analysis B only. DHS records them only
      for each mother's most recent birth, so Analysis B uses is_last_birth == 1 with
      anc_visits observed, and no months-since-birth cut-off is applied anywhere.
    - Cluster and strata IDs are prefixed with the wave year so they stay unique.
    - Weights are rescaled within each wave to average 1.
    - mother_id is kept so cross-validation can keep siblings together.
"""

import json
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
    "caseid", "v001", "v003", "v005", "v008", "v011", "v021", "v022",
    "b0", "b3", "b4", "b5", "b6", "bord", "b11",
    "v024", "v025", "v106", "v701", "v130", "v190", "v113", "v116", "v501", "v714",
    "v743a", "v743b", "v743d", "v744a", "v744b", "v744c", "v744d", "v744e",
    "m14",
]

# DHS "don't know" and "missing" codes set to NaN. Written from general DHS
# conventions. Confirm each one against the .MAP file for every wave.
CLEAN_CODES = {
    "v106": [9], "v701": [8, 9], "v714": [9], "v130": [99],
    "v743a": [8, 9], "v743b": [8, 9], "v743d": [8, 9],
    "v744a": [8, 9], "v744b": [8, 9], "v744c": [8, 9], "v744d": [8, 9], "v744e": [8, 9],
    "v113": [97, 99], "v116": [97, 99],
    "m14": [98, 99],
}

RENAME = {
    "b4": "child_sex", "bord": "birth_order", "v024": "region", "v025": "residence",
    "v106": "mother_education", "v701": "partner_education",
    "v190": "wealth_quintile",
    "v501": "marital_status", "v714": "currently_working",
    "m14": "anc_visits",
}

JUSTIFY = ["v744a", "v744b", "v744c", "v744d", "v744e"]

NUMERIC = ["age_at_birth", "birth_order", "birth_interval_months", "justify_count"]
BINARY = ["first_birth", "twin", "has_say_own_health", "has_say_large_purchases",
          "has_say_family_visits"]
CATEGORICAL = [
    "region", "residence", "mother_education", "partner_education", "religion",
    "wealth_quintile", "water_source", "toilet_type", "marital_status",
    "currently_working",
]
MAIN = NUMERIC + BINARY + CATEGORICAL

# Must never appear in the saved file
FORBIDDEN = {
    "b12", "m4", "m34", "m70", "m71", "v201", "v213", "v313", "v739", "m19", "m15",
    "m17", "m3a", "m3b", "m3c", "m3g", "m3k",
}


# ---------------------------------------------------------------------------
# Harmonised recodes. The same code means different things in different waves,
# so these are written from the value labels in data/docs/value_labels_by_wave.csv.
# ---------------------------------------------------------------------------
RELIGION_2003 = {1: "catholic", 2: "other_christian", 3: "other_christian",
                 4: "islam", 5: "traditionalist", 6: "other"}
RELIGION_LATER = {1: "catholic", 2: "other_christian", 3: "islam",
                  4: "traditionalist", 96: "other"}

WATER_2003 = {11: "piped", 12: "piped", 13: "piped",
              21: "unprotected_well", 22: "unprotected_well", 23: "unprotected_well",
              31: "protected_well_borehole", 32: "protected_well_borehole",
              33: "protected_well_borehole",
              41: "spring", 42: "surface", 43: "surface", 44: "surface",
              51: "rainwater", 61: "delivered", 62: "delivered",
              71: "packaged", 96: "other"}
WATER_LATER = {11: "piped", 12: "piped", 13: "piped", 14: "piped",
               21: "protected_well_borehole", 31: "protected_well_borehole",
               32: "unprotected_well", 41: "spring", 42: "spring", 43: "surface",
               51: "rainwater", 61: "delivered", 62: "delivered",
               71: "packaged", 72: "packaged", 92: "packaged", 96: "other"}

# All pit latrines are one category. The share labelled "ventilated improved pit"
# swings from 2% (2003) to 23% (2008), 26% (2013), 4% (2018) and 1% (2024), which a
# real change cannot explain, so the VIP, slab and open-pit split is not comparable
# across waves. Combined, pit latrines stay in a stable 42 to 61% range.
TOILET_2003 = {11: "flush", 21: "pit_latrine", 22: "pit_latrine",
               31: "no_facility", 32: "no_facility", 96: "other"}
TOILET_LATER = {11: "flush", 12: "flush", 13: "flush", 14: "flush", 15: "flush",
                21: "pit_latrine", 22: "pit_latrine", 23: "pit_latrine",
                31: "no_facility", 41: "other", 42: "other", 43: "other", 96: "other"}

# Decision-making. 1 = respondent alone, 2 = with partner, 3 = with another person
# count as "has a say". 4 = partner alone, 5 = someone else do not. Code 6 means
# "not applicable" in 2003 and "other" later, so it is set to missing in every wave.
SAY_MAP = {1: 1, 2: 1, 3: 1, 4: 0, 5: 0}
HAS_SAY = {"v743a": "has_say_own_health", "v743b": "has_say_large_purchases",
           "v743d": "has_say_family_visits"}

LABEL_VARS = ["v024", "v025", "v106", "v701", "v130", "v190", "v113", "v116",
              "v501", "v714", "v743a", "v743b", "v743d", "b4"]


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
    return df, meta, names


def label_rows(year, meta, names):
    rows = []
    for var in LABEL_VARS:
        if var not in names:
            continue
        label_set = meta.variable_to_label.get(names[var])
        labels = meta.value_labels.get(label_set, {}) if label_set else {}
        for code, label in labels.items():
            rows.append({"wave": year, "variable": var, "code": code, "label": label})
    return rows


def build_wave(year, df):
    df = df.copy()
    for col in df.columns:
        if col != "caseid":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["months_since_birth"] = df["v008"] - df["b3"]
    recent = df[df["months_since_birth"] < 60].copy()
    n_recent = len(recent)
    # DHS asks the antenatal questions only about the mother's most recent birth,
    # so flag it before any births are excluded.
    recent["mother_id"] = f"{year}_" + recent["caseid"].astype(str).str.strip()
    recent["is_last_birth"] = (
        recent["months_since_birth"] == recent.groupby("mother_id")["months_since_birth"].transform("min")
    ).astype(int)

    too_young = (recent["b5"] == 1) & (recent["months_since_birth"] < 1)
    dead_no_age = (recent["b5"] == 0) & recent["b6"].isna()
    df = recent[~too_young & ~dead_no_age].copy()

    for var, codes in CLEAN_CODES.items():
        df[var] = df[var].where(~df[var].isin(codes))

    later = year != 2003
    df["religion"] = df["v130"].map(RELIGION_LATER if later else RELIGION_2003)
    df["water_source"] = df["v113"].map(WATER_LATER if later else WATER_2003)
    df["toilet_type"] = df["v116"].map(TOILET_LATER if later else TOILET_2003)
    for src, name in HAS_SAY.items():
        df[name] = df[src].map(SAY_MAP)

    df["neonatal_death"] = ((df["b5"] == 0) & df["b6"].between(100, 127)).astype(int)
    df["birth_year"] = 1900 + (df["b3"] - 1) // 12
    df["age_at_birth"] = (df["b3"] - df["v011"]) / 12
    df["first_birth"] = (df["bord"] == 1).astype(int)
    df["birth_interval_months"] = df["b11"].where(df["bord"] > 1)
    df["twin"] = (df["b0"] > 0).astype(int)

    yes = (df[JUSTIFY] == 1).sum(axis=1)
    df["justify_count"] = yes.where(~df[JUSTIFY].isna().all(axis=1))

    # Survey design. The wave prefix keeps IDs unique after pooling.
    psu = df["v021"].fillna(df["v001"]).astype(int)
    df["wave"] = year
    df["psu"] = f"{year}_" + psu.astype(str)
    df["strata"] = f"{year}_" + df["v022"].astype(int).astype(str)
    weight = df["v005"] / 1_000_000
    df["weight"] = weight
    df["weight_norm"] = weight * len(df) / weight.sum()

    df = df.rename(columns=RENAME)
    stats = {
        "wave": year, "births_5yr": n_recent, "alive_under_1_month": int(too_young.sum()),
        "dead_missing_age": int(dead_no_age.sum()), "analytic_births": len(df),
        "neonatal_deaths": int(df["neonatal_death"].sum()),
    }
    return df, stats


def main():
    frames, stats_rows, label_table = [], [], []

    for year, code in WAVES.items():
        path = find_file(year, code)
        if path is None:
            print(f"[missing] {year}")
            continue
        raw, meta, names = load_wave(path)
        label_table += label_rows(year, meta, names)
        wave_df, stats = build_wave(year, raw)
        frames.append(wave_df)
        stats_rows.append(stats)
        print(f"[ok] {year}: {stats['analytic_births']:,} births")

    pooled = pd.concat(frames, ignore_index=True)

    # Diagnostic. Are antenatal visits recorded only for the mother's most recent birth?
    obs = pooled["anc_visits"].notna()
    print("\n% with antenatal visits recorded, by wave and last-birth flag\n")
    print((obs.groupby([pooled["wave"], pooled["is_last_birth"]]).mean().mul(100).round(1)
           .unstack().rename(columns={0: "not last birth", 1: "last birth"}).to_string()))
    print("\n% of births that are the mother's last birth, by outcome\n")
    print((pooled.groupby("neonatal_death")["is_last_birth"].mean().mul(100).round(1).to_string()))

    # Final file
    id_cols = ["wave", "mother_id", "psu", "strata", "weight", "weight_norm",
               "birth_year", "months_since_birth", "is_last_birth"]
    keep = id_cols + MAIN + ["child_sex", "anc_visits", "neonatal_death"]
    final = pooled[keep].copy()

    leaked = FORBIDDEN & set(final.columns)
    assert not leaked, f"Forbidden columns in output: {leaked}"

    try:
        final.to_parquet(OUT / "neorisk_pooled.parquet", index=False)
        saved = "neorisk_pooled.parquet"
    except ImportError:
        final.to_csv(OUT / "neorisk_pooled.csv", index=False)
        saved = "neorisk_pooled.csv (install pyarrow for parquet)"

    feature_sets = {
        "numeric": NUMERIC, "binary": BINARY, "categorical": CATEGORICAL,
        "main": MAIN,
        "analysis_b_without_anc": MAIN,
        "analysis_b_with_anc": MAIN + ["anc_visits"],
        "sensitivity_child_sex": MAIN + ["child_sex"],
        "target": "neonatal_death", "weight": "weight_norm",
        "groups": "mother_id", "psu": "psu", "strata": "strata",
    }
    (OUT / "feature_sets.json").write_text(json.dumps(feature_sets, indent=2))
    pd.DataFrame(label_table).to_csv(DOCS / "value_labels_by_wave.csv", index=False)

    print("\nExclusions and analytic sample by wave\n")
    print(pd.DataFrame(stats_rows).to_string(index=False))
    n, d = len(final), int(final["neonatal_death"].sum())
    print(f"\nPooled: {n:,} births, {d:,} neonatal deaths ({100 * d / n:.2f}%)")
    last = final[final["is_last_birth"] == 1]
    print(f"Last-birth subset: {len(last):,} births, {int(last['neonatal_death'].sum()):,} deaths "
          f"({100 * last['neonatal_death'].mean():.2f}%)")
    print(f"Distinct mothers: {final['mother_id'].nunique():,}")

    print("\nPrevalence by wave (%)\n")
    print((final.groupby("wave")["neonatal_death"].mean() * 100).round(2).to_string())

    for col in ["religion", "water_source", "toilet_type"]:
        print(f"\n{col}, % of births by wave\n")
        print((final.groupby("wave")[col].value_counts(normalize=True, dropna=False)
               .unstack().mul(100).round(1).to_string()))
    for col in ["has_say_own_health", "justify_count"]:
        print(f"\n{col}, mean by wave\n")
        print(final.groupby("wave")[col].mean().round(2).to_string())

    print("\n% missing in the main feature set\n")
    print((final[MAIN].isna().mean() * 100).round(1).sort_values(ascending=False).to_string())

    print(f"\nSaved {OUT / saved}")
    print(f"Saved {OUT / 'feature_sets.json'} and {DOCS / 'value_labels_by_wave.csv'}")


if __name__ == "__main__":
    main()
