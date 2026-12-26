"""
Exclusions and missingness check for the five NDHS Births Recode waves.

Run from the project root after check_waves.py:
    python check_missingness.py

Outputs
    printed exclusions table         what is removed from each wave and why
    printed pooled class balance     births, neonatal deaths and prevalence
    printed missingness table        % missing per variable, by wave and by outcome
    data/docs/missingness_by_wave.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

RAW = Path("data/raw")
DOCS = Path("data/docs")
DOCS.mkdir(parents=True, exist_ok=True)

WAVES = {2003: "NGBR4B", 2008: "NGBR53", 2013: "NGBR6A", 2018: "NGBR7B", 2024: "NGBR8B"}

# Candidate predictors grouped by when the information becomes available.
STAGES = {
    "before delivery": [
        "age_at_birth", "bord", "b11", "b0", "v024", "v025", "v106", "v701", "v130",
        "v190", "v113", "v115", "v116", "v501", "v739", "v743a", "v743b", "v743d",
        "v744a", "v744b", "v744c", "v744d", "v744e", "m14",
    ],
    "at delivery": [
        "b4", "m15", "m3a", "m3b", "m3c", "m3d", "m3e", "m3f", "m3g", "m3h", "m3i",
        "m3k", "m17", "m19",
    ],
    "after birth (leakage risk)": ["b12", "m4", "m34", "m70", "m71"],
    "measured at interview": ["v201", "v213", "v313", "v714", "v717"],
}

# Codes that mean "don't know" or "missing" in DHS files. These are written from
# general DHS conventions. Confirm each one against the .MAP file for every wave.
SPECIAL = {
    "m14": [98, 99],
    "m19": [9996, 9998, 9999],
    "v701": [8, 9],
    "v106": [9],
    "v743a": [8, 9], "v743b": [8, 9], "v743d": [8, 9],
    "v744a": [8, 9], "v744b": [8, 9], "v744c": [8, 9], "v744d": [8, 9], "v744e": [8, 9],
}

CORE = ["b3", "b5", "b6", "v005", "v008", "v011"]
RAW_VARS = sorted({v for group in STAGES.values() for v in group if v != "age_at_birth"} | set(CORE))


def find_file(year, code):
    for path in sorted(RAW.iterdir()):
        if path.suffix.lower() == ".dta" and (code in path.name.upper() or str(year) in path.name):
            return path
    return None


def load_wave(year, code):
    path = find_file(year, code)
    if path is None:
        return None
    _, meta = pyreadstat.read_dta(str(path), metadataonly=True)
    names = {n.lower(): n for n in meta.column_names}
    present = [v for v in RAW_VARS if v in names]
    df = pd.read_stata(path, columns=[names[v] for v in present], convert_categoricals=False)
    df.columns = present
    for v in RAW_VARS:
        if v not in df.columns:
            df[v] = np.nan  # variable absent from this wave counts as fully missing
    return df


def pct_missing(series, var):
    bad = series.isna()
    if var in SPECIAL:
        bad = bad | series.isin(SPECIAL[var])
    return 100 * bad.mean() if len(series) else np.nan


def fmt(x):
    return "n/a" if pd.isna(x) else f"{x:.1f}{'*' if x > 20 else ''}"


def main():
    frames, exclusions = [], []

    for year, code in WAVES.items():
        df = load_wave(year, code)
        if df is None:
            print(f"[missing] {year}")
            continue

        age_months = df["v008"] - df["b3"]
        recent = df[age_months < 60].copy()
        age_months = recent["v008"] - recent["b3"]

        too_young = (recent["b5"] == 1) & (age_months < 1)
        dead_no_age = (recent["b5"] == 0) & recent["b6"].isna()
        keep = recent[~too_young & ~dead_no_age].copy()

        keep["neonatal_death"] = (keep["b5"] == 0) & keep["b6"].between(100, 127)
        keep["age_at_birth"] = (keep["b3"] - keep["v011"]) / 12
        keep["wave"] = year

        exclusions.append({
            "wave": year,
            "births_5yr": len(recent),
            "alive_under_1_month": int(too_young.sum()),
            "dead_missing_age": int(dead_no_age.sum()),
            "analytic_births": len(keep),
            "neonatal_deaths": int(keep["neonatal_death"].sum()),
        })
        frames.append(keep)

    pooled = pd.concat(frames, ignore_index=True)

    print("\nExclusions and analytic sample by wave\n")
    print(pd.DataFrame(exclusions).to_string(index=False))

    n, d = len(pooled), int(pooled["neonatal_death"].sum())
    print(f"\nPooled sample: {n:,} births, {d:,} neonatal deaths, prevalence {100 * d / n:.2f}%")

    # Missingness table
    rows = []
    for stage, variables in STAGES.items():
        for var in variables:
            row = {"stage": stage, "variable": var}
            for year in WAVES:
                sub = pooled.loc[pooled["wave"] == year, var]
                row[str(year)] = pct_missing(sub, var)
            row["died"] = pct_missing(pooled.loc[pooled["neonatal_death"], var], var)
            row["survived"] = pct_missing(pooled.loc[~pooled["neonatal_death"], var], var)
            rows.append(row)

    # b11 is empty by design for first births, so also report it for birth order 2 and above
    later = pooled[pooled["bord"] > 1]
    row = {"stage": "before delivery", "variable": "b11 (order 2+ only)"}
    for year in WAVES:
        row[str(year)] = pct_missing(later.loc[later["wave"] == year, "b11"], "b11")
    row["died"] = pct_missing(later.loc[later["neonatal_death"], "b11"], "b11")
    row["survived"] = pct_missing(later.loc[~later["neonatal_death"], "b11"], "b11")
    rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(DOCS / "missingness_by_wave.csv", index=False)

    shown = table.copy()
    for col in shown.columns[2:]:
        shown[col] = shown[col].map(fmt)

    print("\nPercent missing (* = above 20%). 'died' and 'survived' pool all five waves.\n")
    print(shown.to_string(index=False))
    print(f"\nSaved to {DOCS / 'missingness_by_wave.csv'}")
    print(
        "\nHow to read it"
        "\n- A large gap between 'died' and 'survived' means the variable is missing for a"
        "\n  reason linked to the outcome. Treat it as a leakage warning, not a gap to impute."
        "\n- m-series variables are only collected for recent births, so some missingness is"
        "\n  expected. Compare waves before deciding what to keep."
        "\n- Check the special codes in SPECIAL against each wave's .MAP file."
    )


if __name__ == "__main__":
    main()
