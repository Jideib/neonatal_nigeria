"""
Coverage check for the five NDHS Births Recode waves (2003, 2008, 2013, 2018, 2024).

Run from the project root:
    pip install pandas pyreadstat
    python check_waves.py

Expects the .dta files in data/raw/. File names may be the original DHS names
(NGBR4BFL.dta and so on) or renamed (ngbr_2003.dta and so on).

Outputs
    data/docs/coverage_by_wave.csv   which variables exist in which wave
    printed outcome table            births, neonatal deaths and a rough NMR per wave
"""

from pathlib import Path

import pandas as pd
import pyreadstat

RAW = Path("data/raw")
DOCS = Path("data/docs")
DOCS.mkdir(parents=True, exist_ok=True)

# Survey year -> DHS file code in the original file name
WAVES = {2003: "NGBR4B", 2008: "NGBR53", 2013: "NGBR6A", 2018: "NGBR7B", 2024: "NGBR8B"}

# Candidate variables, grouped. Edit freely. The script only reports what exists.
VARIABLES = {
    "outcome and timing": ["b3", "b4", "b5", "b6", "b7", "v008", "b0", "bord", "b11", "b12"],
    "survey design": ["caseid", "v001", "v002", "v003", "v005", "v021", "v022", "v023"],
    "geography": ["v024", "v025", "v101", "v102"],
    "mother and household": ["v012", "v106", "v130", "v190", "v191", "v701", "v702", "v714", "v717"],
    "water and sanitation": ["v113", "v115", "v116"],
    "antenatal and delivery": ["m14", "m15", "m3a", "m3b", "m3c", "m3d", "m3e", "m3f", "m3g", "m3h", "m3i", "m3k", "m17", "m19"],
    "postnatal and feeding": ["m4", "m34", "m70", "m71"],
    "empowerment": ["v739", "v743a", "v743b", "v743d", "v743f", "v744a", "v744b", "v744c", "v744d", "v744e"],
    "contraception and fertility": ["v201", "v213", "v313", "v501"],
}


def find_file(year, code):
    """Return the .dta file for a wave, matching the DHS code or the year in the name."""
    for path in sorted(RAW.iterdir()):
        if path.suffix.lower() != ".dta":
            continue
        if code in path.name.upper() or str(year) in path.name:
            return path
    return None


def main():
    if not RAW.exists():
        raise SystemExit(f"Folder not found: {RAW.resolve()}")

    files = {}
    metadata = {}

    # 1. Read variable names and labels only. This is fast and uses little memory.
    for year, code in WAVES.items():
        path = find_file(year, code)
        if path is None:
            print(f"[missing] No file found for {year} (looked for {code} or '{year}')")
            continue
        _, meta = pyreadstat.read_dta(str(path), metadataonly=True)
        names = {name.lower(): name for name in meta.column_names}
        files[year] = path
        metadata[year] = (names, meta.column_names_to_labels, meta.number_rows)
        print(f"[ok] {year}: {path.name}  ({meta.number_rows:,} rows, {len(names)} variables)")

    if not files:
        raise SystemExit("No survey files were found.")

    years = sorted(files)

    # 2. Variable coverage table
    rows = []
    for group, variables in VARIABLES.items():
        for var in variables:
            label = ""
            row = {"group": group, "variable": var}
            for year in years:
                names, labels, _ = metadata[year]
                present = var in names
                row[year] = "Y" if present else "-"
                if present and not label:
                    label = labels.get(names[var], "") or ""
            row["label"] = label
            rows.append(row)

    coverage = pd.DataFrame(rows)
    coverage.to_csv(DOCS / "coverage_by_wave.csv", index=False)

    print("\nVariable coverage (Y = present, - = absent)\n")
    print(coverage.drop(columns="label").to_string(index=False))

    gaps = coverage[(coverage[years] == "-").any(axis=1)]
    print(f"\n{len(gaps)} of {len(coverage)} candidate variables are missing from at least one wave.")
    print(f"Full table with labels saved to {DOCS / 'coverage_by_wave.csv'}")

    # 3. Outcome check. Needs b3, b5, b6, v005 and v008 in every wave.
    needed = ["b3", "b5", "b6", "v005", "v008"]
    print("\nNeonatal outcome check (births in the 60 months before each survey)\n")
    results = []
    for year in years:
        names, _, _ = metadata[year]
        missing = [v for v in needed if v not in names]
        if missing:
            print(f"{year}: cannot compute, missing {missing}")
            continue

        df = pd.read_stata(
            files[year],
            columns=[names[v] for v in needed],
            convert_categoricals=False,
        )
        df.columns = needed

        recent = df[(df["v008"] - df["b3"]) < 60].copy()
        # b6 is age at death. Codes 100 to 127 mean death on day 0 to day 27.
        recent["neonatal_death"] = (recent["b5"] == 0) & recent["b6"].between(100, 127)
        dead_no_age = int(((recent["b5"] == 0) & recent["b6"].isna()).sum())
        weight = recent["v005"] / 1_000_000

        n_births = len(recent)
        n_neo = int(recent["neonatal_death"].sum())
        rate_unweighted = 1000 * n_neo / n_births if n_births else float("nan")
        rate_weighted = (
            1000 * (weight * recent["neonatal_death"]).sum() / weight.sum()
            if weight.sum() else float("nan")
        )

        results.append({
            "wave": year,
            "births_5yr": n_births,
            "neonatal_deaths": n_neo,
            "per_1000_unweighted": round(rate_unweighted, 1),
            "per_1000_weighted": round(rate_weighted, 1),
            "dead_missing_age": dead_no_age,
        })

    if results:
        print(pd.DataFrame(results).to_string(index=False))
        print(
            "\nNotes"
            "\n- DHS publishes neonatal mortality from a synthetic-cohort life table, so the"
            "\n  rates above will be close to the survey reports but not identical. Use them"
            "\n  as a sanity check, not as figures to cite."
            "\n- Children born in the month before interview and still alive have not completed"
            "\n  28 days of exposure. Decide how to treat them before modelling (see 3.2)."
            "\n- dead_missing_age should be 0 or very small. A large value means b6 is coded"
            "\n  differently in that wave."
        )


if __name__ == "__main__":
    main()
