
from pathlib import Path
import pandas as pd
import numpy as np
import duckdb

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

PROCESSED.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("STEP 7: LABORATORY FEATURE EXTRACTION")
print("=" * 70)

# ==========================================
# 2. LOAD COHORT
# ==========================================

cohort = pd.read_csv(
    PROCESSED / "cohort_with_af.csv",
    parse_dates=[
        "intime",
        "prediction_time",
        "lab_feature_start"
    ]
)

assert cohort["stay_id"].is_unique

print("\nEligible patients:", len(cohort))

# ==========================================
# 3. LABORATORY ITEM MAPPING
# ==========================================

LAB_MAP = {
    50820: "ph",
    50818: "pco2",
    50821: "po2",
    50813: "lactate",
    50882: "bicarbonate",
    50912: "creatinine",
    51006: "bun",
    50971: "potassium",
    51222: "hemoglobin",
    51301: "wbc",
    51265: "platelets"
}

EXPECTED_LABELS = {
    50820: "ph",
    50818: "pco2",
    50821: "po2",
    50813: "lactate",
    50882: "bicarbonate",
    50912: "creatinine",
    51006: "urea nitrogen",
    50971: "potassium",
    51222: "hemoglobin",
    51301: "white blood",
    51265: "platelet"
}

# ==========================================
# 4. VERIFY LABORATORY ITEM IDS
# ==========================================

lab_items = pd.read_csv(
    RAW / "hosp" / "d_labitems.csv.gz"
)

verified = lab_items[
    lab_items["itemid"].isin(LAB_MAP)
].copy()

verified["feature"] = (
    verified["itemid"].map(LAB_MAP)
)

print("\n--- LAB ITEM VERIFICATION ---")
print(verified.to_string(index=False))

verified.to_csv(
    RESULTS / "lab_item_verification.csv",
    index=False
)

missing_ids = set(LAB_MAP) - set(
    verified["itemid"]
)

if missing_ids:
    raise ValueError(
        f"Missing laboratory item IDs: "
        f"{missing_ids}"
    )

for row in verified.itertuples(index=False):

    expected = EXPECTED_LABELS[row.itemid]

    actual = str(row.label).lower()

    if expected not in actual:
        raise ValueError(
            f"Unexpected lab label: "
            f"{row.itemid} = {row.label}"
        )

# ==========================================
# 5. DUCKDB CONFIGURATION
# ==========================================

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 4")

temp_dir = PROCESSED / "duckdb_temp"
temp_dir.mkdir(exist_ok=True)

con.execute(
    "SET temp_directory = ?",
    [str(temp_dir)]
)

cohort_keys = cohort[[
    "stay_id",
    "subject_id",
    "hadm_id",
    "intime",
    "lab_feature_start",
    "prediction_time"
]]

con.register(
    "eligible_cohort",
    cohort_keys
)

lab_path = str(
    RAW / "hosp" / "labevents.csv.gz"
)

ids = ",".join(
    str(i) for i in LAB_MAP
)

# ==========================================
# 6. EXTRACT LABORATORY RECORDS
# ==========================================

print("\nExtracting laboratory measurements...")

query = f"""
WITH filtered AS (

    SELECT
        l.labevent_id,
        l.specimen_id,
        e.stay_id,
        l.subject_id,
        l.hadm_id,
        l.itemid,

        TRY_CAST(
            l.charttime AS TIMESTAMP
        ) AS charttime,

        TRY_CAST(
            l.storetime AS TIMESTAMP
        ) AS storetime,

        TRY_CAST(
            l.valuenum AS DOUBLE
        ) AS valuenum,

        l.valueuom,

        e.intime,
        e.lab_feature_start,
        e.prediction_time

    FROM read_csv_auto(
        ?,
        header = true
    ) l

    INNER JOIN eligible_cohort e

        ON l.subject_id = e.subject_id

        AND (
            l.hadm_id = e.hadm_id
            OR l.hadm_id IS NULL
        )

    WHERE l.itemid IN ({ids})
)

SELECT *
FROM filtered

WHERE charttime >= lab_feature_start
  AND charttime < prediction_time
  AND storetime < prediction_time
  AND valuenum IS NOT NULL
"""

labs = con.execute(
    query,
    [lab_path]
).fetchdf()

con.close()

print(
    "Extracted laboratory observations:",
    len(labs)
)

print(
    "Records without hospital admission ID:",
    labs["hadm_id"].isna().sum()
)

# ==========================================
# 7. CLEAN LABORATORY DATA
# ==========================================

labs["feature"] = (
    labs["itemid"].map(LAB_MAP)
)

labs["value"] = pd.to_numeric(
    labs["valuenum"],
    errors="coerce"
)

labs = labs.drop_duplicates(
    subset=["stay_id", "labevent_id"]
).copy()

labs = labs.dropna(
    subset=["value"]
)

print("\n--- RAW LAB COUNTS ---")

print(
    labs["feature"]
    .value_counts()
    .to_string()
)

# ==========================================
# 8. VERIFY MEASUREMENT UNITS
# ==========================================

labs["unit"] = (
    labs["valueuom"]
    .astype("string")
    .str.lower()
    .str.strip()
    .str.replace(" ", "", regex=False)
    .str.replace("µ", "u", regex=False)
    .str.replace("μ", "u", regex=False)
)

unit_summary = (
    labs.groupby(
        ["feature", "valueuom"],
        dropna=False
    )
    .size()
    .rename("observations")
    .reset_index()
)

print("\n--- LABORATORY UNIT SUMMARY ---")
print(unit_summary.to_string(index=False))

unit_summary.to_csv(
    RESULTS / "lab_unit_summary.csv",
    index=False
)

# ==========================================
# 9. UNIT VALIDATION
# ==========================================

EXPECTED_UNITS = {
    "pco2": {"mmhg"},
    "po2": {"mmhg"},
    "lactate": {"mmol/l"},
    "bicarbonate": {"meq/l", "mmol/l"},
    "creatinine": {"mg/dl"},
    "bun": {"mg/dl"},
    "potassium": {"meq/l", "mmol/l"},
    "hemoglobin": {"g/dl"},
    "wbc": {"k/ul", "10^3/ul", "10*3/ul"},
    "platelets": {
        "k/ul", "10^3/ul", "10*3/ul"
    }
}

# pH is dimensionless.
labs["valid_unit"] = True

for feature, units in EXPECTED_UNITS.items():

    mask = labs["feature"] == feature

    labs.loc[mask, "valid_unit"] = (
        labs.loc[mask, "unit"].isin(units)
    )

unexpected_units = labs[
    ~labs["valid_unit"]
].copy()

print(
    "\nObservations with unverified units:",
    len(unexpected_units)
)

unexpected_unit_summary = (
    unexpected_units.groupby(
        ["feature", "valueuom"],
        dropna=False
    )
    .size()
    .rename("observations")
    .reset_index()
)

unexpected_unit_summary.to_csv(
    RESULTS / "lab_unexpected_units.csv",
    index=False
)

if not unexpected_units.empty:

    print(
        unexpected_unit_summary
        .to_string(index=False)
    )

# Exclude unverified units rather than
# combining incompatible measurements.

# ==========================================
# 10. PHYSIOLOGICAL RANGE CHECKS
# ==========================================

# Provisional broad cleaning ranges.
# Not clinical diagnostic thresholds.

VALID_RANGES = {
    "ph": (6.5, 8.0),
    "pco2": (5, 250),
    "po2": (5, 800),
    "lactate": (0, 50),
    "bicarbonate": (1, 80),
    "creatinine": (0.1, 50),
    "bun": (1, 350),
    "potassium": (1, 15),
    "hemoglobin": (1, 30),
    "wbc": (0, 1000),
    "platelets": (0, 3000)
}

quality_summary = []
clean_parts = []

for feature, limits in VALID_RANGES.items():

    subset = labs[
        labs["feature"] == feature
    ].copy()

    valid_range = subset["value"].between(
        limits[0],
        limits[1]
    )

    valid_unit = subset["valid_unit"]

    valid = valid_range & valid_unit

    quality_summary.append({
        "feature": feature,

        "raw_observations":
            len(subset),

        "valid_observations":
            int(valid.sum()),

        "invalid_observations":
            int((~valid).sum()),

        "unverified_units":
            int((~valid_unit).sum()),

        "out_of_range":
            int((~valid_range).sum()),

        "patients_with_valid_data":
            subset.loc[
                valid, "stay_id"
            ].nunique()
    })

    clean_parts.append(
        subset.loc[valid]
    )

clean_labs = pd.concat(
    clean_parts,
    ignore_index=True
)

quality = pd.DataFrame(
    quality_summary
)

quality.to_csv(
    RESULTS / "lab_data_quality.csv",
    index=False
)

print("\n--- LAB DATA QUALITY ---")
print(quality.to_string(index=False))

# ==========================================
# 11. VERIFY TIME WINDOW
# ==========================================

clean_labs["hours_from_admission"] = (
    (
        clean_labs["charttime"]
        - clean_labs["intime"]
    ).dt.total_seconds() / 3600
)

assert (
    clean_labs["hours_from_admission"]
    .between(-6, 24, inclusive="left")
    .all()
)

assert (
    clean_labs["storetime"]
    < clean_labs["prediction_time"]
).all()

print(
    "\nValid laboratory observations:",
    len(clean_labs)
)

print(
    "Pre-ICU laboratory observations:",
    (
        clean_labs["hours_from_admission"] < 0
    ).sum()
)

# Save cleaned data locally.

clean_labs.to_csv(
    PROCESSED / "clean_labs.csv",
    index=False
)

# ==========================================
# 12. AGGREGATE PATIENT-LEVEL FEATURES
# ==========================================

final = cohort[["stay_id"]].copy()

clean_labs = clean_labs.sort_values([
    "stay_id",
    "charttime",
    "storetime",
    "labevent_id"
])

for feature in LAB_MAP.values():

    subset = clean_labs[
        clean_labs["feature"] == feature
    ]

    feature_df = (
        subset.groupby("stay_id")["value"]
        .agg(
            ["min", "max", "mean", "last", "count"]
        )
        .reset_index()
    )

    feature_df = feature_df.rename(
        columns={
            "min": f"{feature}_min",
            "max": f"{feature}_max",
            "mean": f"{feature}_mean",
            "last": f"{feature}_last",
            "count": f"{feature}_count"
        }
    )

    final = final.merge(
        feature_df,
        on="stay_id",
        how="left",
        validate="one_to_one"
    )

    # Zero means no valid measurements.
    # Missing measured values remain NaN.

    count_col = f"{feature}_count"

    final[count_col] = (
        final[count_col]
        .fillna(0)
        .astype(int)
    )

# ==========================================
# 13. FEATURE MISSINGNESS
# ==========================================

feature_columns = [
    col for col in final.columns
    if col != "stay_id"
]

missingness = pd.DataFrame({
    "feature": feature_columns,

    "non_missing": [
        final[col].notna().sum()
        for col in feature_columns
    ],

    "missing": [
        final[col].isna().sum()
        for col in feature_columns
    ],

    "missing_pct": [
        round(
            final[col].isna().mean() * 100,
            2
        )
        for col in feature_columns
    ]
})

missingness = missingness.sort_values(
    "missing_pct",
    ascending=False
)

missingness.to_csv(
    RESULTS / "lab_missingness.csv",
    index=False
)

print("\n--- LAB FEATURE MISSINGNESS ---")
print(missingness.to_string(index=False))

# ==========================================
# 14. PATIENT COVERAGE
# ==========================================

coverage = pd.DataFrame({
    "laboratory_test": list(LAB_MAP.values()),

    "patients_with_data": [
        (final[f"{f}_count"] > 0).sum()
        for f in LAB_MAP.values()
    ]
})

coverage["total_patients"] = len(cohort)

coverage["coverage_pct"] = (
    coverage["patients_with_data"]
    / len(cohort) * 100
).round(2)

coverage.to_csv(
    RESULTS / "lab_patient_coverage.csv",
    index=False
)

print("\n--- PATIENT COVERAGE ---")
print(coverage.to_string(index=False))

# ==========================================
# 15. DESCRIPTIVE STATISTICS
# ==========================================

statistics = (
    final[feature_columns]
    .describe()
    .T
    .round(3)
)

statistics.to_csv(
    RESULTS / "lab_feature_statistics.csv"
)

print("\n--- FEATURE STATISTICS ---")
print(statistics.to_string())

# ==========================================
# 16. VALIDATION CHECKS
# ==========================================

assert len(final) == len(cohort)

assert final["stay_id"].is_unique

assert set(final["stay_id"]) == set(
    cohort["stay_id"]
)

assert len(feature_columns) == 55

for feature in LAB_MAP.values():

    observed = (
        final[f"{feature}_count"] > 0
    )

    assert (
        final.loc[
            observed, f"{feature}_min"
        ]
        <= final.loc[
            observed, f"{feature}_max"
        ]
    ).all()

    assert final.loc[
        ~observed, f"{feature}_mean"
    ].isna().all()

    assert final.loc[
        observed, f"{feature}_last"
    ].notna().all()

print("\nValidation checks: PASSED")

# ==========================================
# 17. SAVE FINAL LAB FEATURES
# ==========================================

final.to_csv(
    PROCESSED / "lab_features.csv",
    index=False
)

# ==========================================
# 18. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 70)
print("LAB FEATURE EXTRACTION SUMMARY")
print("=" * 70)

print("Eligible patients:", len(cohort))
print("Output patients:", len(final))
print("Laboratory tests:", len(LAB_MAP))
print("Generated features:", len(feature_columns))
print("Valid observations:", len(clean_labs))

print(
    "Patients with at least one lab test:",
    (
        final[
            [f"{f}_count" for f in LAB_MAP.values()]
        ].sum(axis=1) > 0
    ).sum()
)

print("\nGenerated files:")

print("data/processed/clean_labs.csv")
print("data/processed/lab_features.csv")
print("results/lab_item_verification.csv")
print("results/lab_unit_summary.csv")
print("results/lab_unexpected_units.csv")
print("results/lab_data_quality.csv")
print("results/lab_missingness.csv")
print("results/lab_patient_coverage.csv")
print("results/lab_feature_statistics.csv")

print("\n" + "=" * 70)
print("STEP 7 COMPLETED")
print("=" * 70)
