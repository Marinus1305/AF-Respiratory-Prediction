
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
print("STEP 6: VITAL SIGN FEATURE EXTRACTION")
print("=" * 70)

# ==========================================
# 2. LOAD COHORT
# ==========================================

cohort = pd.read_csv(
    PROCESSED / "cohort_with_af.csv",
    parse_dates=["intime", "prediction_time"]
)

assert cohort["stay_id"].is_unique

print("\nEligible patients:", len(cohort))

# ==========================================
# 3. VITAL ITEM MAPPING
# ==========================================

ITEM_MAP = {
    220045: "hr",
    220210: "rr",
    224690: "rr",
    220277: "spo2",
    220050: "sbp",
    220179: "sbp",
    220051: "dbp",
    220180: "dbp",
    220052: "map",
    220181: "map",
    223835: "fio2",
    223761: "temperature_f",
    223762: "temperature_c",
    220739: "gcs_eye",
    223901: "gcs_motor",
    223900: "gcs_verbal",
    226512: "weight",
    224639: "weight"
}

# Expected labels used for verification.

EXPECTED_LABELS = {
    220045: "heart rate",
    220210: "respiratory rate",
    224690: "respiratory rate",
    220277: "o2 saturation",
    220050: "systolic",
    220179: "systolic",
    220051: "diastolic",
    220180: "diastolic",
    220052: "mean",
    220181: "mean",
    223835: "o2",
    223761: "temperature",
    223762: "temperature",
    220739: "eye",
    223901: "motor",
    223900: "verbal",
    226512: "weight",
    224639: "weight"
}

items = pd.read_csv(
    RAW / "icu" / "d_items.csv.gz"
)

verified = items[
    items["itemid"].isin(ITEM_MAP)
][[
    "itemid",
    "label",
    "unitname",
    "linksto"
]].copy()

verified["feature"] = (
    verified["itemid"].map(ITEM_MAP)
)

print("\n--- ITEM ID VERIFICATION ---")
print(verified.to_string(index=False))

verified.to_csv(
    RESULTS / "vital_item_verification.csv",
    index=False
)

missing_ids = set(ITEM_MAP) - set(
    verified["itemid"]
)

if missing_ids:
    raise ValueError(
        f"Missing item IDs: {missing_ids}"
    )

for row in verified.itertuples(index=False):

    expected = EXPECTED_LABELS[row.itemid]

    label = str(row.label).lower()

    if expected not in label:
        raise ValueError(
            f"Unexpected item label: "
            f"{row.itemid} = {row.label}"
        )

    if row.linksto != "chartevents":
        raise ValueError(
            f"Wrong source table: {row.itemid}"
        )

# ==========================================
# 4. DUCKDB EXTRACTION
# ==========================================

con = duckdb.connect()

# Adjust these settings for the full
# dataset according to available RAM.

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
    "intime",
    "prediction_time"
]].copy()

con.register(
    "eligible_cohort",
    cohort_keys
)

ids = ",".join(
    str(i) for i in ITEM_MAP
)

chart_path = str(
    RAW / "icu" / "chartevents.csv.gz"
)

print("\nExtracting measurements using DuckDB...")

query = f"""
WITH filtered AS (
    SELECT
        c.stay_id,
        c.itemid,
        TRY_CAST(
            c.charttime AS TIMESTAMP
        ) AS charttime,
        TRY_CAST(
            c.storetime AS TIMESTAMP
        ) AS storetime,
        TRY_CAST(
            c.valuenum AS DOUBLE
        ) AS valuenum,
        c.valueuom,
        e.intime,
        e.prediction_time

    FROM read_csv_auto(
        ?,
        header = true
    ) c

    INNER JOIN eligible_cohort e
        ON c.stay_id = e.stay_id

    WHERE c.itemid IN ({ids})
)
SELECT *
FROM filtered
WHERE charttime >= intime
  AND charttime < prediction_time
  AND storetime < prediction_time
  AND valuenum IS NOT NULL
"""

vitals = con.execute(
    query,
    [chart_path]
).fetchdf()

con.close()

print(
    "Extracted numeric observations:",
    len(vitals)
)

if vitals.empty:
    raise ValueError(
        "No valid vital measurements found."
    )

# ==========================================
# 5. MAP ITEM IDs TO FEATURES
# ==========================================

vitals["feature"] = (
    vitals["itemid"].map(ITEM_MAP)
)

vitals["value"] = pd.to_numeric(
    vitals["valuenum"],
    errors="coerce"
)

vitals = vitals.drop_duplicates(
    subset=[
        "stay_id",
        "itemid",
        "charttime",
        "value"
    ]
).copy()

print("\n--- RAW FEATURE COUNTS ---")

print(
    vitals["feature"]
    .value_counts()
    .to_string()
)

# ==========================================
# 6. NORMALIZE UNITS
# ==========================================

# Temperature: Fahrenheit to Celsius

temp_f = (
    vitals["feature"] == "temperature_f"
)

vitals.loc[temp_f, "value"] = (
    vitals.loc[temp_f, "value"] - 32
) * 5 / 9

vitals.loc[
    temp_f, "feature"
] = "temperature_c"

vitals.loc[
    vitals["feature"] == "temperature_c",
    "feature"
] = "temperature"

# FiO2: normalize to fraction (0.21 to 1)

fio2_percent = (
    (vitals["feature"] == "fio2")
    & (vitals["value"] >= 20)
    & (vitals["value"] <= 100)
)

vitals.loc[
    fio2_percent,
    "value"
] = (
    vitals.loc[
        fio2_percent,
        "value"
    ] / 100
)

# ==========================================
# 7. PHYSIOLOGICAL RANGE CHECKS
# ==========================================

# Broad research cleaning ranges.
# These are not diagnostic thresholds.

VALID_RANGES = {
    "hr": (20, 300),
    "rr": (1, 100),
    "spo2": (0, 100),
    "sbp": (30, 300),
    "dbp": (10, 200),
    "map": (20, 250),
    "fio2": (0.20, 1.0),
    "temperature": (25, 45),
    "gcs_eye": (1, 4),
    "gcs_motor": (1, 6),
    "gcs_verbal": (1, 5),
    "weight": (20, 350)
}

quality_summary = []

clean_parts = []

for feature, limits in VALID_RANGES.items():

    subset = vitals[
        vitals["feature"] == feature
    ].copy()

    valid = subset["value"].between(
        limits[0],
        limits[1]
    )

    quality_summary.append({
        "feature": feature,
        "raw_observations": len(subset),
        "valid_observations": int(valid.sum()),
        "invalid_observations": int(
            (~valid).sum()
        ),
        "patients_with_valid_data": (
            subset.loc[
                valid, "stay_id"
            ].nunique()
        )
    })

    clean_parts.append(
        subset.loc[valid]
    )

vitals = pd.concat(
    clean_parts,
    ignore_index=True
)

quality = pd.DataFrame(
    quality_summary
)

print("\n--- DATA QUALITY SUMMARY ---")
print(quality.to_string(index=False))

quality.to_csv(
    RESULTS / "vital_data_quality.csv",
    index=False
)

# ==========================================
# 8. CREATE HOURLY BINS
# ==========================================

vitals["hour_from_admission"] = (
    (
        vitals["charttime"]
        - vitals["intime"]
    ).dt.total_seconds() / 3600
)

vitals["hour_bin"] = np.floor(
    vitals["hour_from_admission"]
).astype(int)

assert vitals["hour_bin"].between(
    0, 23
).all()

assert (
    vitals["storetime"]
    < vitals["prediction_time"]
).all()

# ==========================================
# 9. HOURLY MEDIAN AGGREGATION
# ==========================================

hourly = (
    vitals.groupby([
        "stay_id",
        "hour_bin",
        "feature"
    ])["value"]
    .median()
    .reset_index()
)

hourly = hourly.pivot(
    index=["stay_id", "hour_bin"],
    columns="feature",
    values="value"
).reset_index()

hourly.columns.name = None

# Ensure missing measurements do not
# cause missing-column errors.

for feature in VALID_RANGES:

    if feature not in hourly.columns:
        hourly[feature] = np.nan

print(
    "\nHourly measurement rows:",
    len(hourly)
)

# ==========================================
# 10. DERIVED CLINICAL FEATURES
# ==========================================

# Shock index = heart rate / systolic BP

hourly["shock_index"] = (
    hourly["hr"]
    / hourly["sbp"].replace(0, np.nan)
)

# SpO2 / FiO2 ratio
# FiO2 must be expressed as a fraction.

hourly["sf_ratio"] = (
    hourly["spo2"]
    / hourly["fio2"].replace(0, np.nan)
)

# GCS total only when all three
# components are available in an hour.

hourly["gcs_total"] = hourly[[
    "gcs_eye",
    "gcs_motor",
    "gcs_verbal"
]].sum(
    axis=1,
    min_count=3
)

hourly.to_csv(
    PROCESSED / "hourly_vitals.csv",
    index=False
)

# ==========================================
# 11. STANDARD PATIENT-LEVEL FEATURES
# ==========================================

features = (
    hourly.groupby("stay_id")
    .agg(
        hr_mean=("hr", "mean"),
        hr_sd=("hr", "std"),
        hr_min=("hr", "min"),
        hr_max=("hr", "max"),

        rr_mean=("rr", "mean"),
        rr_max=("rr", "max"),
        rr_sd=("rr", "std"),

        spo2_min=("spo2", "min"),
        spo2_mean=("spo2", "mean"),

        sbp_min=("sbp", "min"),
        sbp_mean=("sbp", "mean"),

        map_mean=("map", "mean"),

        shock_index_max=(
            "shock_index", "max"
        ),

        fio2_max=("fio2", "max"),

        sf_ratio_min=("sf_ratio", "min"),

        gcs_total_min=("gcs_total", "min"),
        gcs_motor_min=("gcs_motor", "min"),

        temperature_min=(
            "temperature", "min"
        ),

        temperature_max=(
            "temperature", "max"
        ),

        weight_kg=("weight", "median"),

        hr_observed_hours=("hr", "count"),
        rr_observed_hours=("rr", "count"),

        spo2_observed_hours=(
            "spo2", "count"
        )
    )
    .reset_index()
)

# ==========================================
# 12. RHYTHM-ROBUST HEART RATE FEATURES
# ==========================================

hr_data = hourly.dropna(
    subset=["hr"]
).copy()

robust_hr = (
    hr_data.groupby("stay_id")
    .agg(
        hr_median=("hr", "median"),

        hr_q25=(
            "hr",
            lambda x: x.quantile(0.25)
        ),

        hr_q75=(
            "hr",
            lambda x: x.quantile(0.75)
        ),

        hr_fraction_above_110=(
            "hr",
            lambda x: (x > 110).mean()
        )
    )
    .reset_index()
)

robust_hr["hr_iqr"] = (
    robust_hr["hr_q75"]
    - robust_hr["hr_q25"]
)

# Initial patient-specific baseline:
# Median HR within first 4 hours.

first4 = (
    hr_data[
        hr_data["hour_bin"] < 4
    ]
    .groupby("stay_id")["hr"]
    .median()
    .rename("hr_first4h_median")
    .reset_index()
)

# Remaining observation window:
# Median HR between hours 4 and 24.

later_hr = (
    hr_data[
        hr_data["hour_bin"] >= 4
    ]
    .groupby("stay_id")["hr"]
    .median()
    .rename("hr_later_median")
    .reset_index()
)

robust_hr = robust_hr.merge(
    first4,
    on="stay_id",
    how="left"
)

robust_hr = robust_hr.merge(
    later_hr,
    on="stay_id",
    how="left"
)

robust_hr["hr_change_from_baseline"] = (
    robust_hr["hr_later_median"]
    - robust_hr["hr_first4h_median"]
)

robust_hr = robust_hr.drop(
    columns=[
        "hr_q25",
        "hr_q75",
        "hr_later_median"
    ]
)

features = features.merge(
    robust_hr,
    on="stay_id",
    how="left",
    validate="one_to_one"
)

# ==========================================
# 13. RETAIN EVERY ELIGIBLE PATIENT
# ==========================================

final = cohort[["stay_id"]].merge(
    features,
    on="stay_id",
    how="left",
    validate="one_to_one"
)

# Preserve missing values.
# Imputation will be performed after
# splitting the full modelling dataset.

final.to_csv(
    PROCESSED / "vital_features.csv",
    index=False
)

# ==========================================
# 14. FEATURE MISSINGNESS SUMMARY
# ==========================================

feature_columns = [
    c for c in final.columns
    if c != "stay_id"
]

missingness = pd.DataFrame({
    "feature": feature_columns,
    "non_missing": [
        final[c].notna().sum()
        for c in feature_columns
    ],
    "missing": [
        final[c].isna().sum()
        for c in feature_columns
    ],
    "missing_pct": [
        round(final[c].isna().mean() * 100, 2)
        for c in feature_columns
    ]
})

missingness = missingness.sort_values(
    "missing_pct",
    ascending=False
)

missingness.to_csv(
    RESULTS / "vital_missingness.csv",
    index=False
)

print("\n--- FEATURE MISSINGNESS ---")

print(
    missingness.to_string(index=False)
)

# ==========================================
# 15. FEATURE STATISTICS
# ==========================================

statistics = (
    final[feature_columns]
    .describe()
    .T
    .round(3)
)

statistics.to_csv(
    RESULTS / "vital_feature_statistics.csv"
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

assert (
    final["hr_fraction_above_110"]
    .dropna()
    .between(0, 1)
    .all()
)

assert (
    final["hr_iqr"]
    .dropna() >= 0
).all()

assert (
    final["fio2_max"]
    .dropna()
    .between(0.20, 1.0)
    .all()
)

assert (
    final["hr_observed_hours"]
    .dropna()
    .between(0, 24)
    .all()
)

assert (
    final["hr_min"]
    .dropna()
    <= final.loc[
        final["hr_min"].notna(),
        "hr_max"
    ]
).all()

print("\nValidation checks: PASSED")

# ==========================================
# 17. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 70)
print("VITAL FEATURE EXTRACTION SUMMARY")
print("=" * 70)

print("Eligible patients:", len(cohort))
print("Output patients:", len(final))

print(
    "Generated feature columns:",
    len(feature_columns)
)

print(
    "Patients with heart rate data:",
    final["hr_mean"].notna().sum()
)

print(
    "Patients with respiratory rate data:",
    final["rr_mean"].notna().sum()
)

print(
    "Patients with SpO2 data:",
    final["spo2_mean"].notna().sum()
)

print("\nGenerated files:")

print("data/processed/hourly_vitals.csv")
print("data/processed/vital_features.csv")
print("results/vital_item_verification.csv")
print("results/vital_data_quality.csv")
print("results/vital_missingness.csv")
print("results/vital_feature_statistics.csv")

print("\n" + "=" * 70)
print("STEP 6 COMPLETED")
print("=" * 70)
