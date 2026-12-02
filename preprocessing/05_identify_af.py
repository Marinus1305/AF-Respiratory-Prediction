
from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

AF_ITEM_ID = 220048

AF_LABEL = "af (atrial fibrillation)"

print("=" * 70)
print("STEP 5: AF IDENTIFICATION")
print("=" * 70)

# ==========================================
# 2. LOAD ELIGIBLE COHORT
# ==========================================

cohort = pd.read_csv(
    PROCESSED / "cohort_with_outcomes.csv",
    parse_dates=[
        "intime",
        "outtime",
        "prediction_time",
        "feature_start",
        "feature_end"
    ]
)

cohort_ids = set(cohort["stay_id"])

print("\nEligible patients:", len(cohort))

# ==========================================
# 3. LOAD HEART RHYTHM RECORDS
# ==========================================

rhythm_parts = []

for chunk in pd.read_csv(
    RAW / "icu" / "chartevents.csv.gz",
    usecols=[
        "stay_id",
        "itemid",
        "charttime",
        "storetime",
        "value"
    ],
    dtype={"value": "string"},
    chunksize=500000
):

    selected = chunk[
        (chunk["itemid"] == AF_ITEM_ID)
        & chunk["stay_id"].isin(cohort_ids)
    ].copy()

    if not selected.empty:
        rhythm_parts.append(selected)

if not rhythm_parts:
    raise ValueError(
        "No heart rhythm records found."
    )

rhythm = pd.concat(
    rhythm_parts,
    ignore_index=True
)

print(
    "Total heart rhythm observations:",
    len(rhythm)
)

# ==========================================
# 4. CLEAN HEART RHYTHM RECORDS
# ==========================================

rhythm["charttime"] = pd.to_datetime(
    rhythm["charttime"],
    errors="coerce"
)

rhythm["storetime"] = pd.to_datetime(
    rhythm["storetime"],
    errors="coerce"
)

rhythm["clean_value"] = (
    rhythm["value"]
    .str.strip()
    .str.lower()
)

rhythm = rhythm.dropna(
    subset=[
        "charttime",
        "clean_value"
    ]
)

invalid_values = [
    "",
    "unknown",
    "unable to assess",
    "not assessed",
    "none",
    "[missing]"
]

rhythm = rhythm[
    ~rhythm["clean_value"].isin(
        invalid_values
    )
].copy()

# ==========================================
# 5. RESTRICT TO FIRST 24 HOURS
# ==========================================

rhythm = rhythm.merge(
    cohort[[
        "stay_id",
        "intime",
        "prediction_time"
    ]],
    on="stay_id",
    how="inner",
    validate="many_to_one"
)

rhythm = rhythm[
    (rhythm["charttime"] >= rhythm["intime"])
    & (
        rhythm["charttime"]
        < rhythm["prediction_time"]
    )
].copy()

print(
    "Rhythm observations in first 24 hours:",
    len(rhythm)
)

# Ensure the measurements were documented
# before the prediction time.

late_documentation = (
    rhythm["storetime"]
    >= rhythm["prediction_time"]
)

print(
    "Late-documented observations excluded:",
    late_documentation.sum()
)

print(
    "Observations with missing storetime:",
    rhythm["storetime"].isna().sum()
)

rhythm = rhythm[
    rhythm["storetime"].notna()
    & (
        rhythm["storetime"]
        < rhythm["prediction_time"]
    )
].copy()

# Remove duplicate observations.

rhythm = rhythm.drop_duplicates(
    subset=[
        "stay_id",
        "charttime",
        "clean_value"
    ]
)

# ==========================================
# 6. IDENTIFY AF OBSERVATIONS
# ==========================================

rhythm["is_af"] = (
    rhythm["clean_value"] == AF_LABEL
).astype(int)

rhythm["hour_from_admission"] = (
    (
        rhythm["charttime"]
        - rhythm["intime"]
    ).dt.total_seconds() / 3600
)

rhythm["hour_bin"] = np.floor(
    rhythm["hour_from_admission"]
).astype(int)

print("\n--- RHYTHM VALUE DISTRIBUTION ---")

print(
    rhythm["clean_value"]
    .value_counts()
    .to_string()
)

# ==========================================
# 7. CALCULATE PATIENT-LEVEL AF FEATURES
# ==========================================

af_features = (
    rhythm.groupby("stay_id")
    .agg(
        rhythm_record_count=(
            "is_af", "size"
        ),
        af_record_count=(
            "is_af", "sum"
        ),
        af_burden=(
            "is_af", "mean"
        ),
        rhythm_coverage_hours=(
            "hour_bin", "nunique"
        )
    )
    .reset_index()
)

af_features["af_status"] = (
    af_features["af_record_count"] > 0
).astype(int)

cohort = cohort.merge(
    af_features,
    on="stay_id",
    how="left",
    validate="one_to_one"
)

# ==========================================
# 8. HANDLE MISSING RHYTHM INFORMATION
# ==========================================

cohort["rhythm_missing"] = (
    cohort["rhythm_record_count"].isna()
).astype(int)

count_columns = [
    "rhythm_record_count",
    "af_record_count",
    "rhythm_coverage_hours"
]

for col in count_columns:

    cohort[col] = (
        cohort[col]
        .fillna(0)
        .astype(int)
    )

# Do not automatically classify patients
# with missing rhythm information as non-AF.

cohort["af_status"] = (
    cohort["af_status"].astype("Int64")
)

# ==========================================
# 9. LOAD HISTORICAL DIAGNOSES
# ==========================================

diagnoses = pd.read_csv(
    RAW / "hosp" / "diagnoses_icd.csv.gz",
    usecols=[
        "subject_id",
        "hadm_id",
        "icd_code",
        "icd_version"
    ],
    dtype={"icd_code": "string"}
)

admissions = pd.read_csv(
    RAW / "hosp" / "admissions.csv.gz",
    usecols=[
        "subject_id",
        "hadm_id",
        "admittime",
        "dischtime"
    ],
    parse_dates=[
        "admittime",
        "dischtime"
    ]
)

# ==========================================
# 10. IDENTIFY HISTORICAL AF ICD CODES
# ==========================================

diagnoses["clean_code"] = (
    diagnoses["icd_code"]
    .str.upper()
    .str.strip()
    .str.replace(".", "", regex=False)
)

# ICD-9: 427.31
# ICD-10: AF-related I48 codes.
# Exclude explicit atrial flutter codes.

icd9_af = (
    (diagnoses["icd_version"] == 9)
    & (diagnoses["clean_code"] == "42731")
)

icd10_af = (
    (diagnoses["icd_version"] == 10)
    & (
        diagnoses["clean_code"].str.startswith(
            ("I480", "I481", "I482"),
            na=False
        )
        | diagnoses["clean_code"].eq(
            "I4891"
        ).fillna(False)
    )
)

af_diagnoses = diagnoses[
    icd9_af | icd10_af
].copy()

print("\n--- AF DIAGNOSIS CODES ---")

print(
    af_diagnoses["clean_code"]
    .value_counts()
    .to_string()
)

# ==========================================
# 11. RESTRICT TO PREVIOUS ADMISSIONS
# ==========================================

historical = af_diagnoses.merge(
    admissions,
    on=["subject_id", "hadm_id"],
    how="inner",
    validate="many_to_one"
)

historical = historical.merge(
    cohort[[
        "subject_id",
        "hadm_id",
        "intime"
    ]].rename(
        columns={
            "hadm_id": "current_hadm_id"
        }
    ),
    on="subject_id",
    how="inner"
)

historical = historical[
    (
        historical["hadm_id"]
        != historical["current_hadm_id"]
    )
    & (
        historical["dischtime"]
        <= historical["intime"]
    )
].copy()

known_af_ids = set(
    historical["subject_id"]
)

cohort["known_af"] = (
    cohort["subject_id"]
    .isin(known_af_ids)
    .astype(int)
)

# Missing documented history does not prove
# that AF is clinically new-onset.

cohort["af_without_known_history"] = (
    (cohort["af_status"] == 1)
    & (cohort["known_af"] == 0)
).astype("Int64")

# ==========================================
# 12. CREATE AF SUBGROUPS
# ==========================================

cohort["af_group"] = "Unknown rhythm"

cohort.loc[
    cohort["af_status"] == 0,
    "af_group"
] = "Non-AF"

cohort.loc[
    cohort["af_status"] == 1,
    "af_group"
] = "AF"

print("\n--- AF GROUP DISTRIBUTION ---")

print(
    cohort["af_group"]
    .value_counts()
    .to_string()
)

# ==========================================
# 13. GROUP-LEVEL FEASIBILITY ANALYSIS
# ==========================================

summary = (
    cohort.groupby("af_group")
    .agg(
        patients=(
            "stay_id", "count"
        ),
        deterioration_events=(
            "resp_deterioration", "sum"
        ),
        imv_events=(
            "imv_outcome", "sum"
        ),
        niv_events=(
            "niv_outcome", "sum"
        ),
        expanded_events=(
            "expanded_outcome", "sum"
        ),
        mean_age=(
            "age", "mean"
        ),
        mean_af_burden=(
            "af_burden", "mean"
        ),
        mean_rhythm_records=(
            "rhythm_record_count", "mean"
        ),
        mean_rhythm_coverage=(
            "rhythm_coverage_hours", "mean"
        ),
        known_af_patients=(
            "known_af", "sum"
        )
    )
    .reset_index()
)

summary["no_deterioration"] = (
    summary["patients"]
    - summary["deterioration_events"]
)

summary["deterioration_rate_pct"] = (
    summary["deterioration_events"]
    / summary["patients"]
    * 100
)

summary = summary.round(3)

print("\n" + "=" * 70)
print("AF FEASIBILITY SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

# ==========================================
# 14. AF BURDEN DISTRIBUTION
# ==========================================

af_patients = cohort[
    cohort["af_status"] == 1
]

print("\n--- AF BURDEN STATISTICS ---")

print(
    af_patients["af_burden"]
    .describe()
    .round(3)
)

print(
    "\nAF patients with documented history:",
    af_patients["known_af"].sum()
)

print(
    "AF patients without documented history:",
    af_patients[
        "af_without_known_history"
    ].sum()
)

print(
    "Patients with unknown rhythm:",
    cohort["rhythm_missing"].sum()
)

# ==========================================
# 15. CROSS-TABULATION
# ==========================================

cross_table = pd.crosstab(
    cohort["af_group"],
    cohort["resp_deterioration"]
).reindex(
    index=["AF", "Non-AF", "Unknown rhythm"],
    columns=[0, 1],
    fill_value=0
)

cross_table.columns = [
    "No deterioration",
    "Deterioration"
]

print("\n--- AF VS DETERIORATION ---")

print(cross_table.to_string())

# ==========================================
# 16. VALIDATION CHECKS
# ==========================================

assert cohort["stay_id"].is_unique
assert cohort["subject_id"].is_unique

assert (
    rhythm["hour_from_admission"]
    .between(0, 24, inclusive="left")
    .all()
)

assert (
    cohort["af_burden"]
    .dropna()
    .between(0, 1)
    .all()
)

assert (
    cohort["af_record_count"]
    <= cohort["rhythm_record_count"]
).all()

assert (
    cohort.loc[
        cohort["af_status"] == 1,
        "af_record_count"
    ] > 0
).all()

assert cohort.loc[
    cohort["rhythm_missing"] == 1,
    "af_status"
].isna().all()

assert (
    summary["patients"].sum()
    == len(cohort)
)

print("\nValidation checks: PASSED")

# ==========================================
# 17. SAVE OUTPUTS
# ==========================================

cohort.to_csv(
    PROCESSED / "cohort_with_af.csv",
    index=False
)

summary.to_csv(
    RESULTS / "af_feasibility_summary.csv",
    index=False
)

cross_table.to_csv(
    RESULTS / "af_outcome_crosstab.csv"
)

# ==========================================
# 18. RESEARCH FEASIBILITY CHECK
# ==========================================

af_events = int(
    af_patients["resp_deterioration"].sum()
)

print("\n--- RESEARCH FEASIBILITY ---")

print("AF patients:", len(af_patients))
print("AF deterioration events:", af_events)

if af_events < 150:

    print(
        "Insufficient AF events for "
        "reliable research model evaluation."
    )

    print(
        "Continue pipeline development "
        "using the demo dataset."
    )

    print(
        "Full MIMIC-IV data is required "
        "for the final feasibility assessment."
    )

else:

    print(
        "Initial AF event-count "
        "feasibility criterion satisfied."
    )

print("\nGenerated files:")

print("data/processed/cohort_with_af.csv")
print("results/af_feasibility_summary.csv")
print("results/af_outcome_crosstab.csv")

print("\n" + "=" * 70)
print("STEP 5 COMPLETED")
print("=" * 70)
