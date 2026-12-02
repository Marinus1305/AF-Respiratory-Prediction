
from pathlib import Path
import pandas as pd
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
print("STEP 9: HISTORICAL COMORBIDITY EXTRACTION")
print("=" * 70)

# ==========================================
# 2. LOAD COHORT
# ==========================================

cohort = pd.read_csv(
    PROCESSED / "cohort_with_af.csv",
    parse_dates=["intime", "prediction_time"]
)

assert cohort["stay_id"].is_unique
assert cohort["subject_id"].is_unique

print("\nEligible patients:", len(cohort))

# ==========================================
# 3. DEFINE ICD CODE MAPPINGS
# ==========================================

# Codes are stored without decimal points.

ICD_RULES = {

    "heart_failure": {
        9: (
            "428",
            "39891",
            "40201", "40211", "40291",
            "40401", "40403",
            "40411", "40413",
            "40491", "40493"
        ),
        10: (
            "I50",
            "I110",
            "I130",
            "I132"
        )
    },

    "copd": {
        9: ("491", "492", "496"),
        10: ("J41", "J42", "J43", "J44")
    },

    "ckd": {
        9: ("585",),
        10: ("N18",)
    },

    "diabetes": {
        9: ("250",),
        10: (
            "E08", "E09", "E10",
            "E11", "E13"
        )
    },

    "hypertension": {
        9: (
            "401", "402", "403",
            "404", "405"
        ),
        10: (
            "I10", "I11", "I12",
            "I13", "I15"
        )
    },

    "cad": {
        9: ("4140", "4142", "4143", "4144"),
        10: ("I251", "I257", "I2581", "I2582")
    }
}

# ==========================================
# 4. DUCKDB CONFIGURATION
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

con.register(
    "eligible_cohort",
    cohort[[
        "stay_id",
        "subject_id",
        "hadm_id",
        "intime"
    ]]
)

admissions_path = str(
    RAW / "hosp" / "admissions.csv.gz"
)

diagnoses_path = str(
    RAW / "hosp" / "diagnoses_icd.csv.gz"
)

# ==========================================
# 5. IDENTIFY PREVIOUS ADMISSIONS
# ==========================================

print("\nIdentifying previous hospital admissions...")

previous_query = """
SELECT
    c.stay_id,
    c.subject_id,
    c.hadm_id AS current_hadm_id,
    a.hadm_id AS previous_hadm_id,
    a.admittime,
    a.dischtime,
    c.intime

FROM read_csv_auto(
    ?,
    header = true
) a

INNER JOIN eligible_cohort c
    ON a.subject_id = c.subject_id

WHERE a.hadm_id <> c.hadm_id

    AND a.dischtime <= c.intime

    AND a.admittime < c.intime

    AND a.dischtime >= a.admittime
"""

previous = con.execute(
    previous_query,
    [admissions_path]
).fetchdf()

previous = previous.drop_duplicates(
    subset=["stay_id", "previous_hadm_id"]
)

print(
    "Previous admissions identified:",
    len(previous)
)

print(
    "Patients with previous admissions:",
    previous["stay_id"].nunique()
)

# ==========================================
# 6. EXTRACT HISTORICAL DIAGNOSES
# ==========================================

con.register(
    "previous_admissions",
    previous
)

diagnosis_query = """
SELECT
    p.stay_id,
    p.subject_id,
    p.current_hadm_id,
    p.previous_hadm_id,
    p.dischtime,
    p.intime,
    CAST(d.icd_code AS VARCHAR) AS icd_code,
    d.icd_version

FROM read_csv_auto(
    ?,
    header = true,
    types = {'icd_code': 'VARCHAR'}
) d

INNER JOIN previous_admissions p

    ON d.subject_id = p.subject_id

    AND d.hadm_id = p.previous_hadm_id
"""

historical = con.execute(
    diagnosis_query,
    [diagnoses_path]
).fetchdf()

con.close()

print(
    "Historical diagnosis records:",
    len(historical)
)

# ==========================================
# 7. CLEAN ICD CODES
# ==========================================

historical["clean_code"] = (
    historical["icd_code"]
    .astype("string")
    .str.upper()
    .str.strip()
    .str.replace(".", "", regex=False)
)

historical["icd_version"] = pd.to_numeric(
    historical["icd_version"],
    errors="coerce"
)

historical = historical.dropna(
    subset=["clean_code", "icd_version"]
)

historical = historical[
    historical["icd_version"].isin([9, 10])
].copy()

historical = historical.drop_duplicates(
    subset=[
        "stay_id",
        "previous_hadm_id",
        "clean_code",
        "icd_version"
    ]
)

print("\n--- HISTORICAL ICD VERSION COUNTS ---")

print(
    historical["icd_version"]
    .value_counts()
    .to_string()
)

# ==========================================
# 8. GENERATE HISTORICAL FEATURES
# ==========================================

final = cohort[["stay_id"]].copy()

matched_parts = []

for condition, rules in ICD_RULES.items():

    icd9_match = (
        (historical["icd_version"] == 9)
        & historical["clean_code"].str.startswith(
            rules[9],
            na=False
        )
    )

    icd10_match = (
        (historical["icd_version"] == 10)
        & historical["clean_code"].str.startswith(
            rules[10],
            na=False
        )
    )

    matched = historical[
        icd9_match | icd10_match
    ].copy()

    matched["condition"] = condition

    matched_parts.append(matched)

    patient_ids = set(matched["stay_id"])

    final[f"history_{condition}"] = (
        final["stay_id"]
        .isin(patient_ids)
        .astype(int)
    )

    print(f"\n--- {condition.upper()} ---")

    print(
        "Patients:",
        len(patient_ids)
    )

    print(
        "Matched historical diagnoses:",
        len(matched)
    )

    if not matched.empty:

        print(
            matched["clean_code"]
            .value_counts()
            .to_string()
        )

# ==========================================
# 9. HISTORICAL DATA AVAILABILITY
# ==========================================

previous_counts = (
    previous.groupby("stay_id")
    ["previous_hadm_id"]
    .nunique()
    .rename("previous_admission_count")
    .reset_index()
)

final = final.merge(
    previous_counts,
    on="stay_id",
    how="left",
    validate="one_to_one"
)

final["previous_admission_count"] = (
    final["previous_admission_count"]
    .fillna(0)
    .astype(int)
)

final["has_previous_admission"] = (
    final["previous_admission_count"] > 0
).astype(int)

final["historical_diagnoses_available"] = (
    final["stay_id"]
    .isin(historical["stay_id"])
    .astype(int)
)

# ==========================================
# 10. TOTAL COMORBIDITY COUNT
# ==========================================

condition_columns = [
    f"history_{condition}"
    for condition in ICD_RULES
]

final["comorbidity_count"] = (
    final[condition_columns]
    .sum(axis=1)
    .astype(int)
)

# This count is not a Charlson score.

# ==========================================
# 11. MATCHED ICD CODE SUMMARY
# ==========================================

matched_all = pd.concat(
    matched_parts,
    ignore_index=True
)

code_summary = (
    matched_all.groupby([
        "condition",
        "icd_version",
        "clean_code"
    ])
    .agg(
        diagnosis_records=("stay_id", "size"),
        patients=("stay_id", "nunique")
    )
    .reset_index()
)

code_summary.to_csv(
    RESULTS / "comorbidity_code_summary.csv",
    index=False
)

print("\n--- MATCHED ICD CODE SUMMARY ---")
print(code_summary.to_string(index=False))

# ==========================================
# 12. COMORBIDITY PREVALENCE
# ==========================================

summary = pd.DataFrame({
    "condition": list(ICD_RULES.keys()),

    "patients_with_documented_history": [
        int(final[col].sum())
        for col in condition_columns
    ],

    "total_patients": len(final)
})

summary["prevalence_pct"] = (
    summary["patients_with_documented_history"]
    / len(final) * 100
).round(2)

summary.to_csv(
    RESULTS / "comorbidity_summary.csv",
    index=False
)

print("\n--- DOCUMENTED COMORBIDITIES ---")
print(summary.to_string(index=False))

# ==========================================
# 13. AF SUBGROUP COMPARISON
# ==========================================

analysis = cohort[[
    "stay_id",
    "af_group",
    "resp_deterioration"
]].merge(
    final,
    on="stay_id",
    how="left",
    validate="one_to_one"
)

group_summary = (
    analysis.groupby("af_group")
    [condition_columns]
    .sum()
    .T
)

group_summary.to_csv(
    RESULTS / "comorbidities_by_af_group.csv"
)

print("\n--- COMORBIDITIES BY AF GROUP ---")
print(group_summary.to_string())

# ==========================================
# 14. VALIDATION CHECKS
# ==========================================

assert len(final) == len(cohort)

assert final["stay_id"].is_unique

assert set(final["stay_id"]) == set(
    cohort["stay_id"]
)

assert (
    historical["previous_hadm_id"]
    != historical["current_hadm_id"]
).all()

assert (
    historical["dischtime"]
    <= historical["intime"]
).all()

assert (
    final["comorbidity_count"]
    .between(0, 6)
    .all()
)

for col in condition_columns:

    assert final[col].isin([0, 1]).all()

    assert (
        final.loc[
            final["historical_diagnoses_available"] == 0,
            col
        ] == 0
    ).all()

assert final.notna().all().all()

print("\nValidation checks: PASSED")

# ==========================================
# 15. SAVE FINAL FEATURES
# ==========================================

final.to_csv(
    PROCESSED / "comorbidity_features.csv",
    index=False
)

# ==========================================
# 16. HISTORICAL DATA COVERAGE SUMMARY
# ==========================================

coverage = pd.DataFrame({
    "metric": [
        "Eligible patients",
        "Patients with previous admissions",
        "Patients without previous admissions",
        "Patients with historical diagnoses",
        "Patients with at least one comorbidity",
        "Historical diagnosis records",
        "Generated features"
    ],

    "value": [
        len(final),
        final["has_previous_admission"].sum(),
        (final["has_previous_admission"] == 0).sum(),
        final["historical_diagnoses_available"].sum(),
        (final["comorbidity_count"] > 0).sum(),
        len(historical),
        len(final.columns) - 1
    ]
})

coverage.to_csv(
    RESULTS / "comorbidity_coverage.csv",
    index=False
)

print("\n" + "=" * 70)
print("COMORBIDITY FEATURE SUMMARY")
print("=" * 70)

print(coverage.to_string(index=False))

print("\n--- COMORBIDITY COUNT DISTRIBUTION ---")

print(
    final["comorbidity_count"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nGenerated files:")

print("data/processed/comorbidity_features.csv")
print("results/comorbidity_summary.csv")
print("results/comorbidity_code_summary.csv")
print("results/comorbidities_by_af_group.csv")
print("results/comorbidity_coverage.csv")

print("\n" + "=" * 70)
print("STEP 9 COMPLETED")
print("=" * 70)
