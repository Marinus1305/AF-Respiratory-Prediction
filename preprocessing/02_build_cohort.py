
from pathlib import Path
import pandas as pd

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("STEP 2: INITIAL ICU COHORT SELECTION")
print("=" * 70)

# ==========================================
# 2. LOAD DATASETS
# ==========================================

patients = pd.read_csv(
    RAW_DIR / "hosp" / "patients.csv.gz",
    usecols=[
        "subject_id",
        "gender",
        "anchor_age",
        "anchor_year"
    ]
)

admissions = pd.read_csv(
    RAW_DIR / "hosp" / "admissions.csv.gz",
    usecols=[
        "subject_id",
        "hadm_id",
        "admittime",
        "admission_type"
    ]
)

icustays = pd.read_csv(
    RAW_DIR / "icu" / "icustays.csv.gz"
)

print("\n--- RAW DATASET ---")
print("Patients:", patients["subject_id"].nunique())
print("Hospital admissions:", len(admissions))
print("ICU stays:", len(icustays))

# ==========================================
# 3. CONVERT DATETIME COLUMNS
# ==========================================

icustays["intime"] = pd.to_datetime(
    icustays["intime"], errors="coerce"
)

icustays["outtime"] = pd.to_datetime(
    icustays["outtime"], errors="coerce"
)

admissions["admittime"] = pd.to_datetime(
    admissions["admittime"], errors="coerce"
)

# ==========================================
# 4. MERGE TABLES
# ==========================================

cohort = icustays.merge(
    patients,
    on="subject_id",
    how="left",
    validate="many_to_one"
)

cohort = cohort.merge(
    admissions,
    on=["subject_id", "hadm_id"],
    how="left",
    validate="many_to_one"
)

initial_count = len(cohort)

print("\n--- MERGED DATA ---")
print("Total ICU stays:", initial_count)

# ==========================================
# 5. CALCULATE AGE AT ICU ADMISSION
# ==========================================

cohort["age"] = (
    cohort["anchor_age"]
    + cohort["intime"].dt.year
    - cohort["anchor_year"]
)

# ==========================================
# 6. CALCULATE ICU DURATION
# ==========================================

cohort["icu_duration_hours"] = (
    cohort["outtime"] - cohort["intime"]
).dt.total_seconds() / 3600

# ==========================================
# 7. SELECT FIRST ICU STAY PER PATIENT
# ==========================================

cohort = (
    cohort.sort_values(
        ["subject_id", "intime", "stay_id"]
    )
    .drop_duplicates(
        subset="subject_id",
        keep="first"
    )
    .copy()
)

first_stay_count = len(cohort)

print("\n--- COHORT SELECTION ---")

print(
    "After selecting first ICU stay:",
    first_stay_count
)

print(
    "Repeated ICU stays excluded:",
    initial_count - first_stay_count
)

# ==========================================
# 8. REMOVE INVALID RECORDS
# ==========================================

cohort = cohort.dropna(
    subset=[
        "age",
        "intime",
        "outtime",
        "icu_duration_hours"
    ]
)

cohort = cohort[
    cohort["icu_duration_hours"] > 0
].copy()

valid_count = len(cohort)

print("After removing invalid records:", valid_count)

# ==========================================
# 9. SELECT ADULT PATIENTS
# ==========================================

cohort = cohort[
    cohort["age"] >= 18
].copy()

adult_count = len(cohort)

print("After selecting adults:", adult_count)

print(
    "Patients below 18 excluded:",
    valid_count - adult_count
)

# ==========================================
# 10. SELECT ICU STAYS >= 24 HOURS
# ==========================================

cohort = cohort[
    cohort["icu_duration_hours"] >= 24
].copy()

duration_count = len(cohort)

print(
    "After requiring ICU stay >= 24 hours:",
    duration_count
)

print(
    "Short ICU stays excluded:",
    adult_count - duration_count
)

# ==========================================
# 11. DEFINE PREDICTION WINDOWS
# ==========================================

cohort["feature_start"] = cohort["intime"]

cohort["feature_end"] = (
    cohort["intime"]
    + pd.Timedelta(hours=24)
)

cohort["prediction_time"] = cohort["feature_end"]

cohort["outcome_start"] = cohort["prediction_time"]

cohort["outcome_end"] = (
    cohort["intime"]
    + pd.Timedelta(hours=72)
)

# Laboratory feature window begins 6 hours
# before ICU admission.

cohort["lab_feature_start"] = (
    cohort["intime"]
    - pd.Timedelta(hours=6)
)

# Actual ICU observation endpoint

cohort["observation_end"] = cohort[
    ["outtime", "outcome_end"]
].min(axis=1)

# ==========================================
# 12. SELECT REQUIRED COLUMNS
# ==========================================

columns = [
    "subject_id",
    "hadm_id",
    "stay_id",
    "age",
    "gender",
    "admission_type",
    "first_careunit",
    "last_careunit",
    "intime",
    "outtime",
    "icu_duration_hours",
    "feature_start",
    "feature_end",
    "prediction_time",
    "outcome_start",
    "outcome_end",
    "lab_feature_start",
    "observation_end"
]

cohort = cohort[columns].reset_index(drop=True)

# ==========================================
# 13. VALIDATION CHECKS
# ==========================================

assert cohort["subject_id"].is_unique
assert cohort["stay_id"].is_unique

assert (cohort["age"] >= 18).all()

assert (
    cohort["icu_duration_hours"] >= 24
).all()

assert (
    cohort["prediction_time"] <= cohort["outtime"]
).all()

assert (
    cohort["feature_end"] == cohort["outcome_start"]
).all()

# ==========================================
# 14. SAVE INITIAL COHORT
# ==========================================

output_file = OUTPUT_DIR / "cohort_initial.csv"

cohort.to_csv(
    output_file,
    index=False
)

# ==========================================
# 15. COHORT SELECTION SUMMARY
# ==========================================

summary = pd.DataFrame({
    "stage": [
        "Initial ICU stays",
        "First ICU stay per patient",
        "Valid records",
        "Adult patients",
        "ICU stay >= 24 hours"
    ],
    "count": [
        initial_count,
        first_stay_count,
        valid_count,
        adult_count,
        duration_count
    ]
})

summary.to_csv(
    RESULTS_DIR / "cohort_selection_summary.csv",
    index=False
)

# ==========================================
# 16. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 70)
print("INITIAL COHORT SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print("\nFinal initial cohort:", len(cohort))

print(
    "Unique patients:",
    cohort["subject_id"].nunique()
)

print("\n--- AGE DISTRIBUTION ---")
print(cohort["age"].describe().round(2))

print("\n--- GENDER DISTRIBUTION ---")
print(cohort["gender"].value_counts())

print("\n--- ICU DURATION (HOURS) ---")
print(
    cohort["icu_duration_hours"]
    .describe()
    .round(2)
)

print("\n--- ICU TYPE DISTRIBUTION ---")
print(cohort["first_careunit"].value_counts())

print("\n--- ADMISSION TYPE ---")
print(cohort["admission_type"].value_counts())

print(
    "\nPatients discharged before hour 72:",
    (cohort["icu_duration_hours"] < 72).sum()
)

print("\nMissing values:")
print(cohort.isnull().sum())

print("\nValidation checks: PASSED")

print("\nFiles saved:")
print(output_file)
print(RESULTS_DIR / "cohort_selection_summary.csv")

print("\n" + "=" * 70)
print("STEP 2 COMPLETED SUCCESSFULLY")
print("=" * 70)
