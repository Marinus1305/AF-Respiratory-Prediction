
from pathlib import Path
import json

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
print("STEP 10: FINAL DATASET CONSTRUCTION")
print("=" * 70)

# ==========================================
# 2. LOAD COHORT
# ==========================================

cohort = pd.read_csv(
    PROCESSED / "cohort_with_af.csv",
    parse_dates=[
        "intime",
        "prediction_time"
    ]
)

assert cohort["stay_id"].is_unique
assert cohort["subject_id"].is_unique

print("\nEligible patients:", len(cohort))

final = cohort.copy()

# ==========================================
# 3. LOAD AND MERGE CLINICAL FEATURES
# ==========================================

feature_files = {
    "vitals": "vital_features.csv",
    "laboratory": "lab_features.csv",
    "medications": "medication_features.csv",
    "comorbidities": "comorbidity_features.csv"
}

merge_summary = []

for group, filename in feature_files.items():

    path = PROCESSED / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Required feature file missing: {path}"
        )

    features = pd.read_csv(path)

    assert features["stay_id"].is_unique

    if set(features["stay_id"]) != set(
        cohort["stay_id"]
    ):
        raise ValueError(
            f"Patient mismatch in {filename}"
        )

    overlap = (
        set(features.columns)
        & set(final.columns)
    ) - {"stay_id"}

    if overlap:
        raise ValueError(
            f"Duplicate feature columns: {overlap}"
        )

    final = final.merge(
        features,
        on="stay_id",
        how="left",
        validate="one_to_one"
    )

    merge_summary.append({
        "feature_group": group,
        "patients": len(features),
        "features": len(features.columns) - 1
    })

    print(
        f"Merged {group}: "
        f"{len(features.columns) - 1} features"
    )

merge_summary = pd.DataFrame(merge_summary)

merge_summary.to_csv(
    RESULTS / "feature_merge_summary.csv",
    index=False
)

# ==========================================
# 4. DEMOGRAPHIC FEATURES
# ==========================================

final["gender"] = (
    final["gender"]
    .astype("string")
    .str.strip()
    .str.upper()
)

final["admission_type"] = (
    final["admission_type"]
    .astype("string")
    .str.strip()
)

careunit = (
    final["first_careunit"]
    .astype("string")
    .str.lower()
)

# Surgical ICU classification is a proxy
# based on the initial ICU care unit.

surgical_pattern = (
    r"^surgical intensive care unit"
    r"|^trauma sicu"
    r"|^cardiac vascular intensive care unit"
)

final["surgical_icu"] = (
    careunit.str.contains(
        surgical_pattern,
        regex=True,
        na=False
    ).astype(float)
)

final.loc[
    careunit.isna(),
    "surgical_icu"
] = np.nan

print("\n--- DEMOGRAPHIC FEATURES ---")

print(final["gender"].value_counts())

print("\nAdmission types:")

print(
    final["admission_type"]
    .value_counts()
)

print(
    "\nSurgical ICU patients:",
    final["surgical_icu"].sum()
)

# ==========================================
# 5. EXTRACT OXYGEN SUPPORT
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
        "intime",
        "prediction_time"
    ]]
)

oxygen_query = """
SELECT
    c.stay_id,
    c.charttime,
    c.storetime,
    c.value,
    e.intime,
    e.prediction_time

FROM read_csv_auto(
    ?,
    header = true
) c

INNER JOIN eligible_cohort e
    ON c.stay_id = e.stay_id

WHERE c.itemid = 226732

  AND c.charttime >= e.intime

  AND c.charttime < e.prediction_time

  AND c.storetime < e.prediction_time

  AND c.value IS NOT NULL
"""

oxygen = con.execute(
    oxygen_query,
    [
        str(
            RAW / "icu"
            / "chartevents.csv.gz"
        )
    ]
).fetchdf()

con.close()

oxygen["device"] = (
    oxygen["value"]
    .astype("string")
    .str.strip()
    .str.lower()
)

oxygen = oxygen.drop_duplicates(
    subset=[
        "stay_id",
        "charttime",
        "device"
    ]
)

print("\n--- OXYGEN DEVICE DISTRIBUTION ---")

device_summary = (
    oxygen.groupby("device")
    .agg(
        observations=("stay_id", "size"),
        patients=("stay_id", "nunique")
    )
    .reset_index()
)

print(device_summary.to_string(index=False))

device_summary.to_csv(
    RESULTS / "oxygen_device_summary.csv",
    index=False
)

# ==========================================
# 6. OXYGEN SUPPORT LEVELS
# ==========================================

# Ordinal support categories for research:
#
# 0 = Explicit room air
# 1 = Conventional oxygen support
# 2 = High-flow nasal cannula
# 3 = Non-invasive ventilation
# 4 = Invasive airway evidence
#
# Unknown devices remain missing.

DEVICE_LEVELS = {
    "room air": 0,
    "none": 0,

    "nasal cannula": 1,
    "face tent": 1,
    "aerosol-cool": 1,
    "non-rebreather": 1,
    "medium conc mask": 1,
    "venti mask": 1,
    "trach mask": 1,
    "high flow neb": 1,

    "high flow nasal cannula": 2,

    "bipap mask": 3,
    "cpap mask": 3,

    "endotracheal tube": 4
}

oxygen["oxygen_level"] = (
    oxygen["device"]
    .map(DEVICE_LEVELS)
)

unknown_devices = oxygen[
    oxygen["oxygen_level"].isna()
]

print("\n--- UNCLASSIFIED OXYGEN DEVICES ---")

print(
    unknown_devices["device"]
    .value_counts()
    .to_string()
)

# These require review rather than
# automatic classification.

oxygen_features = (
    oxygen.groupby("stay_id")
    .agg(
        oxygen_support_max=(
            "oxygen_level", "max"
        ),

        oxygen_device_record_count=(
            "device", "size"
        ),

        oxygen_valid_record_count=(
            "oxygen_level", "count"
        )
    )
    .reset_index()
)

final = final.merge(
    oxygen_features,
    on="stay_id",
    how="left",
    validate="one_to_one"
)

count_columns = [
    "oxygen_device_record_count",
    "oxygen_valid_record_count"
]

for col in count_columns:

    final[col] = (
        final[col]
        .fillna(0)
        .astype(int)
    )

final["oxygen_support_missing"] = (
    final["oxygen_support_max"].isna()
).astype(int)

# Recorded oxygen use.
# Missing device data remains unknown.

final["supplemental_oxygen_used"] = np.nan

observed = (
    final["oxygen_support_max"].notna()
)

final.loc[
    observed,
    "supplemental_oxygen_used"
] = (
    final.loc[
        observed,
        "oxygen_support_max"
    ] > 0
).astype(int)

# ==========================================
# 7. CHECK EARLY VENTILATION CONSISTENCY
# ==========================================

# Eligible patients should not have recorded
# early NIV or invasive airway evidence.

unexpected_support = (
    final["oxygen_support_max"] >= 3
)

print(
    "\nUnexpected early ventilation evidence:",
    unexpected_support.sum()
)

if unexpected_support.any():

    raise ValueError(
        "Early ventilation detected in the "
        "eligible cohort. Review Step 4."
    )

print("\n--- OXYGEN SUPPORT DISTRIBUTION ---")

print(
    final["oxygen_support_max"]
    .value_counts(dropna=False)
    .sort_index()
)

# ==========================================
# 8. STANDARD HEART RATE FEATURES
# ==========================================

STANDARD_HR = [
    "hr_mean",
    "hr_sd",
    "hr_min",
    "hr_max",
    "shock_index_max"
]

# Shock index includes heart rate and
# therefore belongs to the HR pathway
# in the proposed gated model.

# ==========================================
# 9. STANDARD NON-HR FEATURES
# ==========================================

DEMOGRAPHIC_FEATURES = [
    "age",
    "gender",
    "admission_type",
    "surgical_icu",
    "weight_kg"
]

RESPIRATORY_FEATURES = [
    "rr_mean",
    "rr_max",
    "rr_sd",
    "spo2_min",
    "spo2_mean",
    "fio2_max",
    "sf_ratio_min",
    "oxygen_support_max"
]

BLOOD_PRESSURE_FEATURES = [
    "sbp_min",
    "sbp_mean",
    "map_mean"
]

NEUROLOGICAL_FEATURES = [
    "gcs_total_min",
    "gcs_motor_min"
]

# Select clinically relevant summaries
# rather than automatically using
# all 55 candidate laboratory features.

LAB_FEATURES = [
    "ph_min",
    "pco2_max",
    "po2_min",
    "lactate_max",
    "bicarbonate_min",
    "creatinine_max",
    "bun_max",
    "potassium_min",
    "potassium_max",
    "hemoglobin_min",
    "wbc_max",
    "platelets_min"
]

TREATMENT_FEATURES = [
    "vasopressor_used"
]

COMORBIDITY_FEATURES = [
    "history_heart_failure",
    "history_copd",
    "history_ckd",
    "history_diabetes",
    "history_hypertension",
    "history_cad",
    "historical_diagnoses_available"
]

OTHER_FEATURES = (
    DEMOGRAPHIC_FEATURES
    + RESPIRATORY_FEATURES
    + BLOOD_PRESSURE_FEATURES
    + NEUROLOGICAL_FEATURES
    + LAB_FEATURES
    + TREATMENT_FEATURES
    + COMORBIDITY_FEATURES
)

STANDARD_FEATURES = (
    STANDARD_HR
    + OTHER_FEATURES
)

# ==========================================
# 10. RHYTHM-ROBUST HEART RATE
# ==========================================

ROBUST_HR = [
    "hr_median",
    "hr_iqr",
    "hr_fraction_above_110",
    "hr_first4h_median",
    "hr_change_from_baseline"
]

# ==========================================
# 11. RHYTHM CONTEXT FEATURES
# ==========================================

RHYTHM_CONTEXT = [
    "af_status",
    "af_burden",
    "known_af",
    "af_without_known_history",
    "amiodarone_used",
    "metoprolol_used",
    "diltiazem_used",
    "esmolol_used",
    "digoxin_used"
]

RHYTHM_AWARE_FEATURES = (
    STANDARD_FEATURES
    + ROBUST_HR
    + RHYTHM_CONTEXT
)

GATED_HR_FEATURES = (
    STANDARD_HR
    + ROBUST_HR
)

CATEGORICAL_FEATURES = [
    "gender",
    "admission_type"
]

# ==========================================
# 12. TARGET VARIABLES
# ==========================================

TARGET = "resp_deterioration"

SECONDARY_TARGETS = [
    "imv_outcome",
    "niv_outcome",
    "new_hfnc_outcome",
    "expanded_outcome"
]

# ==========================================
# 13. DATA LEAKAGE AUDIT
# ==========================================

FORBIDDEN_FEATURES = {
    "subject_id",
    "hadm_id",
    "stay_id",

    "intime",
    "outtime",
    "icu_duration_hours",
    "last_careunit",
    "observation_end",

    "feature_start",
    "feature_end",
    "lab_feature_start",
    "prediction_time",
    "outcome_start",
    "outcome_end",

    "resp_deterioration",
    "imv_outcome",
    "niv_outcome",
    "new_hfnc_outcome",
    "expanded_outcome",

    "first_deterioration_time",
    "first_deterioration_type",
    "first_deterioration_source",
    "hours_to_deterioration",

    "hospital_expire_flag",
    "deathtime",
    "dischtime"
}

feature_sets = {
    "standard": STANDARD_FEATURES,
    "rhythm_aware": RHYTHM_AWARE_FEATURES,
    "gated_hr": GATED_HR_FEATURES,
    "gated_context": RHYTHM_CONTEXT,
    "gated_other": OTHER_FEATURES
}

print("\n--- FEATURE LEAKAGE AUDIT ---")

for name, columns in feature_sets.items():

    missing = set(columns) - set(final.columns)

    if missing:

        raise ValueError(
            f"{name}: missing features {missing}"
        )

    leakage = (
        set(columns) & FORBIDDEN_FEATURES
    )

    if leakage:

        raise ValueError(
            f"{name}: leakage detected {leakage}"
        )

    assert len(columns) == len(set(columns))

    print(
        f"{name}: "
        f"{len(columns)} features - PASSED"
    )

assert not (
    set(STANDARD_FEATURES)
    & set(RHYTHM_CONTEXT)
)

assert not (
    set(GATED_HR_FEATURES)
    & set(OTHER_FEATURES)
)

assert not (
    set(RHYTHM_CONTEXT)
    & set(OTHER_FEATURES)
)

assert (
    set(RHYTHM_AWARE_FEATURES)
    ==
    set(GATED_HR_FEATURES)
    | set(RHYTHM_CONTEXT)
    | set(OTHER_FEATURES)
)

# ==========================================
# 14. GENERATE MODELLING DATASET
# ==========================================

metadata_columns = [
    "subject_id",
    "stay_id",
    "hadm_id",
    "af_group",
    "prediction_time"
]

selected_columns = list(
    dict.fromkeys(
        metadata_columns
        + [TARGET]
        + SECONDARY_TARGETS
        + RHYTHM_AWARE_FEATURES
    )
)

model_data = final[
    selected_columns
].copy()

# Preserve all missing measurements.
# Replace infinity with missing values.

numeric_columns = (
    model_data.select_dtypes(
        include=np.number
    ).columns
)

model_data[numeric_columns] = (
    model_data[numeric_columns]
    .replace([np.inf, -np.inf], np.nan)
)

# ==========================================
# 15. FEATURE MISSINGNESS REPORT
# ==========================================

missingness = pd.DataFrame({
    "feature": RHYTHM_AWARE_FEATURES,

    "missing_count": [
        model_data[c].isna().sum()
        for c in RHYTHM_AWARE_FEATURES
    ],

    "missing_pct": [
        round(
            model_data[c].isna().mean() * 100,
            2
        )
        for c in RHYTHM_AWARE_FEATURES
    ],

    "unique_values": [
        model_data[c].nunique(dropna=True)
        for c in RHYTHM_AWARE_FEATURES
    ]
})

missingness = missingness.sort_values(
    "missing_pct",
    ascending=False
)

missingness.to_csv(
    RESULTS / "final_feature_missingness.csv",
    index=False
)

print("\n--- FINAL FEATURE MISSINGNESS ---")
print(missingness.to_string(index=False))

# ==========================================
# 16. CONSTANT FEATURES
# ==========================================

constant_features = [
    col for col in RHYTHM_AWARE_FEATURES
    if model_data[col].nunique(
        dropna=True
    ) <= 1
]

print("\n--- CONSTANT OR ALL-MISSING FEATURES ---")

for col in constant_features:
    print(col)

# Do not drop these based on demo results.
# Feature removal will be learned from
# the full training partition only.

# ==========================================
# 17. FEATURE CONFIGURATION FILE
# ==========================================

configuration = {

    "target": TARGET,

    "secondary_targets":
        SECONDARY_TARGETS,

    "group_column": "af_status",

    "patient_id": "subject_id",

    "stay_id": "stay_id",

    "standard_features":
        STANDARD_FEATURES,

    "rhythm_aware_features":
        RHYTHM_AWARE_FEATURES,

    "gated_hr_features":
        GATED_HR_FEATURES,

    "gated_context_features":
        RHYTHM_CONTEXT,

    "gated_other_features":
        OTHER_FEATURES,

    "categorical_features":
        CATEGORICAL_FEATURES,

    "forbidden_features":
        sorted(FORBIDDEN_FEATURES),

    "random_seed": 42
}

config_path = ROOT / "feature_config.json"

with open(
    config_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        configuration,
        file,
        indent=4
    )

# ==========================================
# 18. FINAL VALIDATION
# ==========================================

assert len(model_data) == len(cohort)

assert model_data["subject_id"].is_unique

assert model_data["stay_id"].is_unique

assert model_data[TARGET].notna().all()

assert model_data[TARGET].isin([0, 1]).all()

assert model_data["af_status"].dropna().isin(
    [0, 1]
).all()

assert (
    model_data["af_burden"]
    .dropna()
    .between(0, 1)
    .all()
)

assert (
    model_data["oxygen_support_max"]
    .dropna()
    .between(0, 2)
    .all()
)

print("\nValidation checks: PASSED")

# ==========================================
# 19. SAVE FINAL DATASETS
# ==========================================

model_data.to_csv(
    PROCESSED / "final_dataset.csv",
    index=False
)

# Full audit dataset.
# Never pass this directly into a model.

final.to_csv(
    PROCESSED / "full_feature_dataset.csv",
    index=False
)

# ==========================================
# 20. FINAL AF OUTCOME DISTRIBUTION
# ==========================================

cross_table = pd.crosstab(
    model_data["af_group"],
    model_data[TARGET]
).reindex(
    columns=[0, 1],
    fill_value=0
)

cross_table.columns = [
    "No deterioration",
    "Deterioration"
]

cross_table.to_csv(
    RESULTS / "final_af_outcome_distribution.csv"
)

print("\n--- FINAL AF OUTCOME DISTRIBUTION ---")
print(cross_table.to_string())

# ==========================================
# 21. FINAL DATASET SUMMARY
# ==========================================

summary = pd.DataFrame({
    "metric": [
        "Patients",
        "Total dataset columns",
        "Standard features",
        "Rhythm-aware features",
        "Gated HR features",
        "Gated context features",
        "Gated other features",
        "Categorical features",
        "AF patients",
        "Non-AF patients",
        "Unknown rhythm patients",
        "Deterioration positive",
        "Deterioration negative",
        "Constant or all-missing features"
    ],

    "value": [
        len(model_data),
        len(model_data.columns),
        len(STANDARD_FEATURES),
        len(RHYTHM_AWARE_FEATURES),
        len(GATED_HR_FEATURES),
        len(RHYTHM_CONTEXT),
        len(OTHER_FEATURES),
        len(CATEGORICAL_FEATURES),
        (model_data["af_status"] == 1).sum(),
        (model_data["af_status"] == 0).sum(),
        model_data["af_status"].isna().sum(),
        model_data[TARGET].sum(),
        (model_data[TARGET] == 0).sum(),
        len(constant_features)
    ]
})

summary.to_csv(
    RESULTS / "final_dataset_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL DATASET SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print("\nGenerated files:")

print("data/processed/final_dataset.csv")
print("data/processed/full_feature_dataset.csv")
print("feature_config.json")
print("results/final_dataset_summary.csv")
print("results/final_feature_missingness.csv")
print("results/feature_merge_summary.csv")
print("results/oxygen_device_summary.csv")
print("results/final_af_outcome_distribution.csv")

print("\n" + "=" * 70)
print("STEP 10 COMPLETED")
print("=" * 70)
