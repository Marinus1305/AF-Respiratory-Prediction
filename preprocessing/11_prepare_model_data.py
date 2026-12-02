
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

parser = argparse.ArgumentParser()

parser.add_argument(
    "--mode",
    choices=["demo", "full"],
    default="demo"
)

parser.add_argument(
    "--synthetic-size",
    type=int,
    default=3000
)

args = parser.parse_args()

MODE = args.mode

OUTPUT = PROCESSED / "model_ready" / MODE
REPORTS = RESULTS / MODE

OUTPUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("STEP 11: MACHINE LEARNING PREPROCESSING")
print("=" * 70)

print("\nExecution mode:", MODE.upper())

# ==========================================
# 2. LOAD FEATURE CONFIGURATION
# ==========================================

with open(
    ROOT / "feature_config.json",
    encoding="utf-8"
) as f:

    config = json.load(f)

SEED = config["random_seed"]

TARGET = config["target"]
GROUP = config["group_column"]

STANDARD = config["standard_features"]
RHYTHM_AWARE = config["rhythm_aware_features"]

GATED_HR = config["gated_hr_features"]
GATED_CONTEXT = config["gated_context_features"]
GATED_OTHER = config["gated_other_features"]

CATEGORICAL = config["categorical_features"]

FORBIDDEN = set(
    config["forbidden_features"]
)

# ==========================================
# 3. LOAD ACTUAL DATASET
# ==========================================

real_data = pd.read_csv(
    PROCESSED / "final_dataset.csv"
)

print("\n--- ACTUAL DATASET ---")

print("Patients:", len(real_data))

print(
    "Positive outcomes:",
    real_data[TARGET].sum()
)

print(
    "AF patients:",
    (real_data[GROUP] == 1).sum()
)

required = set(
    RHYTHM_AWARE
    + [TARGET, GROUP, "subject_id"]
)

missing = required - set(real_data.columns)

if missing:

    raise ValueError(
        f"Missing required columns: {missing}"
    )

assert real_data["subject_id"].is_unique

assert not (
    set(RHYTHM_AWARE) & FORBIDDEN
)

# ==========================================
# 4. GENERATE SYNTHETIC TEST DATA
# ==========================================

def generate_synthetic_data(n, seed):

    if n < 200:
        raise ValueError(
            "Use at least 200 synthetic patients."
        )

    rng = np.random.default_rng(seed)

    synthetic = pd.DataFrame({
        "subject_id": np.arange(
            1, n + 1
        ),

        "stay_id": np.arange(
            100001, 100001 + n
        )
    })

    # Generic software-testing features.
    # These are not simulated clinical records.

    for feature in RHYTHM_AWARE:

        if feature == "gender":

            synthetic[feature] = rng.choice(
                ["M", "F"],
                size=n
            )

        elif feature == "admission_type":

            synthetic[feature] = rng.choice(
                [
                    "EMERGENCY",
                    "URGENT",
                    "ELECTIVE"
                ],
                size=n
            )

        elif (
            feature.startswith("history_")
            or feature.endswith("_used")
            or feature in [
                "surgical_icu",
                "historical_diagnoses_available",
                "known_af",
                "af_without_known_history"
            ]
        ):

            synthetic[feature] = rng.binomial(
                1, 0.2, n
            )

        else:

            synthetic[feature] = rng.normal(
                0, 1, n
            )

    # Generate AF status.

    af = rng.binomial(
        1, 0.20, n
    )

    synthetic["af_status"] = af

    synthetic["af_group"] = np.where(
        af == 1,
        "AF",
        "Non-AF"
    )

    synthetic["af_burden"] = (
        af * rng.uniform(0.1, 1, n)
    )

    synthetic["known_af"] = (
        af * rng.binomial(1, 0.5, n)
    )

    synthetic["af_without_known_history"] = (
        (af == 1)
        & (synthetic["known_af"] == 0)
    ).astype(int)

    synthetic["age"] = rng.integers(
        18, 90, n
    )

    synthetic["hr_fraction_above_110"] = (
        rng.uniform(0, 1, n)
    )

    synthetic["hr_iqr"] = np.abs(
        rng.normal(10, 3, n)
    )

    # Arbitrary test signal shared by both groups.
    # No clinical hypothesis is encoded here.

    logits = (
        -2.0
        + 0.5 * synthetic["rr_mean"]
        - 0.5 * synthetic["spo2_mean"]
        + 0.3 * synthetic["lactate_max"]
        + rng.normal(0, 0.5, n)
    )

    probability = (
        1 / (1 + np.exp(-logits))
    )

    synthetic[TARGET] = rng.binomial(
        1, probability
    )

    # Inject missingness to test imputation.

    missing_features = [
        "fio2_max",
        "sf_ratio_min",
        "weight_kg",
        "ph_min",
        "pco2_max",
        "po2_min",
        "lactate_max"
    ]

    for feature in missing_features:

        mask = rng.random(n) < 0.25

        synthetic.loc[
            mask, feature
        ] = np.nan

    return synthetic


# ==========================================
# 5. SELECT EXECUTION DATASET
# ==========================================

if MODE == "demo":

    print(
        "\nDEMO MODE: generating synthetic "
        "software-testing data."
    )

    data = generate_synthetic_data(
        args.synthetic_size,
        SEED
    )

    data.to_csv(
        OUTPUT / "synthetic_test_dataset.csv",
        index=False
    )

    print(
        "Synthetic patients:",
        len(data)
    )

    print(
        "WARNING: synthetic model metrics "
        "are not research results."
    )

else:

    print(
        "\nFULL MODE: using actual "
        "MIMIC-IV modelling data."
    )

    data = real_data.copy()

# ==========================================
# 6. CLEAN AND VALIDATE
# ==========================================

data = data.replace(
    [np.inf, -np.inf],
    np.nan
)

assert data["subject_id"].is_unique

if not data[TARGET].isin([0, 1]).all():

    raise ValueError(
        "Invalid outcome labels."
    )

unknown_group = (
    ~data[GROUP].isin([0, 1])
)

print(
    "\nPatients with unknown AF status:",
    unknown_group.sum()
)

# Primary subgroup analysis requires
# known AF status.

data = data[
    ~unknown_group
].copy()

data = data.reset_index(drop=True)

data[TARGET] = data[TARGET].astype(int)
data[GROUP] = data[GROUP].astype(int)

for col in RHYTHM_AWARE:

    if col in CATEGORICAL:

        data[col] = (
            data[col]
            .astype(object)
            .where(data[col].notna(), np.nan)
        )

    else:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        ).astype(float)

# ==========================================
# 7. JOINT STRATIFICATION
# ==========================================

# Four patient groups:
#
# AF=0, Outcome=0
# AF=0, Outcome=1
# AF=1, Outcome=0
# AF=1, Outcome=1

data[GROUP] = data[GROUP].astype(int)

data["stratum"] = (
    data[GROUP].astype(str)
    + "_"
    + data[TARGET].astype(str)
)

strata = (
    data["stratum"]
    .value_counts()
    .reindex(
        ["0_0", "0_1", "1_0", "1_1"],
        fill_value=0
    )
)

print("\n--- JOINT STRATIFICATION GROUPS ---")
print(strata.to_string())

af_positive = int(
    (
        (data[GROUP] == 1)
        & (data[TARGET] == 1)
    ).sum()
)

if MODE == "full" and af_positive < 150:

    print(
        "\nWARNING: AF event count is below "
        "the research feasibility target."
    )

# Minimum safeguard for a three-way split.
# This is not a statistical adequacy criterion.

if (strata < 10).any():

    raise ValueError(
        "Insufficient samples in at least one "
        "AF/outcome stratum. A reliable "
        "three-way stratified split cannot "
        "be constructed. Use demo mode for "
        "software testing."
    )

# ==========================================
# 8. TRAIN-VALIDATION-TEST SPLIT
# ==========================================

train, remaining = train_test_split(
    data,
    test_size=0.30,
    random_state=SEED,
    stratify=data["stratum"]
)

validation, test = train_test_split(
    remaining,
    test_size=0.50,
    random_state=SEED,
    stratify=remaining["stratum"]
)

splits = {
    "train": train.reset_index(drop=True),
    "validation": validation.reset_index(drop=True),
    "test": test.reset_index(drop=True)
}

# Confirm every subgroup contains both
# outcomes in each partition.

for name, frame in splits.items():

    for group in [0, 1]:

        group_labels = frame.loc[
            frame[GROUP] == group,
            TARGET
        ]

        if set(group_labels.unique()) != {0, 1}:

            raise ValueError(
                f"{name}: AF group {group} "
                "does not contain both outcomes."
            )

# ==========================================
# 9. PATIENT-LEVEL LEAKAGE CHECK
# ==========================================

train_ids = set(
    splits["train"]["subject_id"]
)

val_ids = set(
    splits["validation"]["subject_id"]
)

test_ids = set(
    splits["test"]["subject_id"]
)

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

assert (
    len(train_ids)
    + len(val_ids)
    + len(test_ids)
    == len(data)
)

# ==========================================
# 10. SPLIT DISTRIBUTION SUMMARY
# ==========================================

split_rows = []

for name, frame in splits.items():

    split_rows.append({
        "split": name,

        "patients": len(frame),

        "percentage": round(
            len(frame) / len(data) * 100,
            2
        ),

        "AF_patients": int(
            (frame[GROUP] == 1).sum()
        ),

        "Non_AF_patients": int(
            (frame[GROUP] == 0).sum()
        ),

        "positive_events": int(
            frame[TARGET].sum()
        ),

        "AF_positive_events": int(
            (
                (frame[GROUP] == 1)
                & (frame[TARGET] == 1)
            ).sum()
        ),

        "Non_AF_positive_events": int(
            (
                (frame[GROUP] == 0)
                & (frame[TARGET] == 1)
            ).sum()
        )
    })

split_summary = pd.DataFrame(split_rows)

print("\n--- SPLIT SUMMARY ---")

print(
    split_summary.to_string(index=False)
)

split_summary.to_csv(
    REPORTS / "split_summary.csv",
    index=False
)

# ==========================================
# 11. DEFINE PREPROCESSING BLOCKS
# ==========================================

# Shared preprocessing ensures all models
# receive consistently transformed versions
# of the same clinical features.

STANDARD_HR = [
    f for f in STANDARD
    if f in GATED_HR
]

ROBUST_HR = [
    f for f in GATED_HR
    if f not in STANDARD_HR
]

BLOCKS = {

    "standard_hr": STANDARD_HR,

    "robust_hr": ROBUST_HR,

    "context": GATED_CONTEXT,

    "other": GATED_OTHER
}

assert len(
    set(
        f
        for columns in BLOCKS.values()
        for f in columns
    )
) == len(RHYTHM_AWARE)

print("\n--- FEATURE BLOCKS ---")

for name, columns in BLOCKS.items():

    print(
        name,
        ":",
        len(columns)
    )

# ==========================================
# 12. PREPROCESSOR FACTORY
# ==========================================

def create_preprocessor(columns):

    categorical = [
        c for c in columns
        if c in CATEGORICAL
    ]

    numerical = [
        c for c in columns
        if c not in categorical
    ]

    transformers = []

    if numerical:

        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True
                )
            ),

            (
                "scaler",
                StandardScaler()
            )
        ])

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numerical
            )
        )

    if categorical:

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown"
                )
            ),

            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ])

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False
    )

# ==========================================
# 13. FIT ON TRAINING DATA ONLY
# ==========================================

transformers = {}
transformed = {}
feature_names = {}

for block_name, columns in BLOCKS.items():

    print(
        "\nFitting feature block:",
        block_name
    )

    transformer = create_preprocessor(
        columns
    )

    # Only training data is used for fitting.

    transformer.fit(
        splits["train"][columns]
    )

    transformers[block_name] = transformer

    feature_names[block_name] = (
        transformer
        .get_feature_names_out()
        .tolist()
    )

    transformed[block_name] = {}

    for split_name, frame in splits.items():

        values = transformer.transform(
            frame[columns]
        )

        values = np.asarray(
            values,
            dtype=np.float32
        )

        if not np.isfinite(values).all():

            raise ValueError(
                f"Invalid transformed values in "
                f"{block_name}/{split_name}"
            )

        transformed[block_name][split_name] = (
            values
        )

        print(
            split_name,
            values.shape
        )

# ==========================================
# 14. COMBINE MODEL INPUTS
# ==========================================

model_feature_names = {

    "standard":
        feature_names["standard_hr"]
        + feature_names["other"],

    "rhythm_aware":
        feature_names["standard_hr"]
        + feature_names["other"]
        + feature_names["robust_hr"]
        + feature_names["context"],

    "gated_hr":
        feature_names["standard_hr"]
        + feature_names["robust_hr"],

    "gated_context":
        feature_names["context"],

    "gated_other":
        feature_names["other"]
}

arrays = {}

dimension_rows = []

for name, frame in splits.items():

    standard_hr = (
        transformed["standard_hr"][name]
    )

    robust_hr = (
        transformed["robust_hr"][name]
    )

    context = (
        transformed["context"][name]
    )

    other = (
        transformed["other"][name]
    )

    # Baseline models.

    X_standard = np.concatenate(
        [standard_hr, other],
        axis=1
    )

    # Rhythm-aware XGBoost.

    X_rhythm = np.concatenate(
        [
            standard_hr,
            other,
            robust_hr,
            context
        ],
        axis=1
    )

    # Rhythm-gated network.

    X_gated_hr = np.concatenate(
        [standard_hr, robust_hr],
        axis=1
    )

    X_gated_context = context
    X_gated_other = other

    y = frame[TARGET].to_numpy(
        dtype=np.int64
    )

    af = frame[GROUP].to_numpy(
        dtype=np.int64
    )

    model_inputs = {

        "standard": X_standard,

        "rhythm_aware": X_rhythm,

        "gated_hr": X_gated_hr,

        "gated_context": X_gated_context,

        "gated_other": X_gated_other
    }

    for input_name, values in model_inputs.items():

        assert len(values) == len(y)

        assert np.isfinite(values).all()

        assert values.shape[1] == len(
            model_feature_names[input_name]
        )

        arrays[
            f"X_{input_name}_{name}"
        ] = values

        dimension_rows.append({
            "split": name,

            "input": input_name,

            "patients": values.shape[0],

            "features": values.shape[1]
        })

    arrays[f"y_{name}"] = y
    arrays[f"af_{name}"] = af

    arrays[f"patient_ids_{name}"] = (
        frame["subject_id"]
        .to_numpy(dtype=np.int64)
    )

# ==========================================
# 15. SAVE MODEL-READY ARRAYS
# ==========================================

np.savez_compressed(
    OUTPUT / "model_arrays.npz",
    **arrays
)

joblib.dump(
    transformers,
    OUTPUT / "preprocessors.joblib"
)

with open(
    OUTPUT / "encoded_feature_names.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        model_feature_names,
        f,
        indent=4
    )

# ==========================================
# 16. SAVE SPLIT ASSIGNMENTS
# ==========================================

assignment_parts = []

for name, frame in splits.items():

    assignment = frame[[
        "subject_id",
        TARGET,
        GROUP
    ]].copy()

    assignment["split"] = name

    assignment_parts.append(assignment)

assignments = pd.concat(
    assignment_parts,
    ignore_index=True
)

assignments.to_csv(
    OUTPUT / "split_assignments.csv",
    index=False
)

# ==========================================
# 17. SAVE EXECUTION METADATA
# ==========================================

metadata = {

    "mode": MODE,

    "synthetic_data": MODE == "demo",

    "random_seed": SEED,

    "patients": len(data),

    "training_patients":
        len(splits["train"]),

    "validation_patients":
        len(splits["validation"]),

    "test_patients":
        len(splits["test"]),

    "target": TARGET,

    "research_results_allowed":
        False if MODE == "demo"
        else None
}

with open(
    OUTPUT / "execution_metadata.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        indent=4
    )

# ==========================================
# 18. INPUT DIMENSION REPORT
# ==========================================

dimensions = pd.DataFrame(
    dimension_rows
)

dimensions.to_csv(
    REPORTS / "model_input_dimensions.csv",
    index=False
)

print("\n--- MODEL INPUT DIMENSIONS ---")

print(
    dimensions.to_string(index=False)
)

# ==========================================
# 19. FINAL VALIDATION
# ==========================================

for name in splits:

    assert np.isfinite(
        arrays[f"X_standard_{name}"]
    ).all()

    assert np.isfinite(
        arrays[f"X_rhythm_aware_{name}"]
    ).all()

    assert set(
        arrays[f"y_{name}"]
    ) == {0, 1}

    assert set(
        arrays[f"af_{name}"]
    ) == {0, 1}

print("\nValidation checks: PASSED")

print("Patient-level separation: PASSED")
print("Training-only preprocessing: APPLIED")
print("Feature allowlist: PASSED")
print("Missing value processing: PASSED")
print("Model input compatibility: PASSED")

# ==========================================
# 20. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 70)
print("PREPROCESSING COMPLETED")
print("=" * 70)

print("Mode:", MODE.upper())

print("Patients:", len(data))

print(
    "Training:",
    len(splits["train"])
)

print(
    "Validation:",
    len(splits["validation"])
)

print(
    "Test:",
    len(splits["test"])
)

print("\nGenerated files:")

for path in sorted(OUTPUT.iterdir()):

    print(path.relative_to(ROOT))

print("\nReport files:")

print(
    REPORTS.relative_to(ROOT)
    / "split_summary.csv"
)

print(
    REPORTS.relative_to(ROOT)
    / "model_input_dimensions.csv"
)

if MODE == "demo":

    print(
        "\nDEMO MODE COMPLETE."
    )

    print(
        "Outputs are for software testing only."
    )

else:

    print(
        "\nFULL DATA PREPROCESSING COMPLETE."
    )

print("\n" + "=" * 70)
print("STEP 11 COMPLETED")
print("=" * 70)
