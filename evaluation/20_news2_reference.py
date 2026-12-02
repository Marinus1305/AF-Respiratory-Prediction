
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import duckdb

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    recall_score
)

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"

parser = argparse.ArgumentParser()

parser.add_argument(
    "--mode",
    choices=["demo", "full"],
    default="demo"
)

args = parser.parse_args()
MODE = args.mode

OUTPUT = ROOT / "results" / MODE / "news2"
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("STEP 20: MODIFIED NEWS2 REFERENCE")
print("=" * 70)

print("Mode:", MODE.upper())

print(
    "Research approximation only - "
    "not an official clinical NEWS2 implementation."
)


# ==========================================
# 2. LOAD COHORT
# ==========================================

cohort = pd.read_csv(
    PROCESSED / "cohort_with_af.csv",
    parse_dates=["intime", "prediction_time"]
)

assert cohort["stay_id"].is_unique
assert cohort["subject_id"].is_unique

print("\nPatients:", len(cohort))


# ==========================================
# 3. LOAD HOURLY VITALS
# ==========================================

hourly = pd.read_csv(
    PROCESSED / "hourly_vitals.csv"
)

print("\nAvailable hourly columns:")
print(hourly.columns.tolist())

# Support alternative column names.

aliases = {
    "hour": [
        "hour",
        "hour_index",
        "hour_bin",
        "icu_hour",
        "hours_since_icu"
    ],

    "hr": [
        "hr",
        "heart_rate"
    ],

    "rr": [
        "rr",
        "respiratory_rate"
    ],

    "spo2": [
        "spo2",
        "oxygen_saturation"
    ],

    "sbp": [
        "sbp",
        "systolic_bp"
    ],

    "temperature": [
        "temperature",
        "temperature_c",
        "temp_c",
        "temp"
    ],

    "gcs_total": [
        "gcs_total",
        "gcs"
    ]
}

for standard, candidates in aliases.items():

    if standard in hourly.columns:
        continue

    for candidate in candidates:

        if candidate in hourly.columns:

            hourly = hourly.rename(
                columns={candidate: standard}
            )

            break

required = [
    "stay_id",
    "hour",
    "hr",
    "rr",
    "spo2",
    "sbp",
    "temperature",
    "gcs_total"
]

missing = set(required) - set(hourly.columns)

if missing:

    raise ValueError(
        f"Missing hourly columns: {missing}. "
        f"Available: {hourly.columns.tolist()}"
    )

hourly = hourly[required].copy()

hourly["hour"] = pd.to_numeric(
    hourly["hour"],
    errors="raise"
)

assert hourly["hour"].between(0, 23).all()

assert not hourly.duplicated(
    ["stay_id", "hour"]
).any()

print("\nHourly observations:", len(hourly))


# ==========================================
# 4. EXTRACT TIME-ALIGNED OXYGEN DEVICES
# ==========================================

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 4")

con.register(
    "eligible_cohort",
    cohort[[
        "stay_id",
        "intime",
        "prediction_time"
    ]]
)

query = """
SELECT
    c.stay_id,
    c.charttime,
    c.value,

    CAST(
        FLOOR(
            epoch(c.charttime - e.intime)
            / 3600
        )
        AS INTEGER
    ) AS hour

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
    query,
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

# Device-based oxygen proxy.

DEVICE_MAP = {

    "none": 0,
    "room air": 0,

    "nasal cannula": 1,
    "face tent": 1,
    "aerosol-cool": 1,
    "non-rebreather": 1,
    "medium conc mask": 1,
    "venti mask": 1,
    "trach mask": 1,
    "high flow neb": 1,
    "high flow nasal cannula": 1
}

oxygen["oxygen_used"] = (
    oxygen["device"].map(DEVICE_MAP)
)

print("\n--- OXYGEN DEVICE COVERAGE ---")

print(
    oxygen["device"]
    .value_counts()
    .to_string()
)

print(
    "\nUnclassified devices:",
    oxygen["oxygen_used"].isna().sum()
)

# Use the latest device documented
# in each hour. Conflicting device
# statuses at the same time are unknown.

oxygen = oxygen.sort_values("charttime")

latest_time = oxygen.groupby(
    ["stay_id", "hour"]
)["charttime"].transform("max")

latest = oxygen[
    oxygen["charttime"] == latest_time
].copy()


def resolve_oxygen(values):

    if values.isna().any():
        return np.nan

    if values.nunique() != 1:
        return np.nan

    return float(values.iloc[0])


hourly_oxygen = (
    latest.groupby(
        ["stay_id", "hour"]
    )["oxygen_used"]
    .agg(resolve_oxygen)
    .reset_index()
)

hourly = hourly.merge(
    hourly_oxygen,
    on=["stay_id", "hour"],
    how="left",
    validate="one_to_one"
)

# No forward filling or assumption
# that missing oxygen status means room air.


# ==========================================
# 5. SCORE FUNCTIONS
# ==========================================

def score_rr(x):

    if pd.isna(x):
        return np.nan

    if x <= 8 or x >= 25:
        return 3

    if x >= 21:
        return 2

    if x < 12:
        return 1

    return 0


def score_spo2(x):

    if pd.isna(x):
        return np.nan

    # NEWS2 Scale 1.

    if x < 92:
        return 3

    if x < 94:
        return 2

    if x < 96:
        return 1

    return 0


def score_sbp(x):

    if pd.isna(x):
        return np.nan

    if x <= 90 or x >= 220:
        return 3

    if x <= 100:
        return 2

    if x <= 110:
        return 1

    return 0


def score_hr(x):

    if pd.isna(x):
        return np.nan

    if x <= 40 or x >= 131:
        return 3

    if x >= 111:
        return 2

    if x <= 50 or x >= 91:
        return 1

    return 0


def score_temperature(x):

    if pd.isna(x):
        return np.nan

    x = round(float(x), 1)

    if x <= 35.0:
        return 3

    if x >= 39.1:
        return 2

    if x <= 36.0 or x >= 38.1:
        return 1

    return 0


def score_consciousness_proxy(x):

    if pd.isna(x):
        return np.nan

    # Research proxy only:
    # GCS cannot directly identify
    # new confusion or ACVPU status.

    if x < 3 or x > 15:
        return np.nan

    return 0 if x == 15 else 3


def score_oxygen(x):

    if pd.isna(x):
        return np.nan

    return 2 if x == 1 else 0


# ==========================================
# 6. BASIC SCORING UNIT TESTS
# ==========================================

assert score_rr(8) == 3
assert score_rr(12) == 0
assert score_rr(25) == 3

assert score_hr(40) == 3
assert score_hr(80) == 0
assert score_hr(120) == 2

assert score_spo2(90) == 3
assert score_spo2(96) == 0

assert score_sbp(90) == 3
assert score_sbp(120) == 0

assert score_temperature(35) == 3
assert score_temperature(37) == 0
assert score_temperature(39.1) == 2

assert score_oxygen(1) == 2

assert score_consciousness_proxy(15) == 0

assert np.isnan(score_hr(np.nan))

print("\nScoring unit tests: PASSED")


# ==========================================
# 7. CALCULATE HOURLY COMPONENT SCORES
# ==========================================

hourly["rr_score"] = (
    hourly["rr"].map(score_rr)
)

hourly["spo2_score"] = (
    hourly["spo2"].map(score_spo2)
)

hourly["sbp_score"] = (
    hourly["sbp"].map(score_sbp)
)

hourly["hr_score"] = (
    hourly["hr"].map(score_hr)
)

hourly["temperature_score"] = (
    hourly["temperature"]
    .map(score_temperature)
)

hourly["oxygen_score"] = (
    hourly["oxygen_used"]
    .map(score_oxygen)
)

hourly["consciousness_score"] = (
    hourly["gcs_total"]
    .map(score_consciousness_proxy)
)

SCORE_COLUMNS = [
    "rr_score",
    "spo2_score",
    "sbp_score",
    "hr_score",
    "temperature_score",
    "oxygen_score",
    "consciousness_score"
]

hourly["components_available"] = (
    hourly[SCORE_COLUMNS]
    .notna()
    .sum(axis=1)
)

# Require all seven components.
# Missing observations are not scored zero.

hourly["modified_news2"] = (
    hourly[SCORE_COLUMNS]
    .sum(axis=1, min_count=7)
)

complete = hourly[
    hourly["modified_news2"].notna()
].copy()

assert complete[
    "modified_news2"
].between(0, 20).all()

print("\n--- SCORE AVAILABILITY ---")

print(
    "Complete hourly scores:",
    len(complete)
)

print(
    "Patients with complete scores:",
    complete["stay_id"].nunique()
)


# ==========================================
# 8. PATIENT-LEVEL SCORE AGGREGATION
# ==========================================

# Primary reference:
# Latest complete hourly score
# within the first 24 hours.
#
# Secondary reference:
# Maximum complete hourly score.

latest_scores = (
    complete.sort_values("hour")
    .drop_duplicates(
        "stay_id",
        keep="last"
    )
    [[
        "stay_id",
        "hour",
        "modified_news2"
    ]]
    .rename(columns={
        "hour": "news2_last_hour",
        "modified_news2":
            "modified_news2_latest"
    })
)

maximum_scores = (
    complete.groupby("stay_id")
    .agg(
        modified_news2_max=(
            "modified_news2", "max"
        ),

        news2_complete_hours=(
            "modified_news2", "count"
        )
    )
    .reset_index()
)

scores = cohort[[
    "subject_id",
    "stay_id",
    "af_status",
    "af_group",
    "resp_deterioration"
]].merge(
    latest_scores,
    on="stay_id",
    how="left",
    validate="one_to_one"
).merge(
    maximum_scores,
    on="stay_id",
    how="left",
    validate="one_to_one"
)

scores["news2_complete_hours"] = (
    scores["news2_complete_hours"]
    .fillna(0)
    .astype(int)
)

scores["news2_available"] = (
    scores["modified_news2_latest"]
    .notna()
    .astype(int)
)

scores["news2_score_age_hours"] = (
    23 - scores["news2_last_hour"]
)

scores.to_csv(
    PROCESSED / "news2_features.csv",
    index=False
)


# ==========================================
# 9. COVERAGE REPORT
# ==========================================

coverage = (
    scores.groupby("af_group")
    .agg(
        patients=("stay_id", "count"),

        score_available=(
            "news2_available", "sum"
        )
    )
    .reset_index()
)

coverage["coverage_pct"] = (
    100
    * coverage["score_available"]
    / coverage["patients"]
)

coverage.to_csv(
    OUTPUT / "news2_coverage.csv",
    index=False
)

component_coverage = pd.DataFrame({

    "component": SCORE_COLUMNS,

    "available_hours": [
        hourly[col].notna().sum()
        for col in SCORE_COLUMNS
    ],

    "missing_hours": [
        hourly[col].isna().sum()
        for col in SCORE_COLUMNS
    ]
})

component_coverage.to_csv(
    OUTPUT / "component_coverage.csv",
    index=False
)

print("\n--- NEWS2 COVERAGE BY AF GROUP ---")

print(
    coverage.round(2)
    .to_string(index=False)
)

print("\n--- COMPONENT COVERAGE ---")

print(
    component_coverage.to_string(
        index=False
    )
)


# ==========================================
# 10. SCORE DISTRIBUTION
# ==========================================

distribution = (
    scores.groupby("af_group")
    ["modified_news2_latest"]
    .agg([
        "count",
        "mean",
        "std",
        "min",
        "median",
        "max"
    ])
    .reset_index()
)

distribution.to_csv(
    OUTPUT / "news2_distribution.csv",
    index=False
)

print("\n--- MODIFIED NEWS2 DISTRIBUTION ---")

print(
    distribution.round(3)
    .to_string(index=False)
)


# ==========================================
# 11. EVALUATION ON FULL DATA ONLY
# ==========================================

if MODE == "demo":

    # NEWS2 scores are based on real demo
    # records, not our synthetic ML data.
    #
    # Therefore, direct comparisons with
    # the synthetic ML models are invalid.

    print(
        "\nDEMO MODE: score extraction "
        "and coverage verification only."
    )

    print(
        "Predictive evaluation skipped."
    )

else:

    assignments = pd.read_csv(
        PROCESSED / "model_ready"
        / "full"
        / "split_assignments.csv"
    )

    evaluation_data = scores.merge(
        assignments[[
            "subject_id",
            "split"
        ]],
        on="subject_id",
        how="inner",
        validate="one_to_one"
    )

    val = evaluation_data[
        (
            evaluation_data["split"]
            == "validation"
        )
        & (
            evaluation_data[
                "modified_news2_latest"
            ].notna()
        )
    ]

    test = evaluation_data[
        (
            evaluation_data["split"]
            == "test"
        )
        & (
            evaluation_data[
                "modified_news2_latest"
            ].notna()
        )
    ]

    if (
        val["resp_deterioration"]
        .nunique() < 2
    ):

        raise ValueError(
            "Insufficient validation outcomes "
            "among patients with NEWS2 scores."
        )

    y_val = val[
        "resp_deterioration"
    ].to_numpy()

    p_val = val[
        "modified_news2_latest"
    ].to_numpy()

    fpr, tpr, thresholds = roc_curve(
        y_val,
        p_val,
        drop_intermediate=False
    )

    candidates = thresholds[
        (tpr >= 0.80)
        & np.isfinite(thresholds)
    ]

    threshold = float(candidates.max())

    validation_sensitivity = recall_score(
        y_val,
        p_val >= threshold
    )

    print(
        "\nSelected NEWS2 threshold:",
        threshold
    )

    print(
        "Validation sensitivity:",
        validation_sensitivity
    )

    rows = []

    for group in ["Overall", "AF", "Non-AF"]:

        subset = test.copy()

        if group == "AF":

            subset = subset[
                subset["af_status"] == 1
            ]

        elif group == "Non-AF":

            subset = subset[
                subset["af_status"] == 0
            ]

        y = subset[
            "resp_deterioration"
        ].to_numpy()

        p = subset[
            "modified_news2_latest"
        ].to_numpy()

        predicted = (
            p >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y,
            predicted,
            labels=[0, 1]
        ).ravel()

        both_classes = (
            len(np.unique(y)) == 2
        )

        rows.append({

            "group": group,

            "patients": len(y),

            "positive_events": int(y.sum()),

            "threshold": threshold,

            "auroc":
                roc_auc_score(y, p)
                if both_classes else np.nan,

            "auprc":
                average_precision_score(y, p)
                if both_classes else np.nan,

            "sensitivity":
                tp / (tp + fn)
                if tp + fn else np.nan,

            "specificity":
                tn / (tn + fp)
                if tn + fp else np.nan,

            "false_positive_rate":
                fp / (fp + tn)
                if fp + tn else np.nan,

            "false_alarms_per_true_alarm":
                fp / tp
                if tp else np.nan
        })

    metrics = pd.DataFrame(rows)

    metrics.to_csv(
        OUTPUT / "news2_test_metrics.csv",
        index=False
    )

    print("\n--- NEWS2 TEST METRICS ---")

    print(
        metrics.round(4)
        .to_string(index=False)
    )

    # Compare ML models on the exact same
    # complete-case NEWS2 test patients.

    models = {
        "baseline_xgboost": "Baseline XGBoost",
        "standard_mlp": "Standard MLP",
        "weighted_mlp": "Weighted MLP",
        "rhythm_xgboost": "Rhythm XGBoost",
        "rhythm_gated_nn": "Rhythm-Gated NN",
        "ungated_ablation": "Ungated NN"
    }

    matched_rows = []

    for folder, model_name in models.items():

        predictions = pd.read_csv(
            ROOT / "results" / "full"
            / folder
            / "test_predictions.csv"
        )

        matched = test.merge(
            predictions[[
                "subject_id",
                "actual_outcome",
                "predicted_probability",
                "predicted_label"
            ]],
            on="subject_id",
            how="left",
            validate="one_to_one"
        )

        assert matched[
            "predicted_probability"
        ].notna().all()

        assert (
            matched["actual_outcome"]
            == matched["resp_deterioration"]
        ).all()

        for group in ["Overall", "AF", "Non-AF"]:

            subset = matched.copy()

            if group == "AF":

                subset = subset[
                    subset["af_status"] == 1
                ]

            elif group == "Non-AF":

                subset = subset[
                    subset["af_status"] == 0
                ]

            y = subset[
                "actual_outcome"
            ].to_numpy()

            p = subset[
                "predicted_probability"
            ].to_numpy()

            predicted = subset[
                "predicted_label"
            ].to_numpy()

            both_classes = (
                len(np.unique(y)) == 2
            )

            tn, fp, fn, tp = confusion_matrix(
                y,
                predicted,
                labels=[0, 1]
            ).ravel()

            matched_rows.append({

                "model": model_name,

                "group": group,

                "patients": len(y),

                "auroc":
                    roc_auc_score(y, p)
                    if both_classes else np.nan,

                "auprc":
                    average_precision_score(y, p)
                    if both_classes else np.nan,

                "sensitivity":
                    tp / (tp + fn)
                    if tp + fn else np.nan,

                "false_positive_rate":
                    fp / (fp + tn)
                    if fp + tn else np.nan
            })

    matched_results = pd.DataFrame(
        matched_rows
    )

    matched_results.to_csv(
        OUTPUT / "matched_ml_comparison.csv",
        index=False
    )


# ==========================================
# 12. COVERAGE GRAPH
# ==========================================

fig, ax = plt.subplots(figsize=(7, 5))

ax.bar(
    coverage["af_group"],
    coverage["coverage_pct"]
)

ax.set_ylim(0, 105)

ax.set_ylabel(
    "Patients with complete scores (%)"
)

ax.set_title(
    "Modified NEWS2 Score Availability"
)

fig.tight_layout()

fig.savefig(
    FIGURES / "news2_coverage.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# 13. SCORE DISTRIBUTION GRAPH
# ==========================================

fig, ax = plt.subplots(figsize=(8, 5))

for group in ["AF", "Non-AF"]:

    values = scores.loc[
        scores["af_group"] == group,
        "modified_news2_latest"
    ].dropna()

    if len(values):

        ax.hist(
            values,
            bins=np.arange(-0.5, 21.5, 1),
            alpha=0.6,
            label=group
        )

ax.set_xlabel("Modified NEWS2 Score")

ax.set_ylabel("Patient Count")

ax.set_title(
    "Modified NEWS2 Distribution"
)

if scores["news2_available"].sum() > 0:
    ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES / "news2_distribution.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# 14. FINAL VALIDATION
# ==========================================

assert len(scores) == len(cohort)

assert scores["stay_id"].is_unique

assert scores[
    "modified_news2_latest"
].dropna().between(0, 20).all()

summary = {

    "mode": MODE,

    "score_type":
        "Modified NEWS2 research reference",

    "patients": len(scores),

    "patients_with_complete_score":
        int(scores["news2_available"].sum()),

    "coverage_pct":
        float(
            scores["news2_available"].mean()
            * 100
        ),

    "complete_hourly_scores":
        len(complete),

    "oxygen_scale": 1,

    "oxygen_status":
        "Documented device proxy",

    "consciousness":
        "GCS-based proxy",

    "missing_components":
        "Complete-case scoring",

    "primary_score":
        "Latest complete hourly score",

    "secondary_score":
        "Maximum complete hourly score",

    "clinical_validation": False,

    "predictive_evaluation":
        MODE == "full"
}

with open(
    OUTPUT / "news2_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=4)

print("\n--- FINAL SUMMARY ---")

for key, value in summary.items():

    print(f"{key}: {value}")

print("\nValidation checks: PASSED")

print("Output directory:")
print(OUTPUT)

print("\n" + "=" * 70)
print("STEP 20 COMPLETED")
print("=" * 70)
