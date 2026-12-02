
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
    brier_score_loss
)

from sklearn.calibration import calibration_curve


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--mode",
    choices=["demo", "full"],
    default="demo"
)

args = parser.parse_args()

MODE = args.mode
SEED = 42
TARGET_SENSITIVITY = 0.80

DATA = (
    ROOT / "data" / "processed"
    / "model_ready" / MODE
)

OUTPUT = (
    ROOT / "results" / MODE
    / "rhythm_xgboost"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True
)

FIGURES = OUTPUT / "figures"
FIGURES.mkdir(exist_ok=True)

print("=" * 70)
print("STEP 15: RHYTHM-AWARE XGBOOST")
print("=" * 70)

print("Execution mode:", MODE.upper())

if MODE == "demo":

    print(
        "WARNING: SYNTHETIC DATA — "
        "SOFTWARE TESTING ONLY"
    )


# ==========================================
# 2. VERIFY EXECUTION MODE
# ==========================================

with open(
    DATA / "execution_metadata.json",
    encoding="utf-8"
) as f:

    metadata = json.load(f)

assert metadata["mode"] == MODE

assert metadata["synthetic_data"] == (
    MODE == "demo"
)


# ==========================================
# 3. LOAD PREPROCESSED ARRAYS
# ==========================================

arrays = np.load(
    DATA / "model_arrays.npz",
    allow_pickle=False
)

X_train = arrays["X_rhythm_aware_train"]
X_val = arrays["X_rhythm_aware_validation"]
X_test = arrays["X_rhythm_aware_test"]

y_train = arrays["y_train"]
y_val = arrays["y_validation"]
y_test = arrays["y_test"]

af_train = arrays["af_train"]
af_val = arrays["af_validation"]
af_test = arrays["af_test"]

with open(
    DATA / "encoded_feature_names.json",
    encoding="utf-8"
) as f:

    feature_names = json.load(f)["rhythm_aware"]

print("\n--- DATA DIMENSIONS ---")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

assert X_train.shape[1] == len(feature_names)

assert X_val.shape[1] == X_train.shape[1]
assert X_test.shape[1] == X_train.shape[1]

assert set(y_train) == {0, 1}
assert set(y_val) == {0, 1}
assert set(y_test) == {0, 1}


# ==========================================
# 4. VERIFY RHYTHM-AWARE FEATURES
# ==========================================

with open(
    ROOT / "feature_config.json",
    encoding="utf-8"
) as f:
    config = json.load(f)

rhythm_features = (
    set(config["rhythm_aware_features"])
    - set(config["standard_features"])
)
missing_rhythm_features = rhythm_features - set(feature_names)

if missing_rhythm_features:
    raise ValueError(f"Missing rhythm features: {missing_rhythm_features}")

forbidden = set(config["forbidden_features"])
assert not (set(feature_names) & forbidden)
assert len(feature_names) == len(set(feature_names))


# ==========================================
# 5. CLASS IMBALANCE
# ==========================================

negative = int((y_train == 0).sum())
positive = int((y_train == 1).sum())

class_ratio = negative / positive

print("\n--- TRAINING DISTRIBUTION ---")

print("Negative:", negative)
print("Positive:", positive)
print("Negative/positive ratio:", class_ratio)

# Unweighted reference model.
# Do not introduce AF-specific weights.

SCALE_POS_WEIGHT = 1.0


# ==========================================
# 6. INITIALIZE XGBOOST
# ==========================================

model = XGBClassifier(

    objective="binary:logistic",

    n_estimators=500,

    max_depth=4,

    learning_rate=0.03,

    subsample=0.8,

    colsample_bytree=0.8,

    min_child_weight=5,

    reg_alpha=0.1,

    reg_lambda=1.0,

    scale_pos_weight=SCALE_POS_WEIGHT,

    eval_metric="logloss",

    early_stopping_rounds=30,

    tree_method="hist",

    random_state=SEED,

    n_jobs=4
)


# ==========================================
# 7. TRAIN MODEL
# ==========================================

print("\nTraining rhythm-aware XGBoost...")

model.fit(
    X_train,
    y_train,

    eval_set=[
        (X_val, y_val)
    ],

    verbose=False
)

print("Training completed.")

print(
    "Best iteration:",
    model.best_iteration
)

model.save_model(
    OUTPUT / "xgboost_model.json"
)


# ==========================================
# 8. PREDICT PROBABILITIES
# ==========================================

train_prob = model.predict_proba(
    X_train
)[:, 1]

val_prob = model.predict_proba(
    X_val
)[:, 1]


# ==========================================
# 9. SELECT VALIDATION THRESHOLD
# ==========================================

def select_threshold(
    y_true,
    probabilities,
    target_sensitivity=0.80
):

    fpr, tpr, thresholds = roc_curve(
        y_true,
        probabilities,
        drop_intermediate=False
    )

    valid = (
        (tpr >= target_sensitivity)
        & np.isfinite(thresholds)
    )

    candidates = np.flatnonzero(valid)

    if len(candidates) == 0:

        raise ValueError(
            "Target sensitivity not achievable."
        )

    # Highest threshold achieving
    # the required validation sensitivity.

    best = candidates[
        np.argmax(thresholds[candidates])
    ]

    return float(thresholds[best])


threshold = select_threshold(
    y_val,
    val_prob,
    TARGET_SENSITIVITY
)

val_pred = (
    val_prob >= threshold
).astype(int)

validation_sensitivity = recall_score(
    y_val,
    val_pred
)

print("\n--- VALIDATION THRESHOLD ---")

print("Selected threshold:", threshold)

print(
    "Validation sensitivity:",
    validation_sensitivity
)

assert (
    validation_sensitivity
    >= TARGET_SENSITIVITY
)

# Evaluate test data only after fixing
# the validation-derived threshold.

test_prob = model.predict_proba(
    X_test
)[:, 1]


# ==========================================
# 10. METRIC CALCULATION
# ==========================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold,
    group_name
):

    predicted = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predicted,
        labels=[0, 1]
    ).ravel()

    both_classes = (
        len(np.unique(y_true)) == 2
    )

    sensitivity = (
        tp / (tp + fn)
        if tp + fn > 0
        else np.nan
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else np.nan
    )

    false_positive_rate = (
        fp / (fp + tn)
        if fp + tn > 0
        else np.nan
    )

    false_alarms_per_true = (
        fp / tp
        if tp > 0
        else np.nan
    )

    expected_events = probabilities.sum()

    oe_ratio = (
        y_true.sum() / expected_events
        if expected_events > 0
        else np.nan
    )

    return {

        "group": group_name,

        "patients": len(y_true),

        "positive_events":
            int(y_true.sum()),

        "negative_events":
            int((y_true == 0).sum()),

        "threshold": threshold,

        "auroc":
            roc_auc_score(
                y_true,
                probabilities
            ) if both_classes else np.nan,

        "auprc":
            average_precision_score(
                y_true,
                probabilities
            ) if both_classes else np.nan,

        "accuracy":
            accuracy_score(
                y_true,
                predicted
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                predicted
            ) if both_classes else np.nan,

        "precision":
            precision_score(
                y_true,
                predicted,
                zero_division=0
            ),

        "sensitivity": sensitivity,

        "specificity": specificity,

        "f1_score":
            f1_score(
                y_true,
                predicted,
                zero_division=0
            ),

        "false_positive_rate":
            false_positive_rate,

        "false_alarms_per_true_alarm":
            false_alarms_per_true,

        "brier_score":
            brier_score_loss(
                y_true,
                probabilities
            ),

        "observed_expected_ratio":
            oe_ratio,

        "true_positive": int(tp),

        "true_negative": int(tn),

        "false_positive": int(fp),

        "false_negative": int(fn)
    }


# ==========================================
# 11. OVERALL PERFORMANCE
# ==========================================

overall_results = []

for split_name, labels, probabilities in [

    ("Training", y_train, train_prob),

    ("Validation", y_val, val_prob),

    ("Testing", y_test, test_prob)
]:

    result = calculate_metrics(
        labels,
        probabilities,
        threshold,
        split_name
    )

    overall_results.append(result)

overall_results = pd.DataFrame(
    overall_results
)

overall_results.to_csv(
    OUTPUT / "overall_metrics.csv",
    index=False
)

print("\n--- OVERALL MODEL PERFORMANCE ---")

print(
    overall_results[[
        "group",
        "patients",
        "auroc",
        "auprc",
        "sensitivity",
        "specificity",
        "f1_score",
        "brier_score"
    ]].round(4).to_string(index=False)
)


# ==========================================
# 12. AF SUBGROUP PERFORMANCE
# ==========================================

subgroup_results = []

groups = {

    "Overall":
        np.ones(len(y_test), dtype=bool),

    "AF":
        af_test == 1,

    "Non-AF":
        af_test == 0
}

for name, mask in groups.items():

    result = calculate_metrics(
        y_test[mask],
        test_prob[mask],
        threshold,
        name
    )

    subgroup_results.append(result)

subgroup_results = pd.DataFrame(
    subgroup_results
)

subgroup_results.to_csv(
    OUTPUT / "subgroup_metrics.csv",
    index=False
)

print("\n--- AF SUBGROUP PERFORMANCE ---")

print(
    subgroup_results.round(4)
    .to_string(index=False)
)


# ==========================================
# 13. CALCULATE PERFORMANCE GAPS
# ==========================================

af_row = subgroup_results.loc[
    subgroup_results["group"] == "AF"
].iloc[0]

non_af_row = subgroup_results.loc[
    subgroup_results["group"] == "Non-AF"
].iloc[0]

gap_metrics = [

    "auroc",
    "auprc",
    "sensitivity",
    "specificity",
    "precision",
    "false_positive_rate",
    "false_alarms_per_true_alarm",
    "brier_score",
    "observed_expected_ratio"
]

gap_rows = []

for metric in gap_metrics:

    gap_rows.append({

        "metric": metric,

        "AF": af_row[metric],

        "Non_AF": non_af_row[metric],

        "AF_minus_Non_AF":
            af_row[metric]
            - non_af_row[metric]
    })

gap_results = pd.DataFrame(gap_rows)

gap_results.to_csv(
    OUTPUT / "af_performance_gap.csv",
    index=False
)

print("\n--- AF PERFORMANCE GAPS ---")

print(
    gap_results.round(4)
    .to_string(index=False)
)


# ==========================================
# 14. SAVE TEST PREDICTIONS
# ==========================================

predictions = pd.DataFrame({

    "subject_id":
        arrays["patient_ids_test"],

    "actual_outcome":
        y_test,

    "af_status":
        af_test,

    "predicted_probability":
        test_prob,

    "predicted_label":
        (test_prob >= threshold).astype(int),

    "threshold":
        threshold
})

predictions.to_csv(
    OUTPUT / "test_predictions.csv",
    index=False
)


# ==========================================
# 15. PLOT CONFIGURATION
# ==========================================

plt.rcParams.update({

    "font.size": 11,

    "axes.titlesize": 13,

    "axes.labelsize": 11,

    "figure.dpi": 150,

    "savefig.dpi": 300,

    "axes.spines.top": False,

    "axes.spines.right": False
})

COLORS = {
    "Overall": "#334155",
    "AF": "#C46D36",
    "Non-AF": "#527A9D"
}

TITLE_PREFIX = (
    "Synthetic Test — "
    if MODE == "demo"
    else ""
)


# ==========================================
# 16. ROC CURVES
# ==========================================

fig, ax = plt.subplots(
    figsize=(7, 6)
)

for name, mask in groups.items():

    labels = y_test[mask]
    scores = test_prob[mask]

    if len(np.unique(labels)) < 2:
        continue

    fpr, tpr, _ = roc_curve(
        labels,
        scores
    )

    auc = roc_auc_score(
        labels,
        scores
    )

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        color=COLORS[name],
        label=f"{name} (AUC={auc:.3f})"
    )

ax.plot(
    [0, 1],
    [0, 1],
    "--",
    color="gray"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")

ax.set_title(
    TITLE_PREFIX + "Rhythm-Aware XGBoost ROC"
)

ax.legend()
fig.tight_layout()

fig.savefig(
    FIGURES / "roc_curve.png"
)

plt.close(fig)


# ==========================================
# 17. PRECISION-RECALL CURVES
# ==========================================

fig, ax = plt.subplots(
    figsize=(7, 6)
)

for name, mask in groups.items():

    labels = y_test[mask]
    scores = test_prob[mask]

    if len(np.unique(labels)) < 2:
        continue

    precision, recall, _ = (
        precision_recall_curve(
            labels,
            scores
        )
    )

    ap = average_precision_score(
        labels,
        scores
    )

    ax.plot(
        recall,
        precision,
        linewidth=2,
        color=COLORS[name],
        label=f"{name} (AP={ap:.3f})"
    )

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")

ax.set_title(
    TITLE_PREFIX
    + "Rhythm-Aware XGBoost Precision-Recall"
)

ax.legend()
fig.tight_layout()

fig.savefig(
    FIGURES / "precision_recall_curve.png"
)

plt.close(fig)


# ==========================================
# 18. CONFUSION MATRICES
# ==========================================

for name, mask in groups.items():

    predicted = (
        test_prob[mask] >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_test[mask],
        predicted,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(
        figsize=(5.5, 5)
    )

    display = ConfusionMatrixDisplay(

        confusion_matrix=cm,

        display_labels=[
            "No Deterioration",
            "Deterioration"
        ]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        TITLE_PREFIX
        + f"Confusion Matrix: {name}"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES
        / f"confusion_matrix_{name}.png"
    )

    plt.close(fig)


# ==========================================
# 19. CALIBRATION CURVES
# ==========================================

fig, ax = plt.subplots(
    figsize=(7, 6)
)

for name, mask in groups.items():

    labels = y_test[mask]
    scores = test_prob[mask]

    if len(np.unique(labels)) < 2:
        continue

    observed, predicted = (
        calibration_curve(
            labels,
            scores,
            n_bins=5,
            strategy="quantile"
        )
    )

    ax.plot(
        predicted,
        observed,
        marker="o",
        linewidth=2,
        color=COLORS[name],
        label=name
    )

ax.plot(
    [0, 1],
    [0, 1],
    "--",
    color="gray",
    label="Perfect Calibration"
)

ax.set_xlabel("Mean Predicted Probability")
ax.set_ylabel("Observed Event Frequency")

ax.set_title(
    TITLE_PREFIX
    + "Rhythm-Aware XGBoost Calibration"
)

ax.legend()
fig.tight_layout()

fig.savefig(
    FIGURES / "calibration_curve.png"
)

plt.close(fig)


# ==========================================
# 20. FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({

    "feature": feature_names,

    "importance":
        model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

top = importance.head(15).sort_values(
    "importance"
)

fig, ax = plt.subplots(
    figsize=(8, 6)
)

ax.barh(
    top["feature"],
    top["importance"],
    color="#527A9D"
)

ax.set_xlabel("XGBoost Feature Importance")

ax.set_title(
    TITLE_PREFIX
    + "Top 15 Rhythm-Aware Features"
)

fig.tight_layout()

fig.savefig(
    FIGURES / "feature_importance.png"
)

plt.close(fig)


# ==========================================
# 20B. FEATURE GROUP IMPORTANCE
# ==========================================

standard_hr = (
    set(config["gated_hr_features"])
    & set(config["standard_features"])
)
robust_hr = set(config["gated_hr_features"]) - standard_hr
rhythm_context = set(config["gated_context_features"])


def assign_feature_group(feature):
    if feature in standard_hr:
        return "Standard HR"
    if feature in robust_hr:
        return "Robust HR"
    if feature in rhythm_context:
        return "Rhythm Context"
    return "Other Clinical Features"


importance["feature_group"] = importance["feature"].map(assign_feature_group)

importance.to_csv(
    OUTPUT / "feature_importance.csv",
    index=False
)


# ==========================================
# 21. SAVE TRAINING HISTORY
# ==========================================

history = model.evals_result()

with open(
    OUTPUT / "training_history.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        history,
        f,
        indent=4
    )

validation_loss = history[
    "validation_0"
]["logloss"]

fig, ax = plt.subplots(
    figsize=(7, 5)
)

ax.plot(
    validation_loss,
    color="#527A9D",
    linewidth=2
)

ax.axvline(
    model.best_iteration,
    linestyle="--",
    color="gray",
    label="Best iteration"
)

ax.set_xlabel("Boosting Iteration")
ax.set_ylabel("Validation Log Loss")

ax.set_title(
    TITLE_PREFIX + "Training History"
)

ax.legend()
fig.tight_layout()

fig.savefig(
    FIGURES / "training_history.png"
)

plt.close(fig)


# ==========================================
# 22. SAVE MODEL CONFIGURATION
# ==========================================

run_config = {

    "model": "Rhythm-Aware XGBoost",

    "mode": MODE,

    "synthetic_data":
        MODE == "demo",

    "random_seed": SEED,

    "input_features":
        len(feature_names),

    "target_sensitivity":
        TARGET_SENSITIVITY,

    "selected_threshold":
        threshold,

    "validation_sensitivity":
        float(validation_sensitivity),

    "best_iteration":
        int(model.best_iteration),

    "class_weighting":
        "none",

    "hyperparameters":
        model.get_params(),

    "research_results_allowed":
        False if MODE == "demo"
        else None
}

with open(
    OUTPUT / "model_configuration.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        run_config,
        f,
        indent=4
    )


# ==========================================
# 23. FINAL VALIDATION
# ==========================================

assert len(predictions) == len(y_test)

assert np.isfinite(test_prob).all()

assert np.all(
    (test_prob >= 0)
    & (test_prob <= 1)
)

assert predictions["subject_id"].is_unique

assert (
    subgroup_results["threshold"]
    .nunique() == 1
)

print("\nValidation checks: PASSED")

print("Model training: PASSED")
print("Threshold selection: PASSED")
print("Subgroup evaluation: PASSED")
print("Prediction generation: PASSED")
print("Model saving: PASSED")

print("\nOutput directory:")
print(OUTPUT)

if MODE == "demo":

    print(
        "\nAll metrics are synthetic "
        "software-testing results."
    )

print("\n" + "=" * 70)
print("STEP 15 COMPLETED")
print("=" * 70)
